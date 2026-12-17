"""Operator-level number formats ("sites") for Jais-2, Llama and OLMoE.

`precision: selective` (precision.py) upcasts whole modules. This module goes one
level finer: every operator of a layer is a *site* with its own format, BF16 or
FP32. A site casts its inputs (and, losslessly upward, its weights) to its format,
computes in it, and leaves its output in that format for the next site. So one
FP32 site changes only its own arithmetic, and adjacent FP32 sites keep FP32
between them. With every site BF16 the forward equals the transformers forward
bit for bit; with every site FP32 it equals the model cast to FP32 with BF16
weights (tests/test_sites.py).

Layer sites (in forward order; a model has the ones its architecture uses):
  norm1        input norm                  q, k, v       projections
  qn, kn       OLMoE query/key norms        rope_table    what cos/sin are rounded to
  rope         rotary arithmetic            qk, av        attention matmuls
  softmax      what the softmax is rounded to (it always computes in FP32)
  o            output projection            add1          attention residual add
  norm2        post-attention norm          gate, up      MLP input projections
  act          activation                   mul           SwiGLU product (Llama)
  down         MLP output projection        router        OLMoE expert router
  experts      OLMoE experts                add2          MLP residual add
Model sites: final_norm, head. The head returns logits in its own format.

Setting names (one string fully determines the plan):
  native                   every site BF16
  fp32                     every site FP32
  on:<ops>[@<layers>]      BF16 except <ops> in FP32
  off:<ops>[@<layers>]     FP32 except <ops> in BF16
<ops> is a '+'-joined list of site names or groups (GROUPS below; "all" is every
layer site). <layers> is "i" or "i-j" (all layers if omitted) and applies to the
ops of its comma-separated term: on:a+b@0-3 flips a and b in layers 0-3 only,
on:a,b@0-3 flips a everywhere and b in layers 0-3.
"""
from __future__ import annotations

import copy
import sys

import torch
import torch.nn.functional as F

B, S = torch.bfloat16, torch.float32

ARCH_SITES = {
    "jais2": ("norm1", "q", "k", "v", "rope_table", "rope", "qk", "softmax", "av", "o", "add1",
              "norm2", "up", "act", "down", "add2"),
    "llama": ("norm1", "q", "k", "v", "rope_table", "rope", "qk", "softmax", "av", "o", "add1",
              "norm2", "gate", "up", "act", "mul", "down", "add2"),
    "olmoe": ("norm1", "q", "qn", "k", "kn", "v", "rope_table", "rope", "qk", "softmax", "av", "o",
              "add1", "norm2", "router", "experts", "add2"),
}
MODEL_SITES = ("final_norm", "head")
GROUPS = {
    "norm": ("norm1", "norm2"), "qk_norm": ("qn", "kn"), "proj_qkv": ("q", "k", "v"),
    "attn_matmul": ("qk", "av"), "attn_core": ("rope", "qk", "softmax", "av"),
    "attn": ("q", "qn", "k", "kn", "v", "rope", "qk", "softmax", "av", "o"),
    "mlp": ("gate", "up", "act", "mul", "down"), "moe": ("router", "experts"),
    "residual": ("add1", "add2"),
    # a layer's arithmetic with the RoPE table as transformers stores it
    "block": ("norm1", "q", "qn", "k", "kn", "v", "rope", "qk", "softmax", "av", "o", "add1", "norm2",
              "gate", "up", "act", "mul", "down", "router", "experts", "add2"),
}


def architecture(model):
    kind = model.config.model_type
    if kind not in ARCH_SITES:
        raise ValueError(f"operator sites support {sorted(ARCH_SITES)}, not {kind!r}")
    return kind


class Plan:
    """base: format of every site unless flipped; flipped: {(layer or None, site)} in the other format."""

    def __init__(self, base=B, flipped=()):
        self.base, self.other, self.flipped = base, (S if base == B else B), frozenset(flipped)

    def fmt(self, layer, site):
        return self.other if (layer, site) in self.flipped else self.base


def plan_of(setting, arch, n_layers):
    """Parse a setting name (see the module docstring) for one architecture."""
    layer_sites = ARCH_SITES[arch]
    if setting == "native":
        return Plan(B)
    if setting == "fp32":
        return Plan(S)
    kind, _, rest = setting.partition(":")
    if kind not in ("on", "off") or not rest:
        raise ValueError(f"unknown site setting {setting!r}")
    flipped = set()
    for term in rest.split(","):
        ops, _, layers = term.partition("@")
        rows = _layers(layers, n_layers)
        for op in ops.split("+"):
            if op == "all":
                names = layer_sites
            elif op in GROUPS:
                names = tuple(o for o in GROUPS[op] if o in layer_sites)
            elif op in layer_sites or op in MODEL_SITES:
                names = (op,)
            else:
                raise ValueError(f"site {op!r} does not exist in {arch}")
            if not names:
                raise ValueError(f"group {op!r} has no sites in {arch}")
            for name in names:
                if name in MODEL_SITES:
                    flipped.add((None, name))
                else:
                    flipped |= {(i, name) for i in rows}
    return Plan(B if kind == "on" else S, flipped)


def _layers(text, n_layers):
    if not text:
        return range(n_layers)
    first, _, last = text.partition("-")
    rows = range(int(first), int(last or first) + 1)
    if not rows or rows[0] < 0 or rows[-1] >= n_layers:
        raise ValueError(f"layer range {text!r} outside 0-{n_layers - 1}")
    return rows


class SiteExecutor:
    """Replaces the layer, final-norm and head forwards of a BF16 model; `set_plan` switches formats."""

    def __init__(self, model):
        self.arch = architecture(model)
        if any(p.dtype != B for p in model.parameters()):
            raise ValueError("operator sites need the model loaded in BF16")
        if model.config._attn_implementation != "eager":
            raise ValueError("operator sites need attn_implementation='eager'")
        self.model, self.layers = model, model.model.layers
        self.n_layers = len(self.layers)
        self.plan, self._weights, self._experts = Plan(B), {}, {}
        # this executor bypasses the router module, so it records OLMoE router logits itself
        self.router_logits = []
        source = sys.modules[type(model).__module__]
        self._rotate, self._repeat = source.rotate_half, source.repeat_kv
        model.register_forward_pre_hook(lambda m, a: self.router_logits.clear())
        rotary = model.model.rotary_emb
        original = rotary.forward
        # cos and sin stay FP32 as computed; each rope site rounds them to its rope_table format
        rotary.forward = lambda x, position_ids=None, **kw: original(x.float(), position_ids, **kw)
        model.model.embed_tokens.register_forward_hook(lambda m, a, out: out.to(self.plan.base))
        layer_forward = {"jais2": self._dense, "llama": self._dense, "olmoe": self._olmoe}[self.arch]
        for i, layer in enumerate(self.layers):
            layer.forward = layer_forward(i, layer)
        norm = model.model.norm
        model.model.norm.forward = lambda x: self._norm(norm, x, self.plan.fmt(None, "final_norm"))
        head = model.lm_head
        model.lm_head.forward = lambda x: self._linear(head, x, self.plan.fmt(None, "head"))

    def set_plan(self, plan):
        self.plan, self._weights, self._experts = plan, {}, {}
        return self

    def set(self, setting):
        return self.set_plan(plan_of(setting, self.arch, self.n_layers))

    # -- operators ------------------------------------------------------------------------------
    def _weight(self, param, fmt):
        if fmt == B:
            return param
        if id(param) not in self._weights:
            self._weights[id(param)] = param.float()
        return self._weights[id(param)]

    def _linear(self, module, x, fmt):
        bias = None if module.bias is None else self._weight(module.bias, fmt)
        return F.linear(x.to(fmt), self._weight(module.weight, fmt), bias)

    def _norm(self, module, x, fmt):
        if isinstance(module, torch.nn.LayerNorm):
            return F.layer_norm(x.to(fmt), module.normalized_shape, self._weight(module.weight, fmt),
                                self._weight(module.bias, fmt), module.eps)
        # RMSNorm as transformers: variance and scaling in FP32, rounded to the site format before the weight
        x = x.to(fmt).to(S)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + module.variance_epsilon)
        return self._weight(module.weight, fmt) * x.to(fmt)

    def _attention(self, i, attn, h, position_embeddings, attention_mask, past_key_values, f):
        shape = (*h.shape[:-1], -1, attn.head_dim)
        q = self._linear(attn.q_proj, h, f("q"))
        k = self._linear(attn.k_proj, h, f("k"))
        if self.arch == "olmoe":
            q, k = self._norm(attn.q_norm, q, f("qn")), self._norm(attn.k_norm, k, f("kn"))
        q, k = q.view(shape).transpose(1, 2), k.view(shape).transpose(1, 2)
        v = self._linear(attn.v_proj, h, f("v")).view(shape).transpose(1, 2)
        s = f("rope")
        cos, sin = (t.to(f("rope_table")).to(s).unsqueeze(1) for t in position_embeddings)
        qs, ks = q.to(s), k.to(s)
        q, k = qs * cos + self._rotate(qs) * sin, ks * cos + self._rotate(ks) * sin
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, i)
        groups = attn.num_key_value_groups
        s = f("qk")
        w = torch.matmul(q.to(s), self._repeat(k.to(s), groups).transpose(2, 3)) * attn.scaling
        if attention_mask is not None:
            w = w + attention_mask.to(s)
        w = F.softmax(w, dim=-1, dtype=S).to(f("softmax"))  # softmax always computes in FP32
        s = f("av")
        a = torch.matmul(w.to(s), self._repeat(v.to(s), groups)).transpose(1, 2).contiguous()
        return self._linear(attn.o_proj, a.reshape(*h.shape[:-1], -1).contiguous(), f("o"))

    def _dense(self, i, layer):
        attn, mlp = layer.self_attn, layer.mlp
        gated = self.arch == "llama"

        def forward(hidden_states, attention_mask=None, position_embeddings=None, past_key_values=None,
                    **_):
            def f(op):
                return self.plan.fmt(i, op)
            h = self._norm(layer.input_layernorm, hidden_states, f("norm1"))
            a = self._attention(i, attn, h, position_embeddings, attention_mask, past_key_values, f)
            s = f("add1")
            res = hidden_states.to(s) + a.to(s)
            h = self._norm(layer.post_attention_layernorm, res, f("norm2"))
            if gated:
                g = mlp.act_fn(self._linear(mlp.gate_proj, h, f("gate")).to(f("act")))
                u = self._linear(mlp.up_proj, h, f("up"))
                s = f("mul")
                h = self._linear(mlp.down_proj, g.to(s) * u.to(s), f("down"))
            else:
                h = mlp.act_fn(self._linear(mlp.up_proj, h, f("up")).to(f("act")))
                h = self._linear(mlp.down_proj, h, f("down"))
            s = f("add2")
            return res.to(s) + h.to(s)
        return forward

    def _olmoe(self, i, layer):
        attn, moe = layer.self_attn, layer.mlp

        def forward(hidden_states, attention_mask=None, position_embeddings=None, past_key_values=None,
                    **_):
            def f(op):
                return self.plan.fmt(i, op)
            h = self._norm(layer.input_layernorm, hidden_states, f("norm1"))
            a = self._attention(i, attn, h, position_embeddings, attention_mask, past_key_values, f)
            s = f("add1")
            res = hidden_states.to(s) + a.to(s)
            h = self._norm(layer.post_attention_layernorm, res, f("norm2"))
            batch, seq, dim = h.shape
            h = h.view(-1, dim)
            s = f("router")
            logits = F.linear(h.to(s), self._weight(moe.gate.weight, s))
            self.router_logits.append(logits)
            probs = F.softmax(logits, dtype=torch.float, dim=-1)
            top_value, top_index = torch.topk(probs, moe.gate.top_k, dim=-1)
            if moe.gate.norm_topk_prob:
                top_value = top_value / top_value.sum(dim=-1, keepdim=True)
            s = f("experts")
            experts = self._expert_module(i, moe.experts, s)
            out = experts(h.to(s), top_index, top_value.to(f("router")).to(s)).reshape(batch, seq, dim)
            s = f("add2")
            return res.to(s) + out.to(s)
        return forward

    def _expert_module(self, i, experts, fmt):
        if fmt == B:
            return experts
        if i not in self._experts:
            self._experts[i] = copy.deepcopy(experts).float()
        return self._experts[i]

