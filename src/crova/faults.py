"""Deliberate faults in a loaded model, to test whether a check against the reference GPU detects them.

A model moved to other hardware already differs from the reference. These faults
model what can go wrong when porting a model, so the size of their effect can be
compared with that normal difference. A fault is named by a spec string:

  healthy           no change (the control)
  w<bits>           every attention and MLP projection weight of every block rounded
                    to <bits> bits, symmetric, one scale per output row (a checkpoint
                    served with fewer bits than intended)
  eps=<value>       every RMSNorm epsilon set to <value> (a wrong config value)
  head=<layer>:<h>  attention head <h> of block <layer> switched off (its input
                    columns of o_proj set to zero)
  bias=<layer>      the q, k and v biases of block <layer> set to zero (a conversion
                    fault; models with attention biases only)
  rope-scaling-off  the RoPE frequency scaling dropped, plain RoPE with the same base
                    (a conversion fault for models with scaled RoPE)

Weights are changed in FP32 and stored back in the model's dtype.
"""
from __future__ import annotations

import re

import torch

PROJECTIONS = re.compile(r"^model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)$")


def quantize_rows(weight, bits):
    """Symmetric uniform rounding to `bits` bits with one scale per output row."""
    w = weight.float()
    levels = 2 ** (bits - 1) - 1
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-30) / levels
    return (w / scale).round().clamp(-levels, levels) * scale


def apply(model, spec):
    """Apply one fault in place; returns a short record of what changed."""
    if spec in (None, "healthy"):
        return {"fault": "healthy", "changed": 0}
    if re.fullmatch(r"w\d+", spec):
        bits = int(spec[1:])
        if not 2 <= bits <= 16:
            raise ValueError(f"bits must be 2-16, got {bits}")
        changed = 0
        with torch.no_grad():
            for name, module in model.named_modules():
                if PROJECTIONS.match(name):
                    module.weight.copy_(quantize_rows(module.weight, bits).to(module.weight.dtype))
                    changed += 1
        _expect(changed, 7 * len(model.model.layers), spec)
        return {"fault": spec, "changed": changed}
    key, _, value = spec.partition("=")
    if key == "eps":
        changed = 0
        for module in model.modules():
            if hasattr(module, "variance_epsilon"):
                module.variance_epsilon = float(value)
                changed += 1
        _expect(changed, 2 * len(model.model.layers) + 1, spec)
        return {"fault": spec, "changed": changed}
    if key == "head":
        layer, _, head = value.partition(":")
        attn = model.model.layers[int(layer)].self_attn
        width = attn.head_dim
        with torch.no_grad():
            attn.o_proj.weight[:, int(head) * width:(int(head) + 1) * width] = 0
        return {"fault": spec, "changed": 1}
    if key == "bias":
        attn = model.model.layers[int(value)].self_attn
        projections = [attn.q_proj, attn.k_proj, attn.v_proj]
        if any(p.bias is None for p in projections):
            raise ValueError(f"{spec}: this model has no q/k/v biases")
        with torch.no_grad():
            for p in projections:
                p.bias.zero_()
        return {"fault": spec, "changed": 3}
    if spec == "rope-scaling-off":
        rotary = model.model.rotary_emb
        if rotary.rope_type == "default":
            raise ValueError("rope-scaling-off: this model's RoPE is not scaled")
        inv_freq, _ = rotary.compute_default_rope_parameters(model.config, rotary.inv_freq.device)
        rotary.inv_freq.copy_(inv_freq.to(rotary.inv_freq.dtype))
        rotary.original_inv_freq.copy_(rotary.inv_freq)
        rotary.attention_scaling = 1.0
        rotary.rope_type = "default"
        return {"fault": spec, "changed": 1}
    raise ValueError(f"unknown fault {spec!r}")


def _expect(changed, expected, spec):
    if changed != expected:
        raise RuntimeError(f"{spec}: changed {changed} modules, expected {expected}")
