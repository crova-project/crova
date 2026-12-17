"""A second BF16 execution with a different accumulation order, simulated on one GPU.

Two GPU vendors run the same BF16 matrix multiplication with different
accumulation orders, so their results round differently. This module produces
such a second execution on any single GPU: every BF16 matrix multiplication of
the model (each linear layer including the head and an MoE router, the MoE
experts, and the eager attention products) is computed by one Triton kernel that

  1. cuts the reduction dimension into chunks of `chunk` elements,
  2. computes each chunk's dot product from the BF16 inputs with FP32 accumulation,
  3. adds the FP32 partial sums in reverse chunk order (last chunk first),
  4. adds the bias in FP32 and rounds once to BF16.

Everything else runs natively. On the paper's models (chunk 32) the simulated
execution differs from the native one about as much as an NVIDIA A100 differs
from an AMD MI210 on logit MSE, KL, top-5 agreement and bit-equal logits, so it
reproduces the size and kind of a cross-vendor mismatch (not the other vendor's
exact values). Matmuls with FP32 inputs run natively; any other matmul-type call
on BF16 tensors raises instead of running unemulated.

Use `simulate(model, chunk)` (or `matmul_order: reverse-chunks-32` in a config).
Forward only. Needs a GPU with Triton.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

B, S = torch.bfloat16, torch.float32
CHUNKS = (16, 32, 64, 128, 256)

try:  # Triton resolves `tl` from module globals, so the kernel is defined at import time
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs: everything but the kernel still imports
    triton = None

if triton is not None:
    @triton.jit
    def _kernel(a_ptr, b_ptr, c_ptr, bias_ptr, zero, M, N, K,
                s_ab, s_am, s_ak, s_bb, s_bk, s_bn, s_cb, s_cm, s_cn,
                HAS_BIAS: tl.constexpr, CHUNK: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                OUT_FP32: tl.constexpr):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, CHUNK).to(tl.int64)  # int64: k * stride can exceed 2^31
        a_base = a_ptr + pid_b * s_ab
        b_base = b_ptr + pid_b * s_bb
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        # a zero the compiler cannot see is zero, so `acc + dot` is not fused into dot(acc=...)
        z = tl.full((BM, BN), zero, dtype=tl.float32)
        n_chunks = tl.cdiv(K, CHUNK)
        for i in range(0, n_chunks):
            k = (n_chunks - 1 - i) * CHUNK + rk  # reverse chunk order
            a = tl.load(a_base + rm[:, None] * s_am + k[None, :] * s_ak,
                        mask=(rm[:, None] < M) & (k[None, :] < K), other=0.0)
            b = tl.load(b_base + k[:, None] * s_bk + rn[None, :] * s_bn,
                        mask=(k[:, None] < K) & (rn[None, :] < N), other=0.0)
            acc = acc + tl.dot(a, b, acc=z, out_dtype=tl.float32)
        if HAS_BIAS:
            acc = acc + tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
        c = c_ptr + pid_b * s_cb + rm[:, None] * s_cm + rn[None, :] * s_cn
        tl.store(c, acc if OUT_FP32 else acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def bmm(a, b, chunk, bias=None, out_fp32=False, out=None):
    """a [batch or 1, M, K] @ b [batch or 1, K, N] -> [batch, M, N] in BF16 (FP32 with out_fp32)."""
    if triton is None:
        raise RuntimeError("the simulated order needs Triton and a GPU")
    if a.dtype != B or b.dtype != B or a.ndim != 3 or b.ndim != 3 or a.shape[2] != b.shape[1]:
        raise ValueError(f"bmm expects BF16 [b, M, K] @ [b, K, N], got {a.shape} {b.shape}")
    if chunk not in CHUNKS:
        raise ValueError(f"chunk must be one of {CHUNKS}")
    batch = max(a.shape[0], b.shape[0])
    if a.shape[0] not in (1, batch) or b.shape[0] not in (1, batch):
        raise ValueError(f"batch sizes {a.shape[0]} and {b.shape[0]} do not broadcast")
    M, K, N = a.shape[1], a.shape[2], b.shape[2]
    dtype = S if out_fp32 else B
    if out is None:
        out = torch.empty((batch, M, N), device=a.device, dtype=dtype)
    if M == 0 or N == 0:
        return out
    if K == 0:
        out.zero_()
        return out if bias is None else out.add_(bias)
    bm = 16 if M <= 16 else (32 if chunk >= 256 else 64)
    bn = 32 if chunk >= 256 else 64
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn), batch)
    _kernel[grid](a, b, out, bias if bias is not None else a, 0.0, M, N, K,
                  a.stride(0) if a.shape[0] > 1 else 0, a.stride(1), a.stride(2),
                  b.stride(0) if b.shape[0] > 1 else 0, b.stride(1), b.stride(2),
                  out.stride(0), out.stride(1), out.stride(2),
                  HAS_BIAS=bias is not None, CHUNK=chunk, BM=bm, BN=bn, OUT_FP32=out_fp32,
                  num_warps=4, num_stages=1)
    return out


def linear(x, weight, bias, chunk):
    y = torch.empty(*x.shape[:-1], weight.shape[0], device=x.device, dtype=B)
    bmm(x.reshape(1, -1, x.shape[-1]), weight.t().unsqueeze(0), chunk,
        None if bias is None else bias.contiguous(), out=y.view(1, -1, weight.shape[0]))
    return y


def matmul(a, b, chunk):
    if a.ndim == 2 and b.ndim == 2:
        return bmm(a.unsqueeze(0), b.unsqueeze(0), chunk)[0]
    if a.ndim != b.ndim or a.shape[:-2] != b.shape[:-2]:
        raise NotImplementedError(f"broadcasting matmul {a.shape} @ {b.shape} is not emulated")
    y = torch.empty(*a.shape[:-2], a.shape[-2], b.shape[-1], device=a.device, dtype=B)
    bmm(a.reshape(-1, *a.shape[-2:]), b.reshape(-1, *b.shape[-2:]), chunk,
        out=y.view(-1, a.shape[-2], b.shape[-1]))
    return y


_MATMULS = {torch.matmul, torch.Tensor.matmul, torch.Tensor.__matmul__, torch.mm, torch.Tensor.mm,
            torch.bmm, torch.Tensor.bmm}
_REFUSED = {torch.addmm, torch.Tensor.addmm, torch.baddbmm, torch.Tensor.baddbmm, torch.einsum,
            torch.addbmm, torch.Tensor.__rmatmul__, F.scaled_dot_product_attention, torch.tensordot,
            torch.mv, torch.Tensor.mv, torch.dot, torch.Tensor.dot, torch.inner, torch.outer, F.bilinear,
            torch.addmv, torch.chain_matmul, torch.linalg.multi_dot, torch.vdot}
_REFUSED |= {f for f in (getattr(torch, "_grouped_mm", None), getattr(F, "grouped_mm", None)) if f}


class SimulatedOrder(TorchFunctionMode):
    """Within this mode, BF16 matmuls use the simulated order; `counts` records what was intercepted.

    MoE experts: transformers runs them through `transformers.integrations.moe._grouped_mm`; on a torch
    without a native grouped matmul that is a custom op a function mode cannot see into, so while the
    mode is active it is replaced by the same per-expert loop with each product through the kernel.
    """

    def __init__(self, chunk):
        super().__init__()
        if chunk not in CHUNKS:
            raise ValueError(f"chunk must be one of {CHUNKS}")
        self.chunk = chunk
        self.counts = {"linear": 0, "matmul": 0, "grouped": 0, "fp32": 0}
        self._moe = self._original = None

    def _grouped_mm(self, inputs, weight, offs):  # transformers passes offs by keyword
        if inputs.dtype != B or weight.dtype != B:
            raise TypeError(f"grouped matmul in {inputs.dtype} x {weight.dtype}")
        self.counts["grouped"] += 1
        out = torch.zeros(inputs.shape[0], weight.shape[2], device=inputs.device, dtype=B)
        start = 0
        for expert, end in enumerate(offs.tolist()):
            if end > start:
                out[start:end] = matmul(inputs[start:end], weight[expert], self.chunk)
            start = end
        return out

    def __enter__(self):
        if torch.is_autocast_enabled() or torch.is_autocast_enabled("cuda"):
            raise RuntimeError("the simulated order does not support autocast")
        try:
            from transformers.integrations import moe
        except ImportError:
            moe = None
        if moe is not None and hasattr(moe, "_grouped_mm"):
            if hasattr(F, "grouped_mm") or hasattr(torch, "_grouped_mm"):
                raise RuntimeError("this torch has a native grouped matmul; the experts emulation "
                                   "assumes transformers' fallback path")
            self._moe, self._original = moe, moe._grouped_mm
            moe._grouped_mm = self._grouped_mm
        return super().__enter__()

    def __exit__(self, *exc):
        if self._moe is not None:
            self._moe._grouped_mm = self._original
            self._moe = None
        return super().__exit__(*exc)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.linear:
            x, w = args[0], args[1]
            bias = args[2] if len(args) > 2 else kwargs.get("bias")
            if x.dtype == B and w.dtype == B and (bias is None or bias.dtype == B):
                self.counts["linear"] += 1
                return linear(x, w, bias, self.chunk)
            if B in (x.dtype, w.dtype):
                raise TypeError(f"mixed-format linear {x.dtype} x {w.dtype}")
            self.counts["fp32"] += 1
        elif func in _MATMULS:
            a, b = args[0], args[1]
            if a.dtype == B and b.dtype == B:
                self.counts["matmul"] += 1
                return matmul(a, b, self.chunk)
            if B in (a.dtype, b.dtype):
                raise TypeError(f"mixed-format matmul {a.dtype} x {b.dtype}")
            self.counts["fp32"] += 1
        elif func in _REFUSED:
            raise NotImplementedError(f"{func} is a matmul the simulated order does not emulate")
        return func(*args, **kwargs)


def parse(order):
    """'native' -> None; 'reverse-chunks-<n>' -> n."""
    if order in (None, "native"):
        return None
    prefix = "reverse-chunks-"
    if not order.startswith(prefix) or not order[len(prefix):].isdigit():
        raise ValueError(f"matmul_order must be 'native' or 'reverse-chunks-<n>', got {order!r}")
    return int(order[len(prefix):])


def simulate(model, chunk):
    """Run every forward of `model` under the simulated order; returns the mode (for its counts)."""
    mode = SimulatedOrder(chunk)
    original = model.forward

    def forward(*args, **kwargs):
        with mode:
            return original(*args, **kwargs)

    model.forward = forward
    model.simulated_order = mode
    return mode
