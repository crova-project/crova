"""The simulated accumulation order needs a GPU with Triton; skipped on CPU."""
import pytest
import torch

from crova import accsim

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _reverse_chunk_reference(a, b, chunk):
    """float64 emulation: FP32 chunk partials added in reverse order, one final rounding."""
    K = a.shape[-1]
    acc = torch.zeros(a.shape[0], b.shape[1], dtype=torch.float32, device=a.device)
    for start in reversed(range(0, K, chunk)):
        part = (a[:, start:start + chunk].double() @ b[start:start + chunk].double()).float()
        acc = acc + part
    return acc


def test_parse():
    assert accsim.parse("native") is None and accsim.parse(None) is None
    assert accsim.parse("reverse-chunks-32") == 32
    for bad in ("chunks-32", "reverse-chunks-x", "fp32"):
        with pytest.raises(ValueError):
            accsim.parse(bad)


@gpu
@pytest.mark.parametrize("chunk", [32, 64])
def test_matches_float64_emulation(chunk):
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(37, 300, device="cuda", generator=g).to(torch.bfloat16)
    b = torch.randn(300, 50, device="cuda", generator=g).to(torch.bfloat16)
    out = accsim.bmm(a[None], b[None], chunk, out_fp32=True)[0]
    expected = _reverse_chunk_reference(a, b, chunk)
    # each chunk's dot product is exact up to FP32 rounding; partial order is the one that matters
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-5)


@gpu
def test_model_forward_differs_slightly(tiny_dense):
    from crova.models import load_model

    ids = torch.tensor([[5, 17, 42, 8, 60, 11]], device="cuda")
    native = load_model(tiny_dense)
    simulated = load_model(tiny_dense, matmul_order="reverse-chunks-32")
    with torch.no_grad():
        a, b = native(input_ids=ids).logits, simulated(input_ids=ids).logits
    assert simulated.simulated_order.counts["linear"] > 0
    assert (a.float() - b.float()).abs().max() < 0.5


@gpu
def test_moe_experts_go_through_the_kernel(tiny_moe):
    from crova.models import load_model

    ids = torch.tensor([[5, 17, 42, 8, 60, 11]], device="cuda")
    simulated = load_model(tiny_moe, matmul_order="reverse-chunks-32")
    with torch.no_grad():
        logits = simulated(input_ids=ids).logits
    assert torch.isfinite(logits).all()
    assert simulated.simulated_order.counts["grouped"] > 0
