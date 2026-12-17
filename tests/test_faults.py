import pytest
import torch

from crova import faults
from crova.models import load_model


def test_quantize_rows_levels():
    w = torch.randn(4, 64)
    q = faults.quantize_rows(w, 4)
    for row in q:
        assert row.unique().numel() <= 15  # 2 * 7 + 1 levels
    assert (faults.quantize_rows(w, 16) - w).abs().max() < 1e-3


@pytest.mark.parametrize("spec,changed", [("w8", 70), ("eps=1e-3", 21), ("head=1:0", 1)])
def test_weight_and_setting_faults(tiny_dense, spec, changed):
    healthy = load_model(tiny_dense, device="cpu")
    model = load_model(tiny_dense, device="cpu")
    record = faults.apply(model, spec)
    assert record["changed"] == changed
    ids = torch.tensor([[5, 17, 42, 8]])
    with torch.no_grad():
        assert not torch.equal(model(input_ids=ids).logits, healthy(input_ids=ids).logits)


def test_head_fault_zeroes_columns(tiny_dense):
    model = load_model(tiny_dense, fault="head=2:1", device="cpu")
    attn = model.model.layers[2].self_attn
    block = attn.o_proj.weight[:, attn.head_dim:2 * attn.head_dim]
    assert block.abs().sum() == 0 and attn.o_proj.weight.abs().sum() > 0


def test_rope_scaling_off(tiny_llama3, tiny_dense):
    model = load_model(tiny_llama3, device="cpu")
    before = model.model.rotary_emb.inv_freq.clone()
    faults.apply(model, "rope-scaling-off")
    assert not torch.equal(before, model.model.rotary_emb.inv_freq)
    with pytest.raises(ValueError):
        faults.apply(load_model(tiny_dense, device="cpu"), "rope-scaling-off")


def test_unknown_and_inapplicable(tiny_dense):
    model = load_model(tiny_dense, device="cpu")
    for spec in ("w1", "w99", "nonsense", "bias=0"):
        with pytest.raises((ValueError, RuntimeError)):
            faults.apply(model, spec)
    assert faults.apply(model, "healthy") == {"fault": "healthy", "changed": 0}
