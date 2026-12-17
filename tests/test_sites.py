import pytest
import torch

from crova import sites
from crova.models import load_model

IDS = torch.tensor([[5, 17, 42, 8, 60, 11, 23]])


def _logits(model, ids=IDS, **kwargs):
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False, **kwargs).logits


@pytest.fixture(params=["tiny_dense", "tiny_moe", "tiny_jais"])
def path(request):
    return request.getfixturevalue(request.param)


def test_native_equals_transformers(path):
    plain = _logits(load_model(path, device="cpu"))
    native = _logits(load_model(path, precision="sites", sites="native", device="cpu"))
    assert native.dtype == torch.bfloat16
    assert torch.equal(native, plain)


def test_fp32_equals_fp32_model(path):
    upcast = load_model(path, precision="fp32", device="cpu")
    every = load_model(path, precision="sites", sites="fp32", device="cpu")
    out = _logits(every)
    assert out.dtype == torch.float32
    # same arithmetic in the same order; BF16 weights are exact in FP32
    torch.testing.assert_close(out, _logits(upcast), atol=1e-6, rtol=1e-6)


def test_every_single_site_runs_and_changes_little(path):
    model = load_model(path, precision="sites", sites="native", device="cpu")
    executor = model.site_executor
    native = _logits(model).float()
    for site in sites.ARCH_SITES[executor.arch] + sites.MODEL_SITES:
        executor.set(f"on:{site}")
        out = _logits(model).float()
        assert torch.isfinite(out).all(), site
        assert (out - native).abs().max() < 0.5, site


def test_all_sites_on_equals_fp32(path):
    model = load_model(path, precision="sites", sites="on:all+final_norm+head", device="cpu")
    every = load_model(path, precision="sites", sites="fp32", device="cpu")
    assert torch.equal(_logits(model), _logits(every))


def test_off_inverts_on(path):
    model = load_model(path, precision="sites", sites="off:all+final_norm+head", device="cpu")
    native = load_model(path, device="cpu")
    assert torch.equal(_logits(model), _logits(native))


def test_plan_parsing(tiny_dense):
    model = load_model(tiny_dense, precision="sites", sites="native", device="cpu")
    plan = sites.plan_of("on:residual+head,q@2-3", "llama", 10)
    assert (None, "head") in plan.flipped and (0, "add1") in plan.flipped and (9, "add2") in plan.flipped
    assert (2, "q") in plan.flipped and (1, "q") not in plan.flipped
    for bad in ("on:experts", "on:nonsense", "on:q@10", "half:q", "on:"):
        with pytest.raises(ValueError):
            sites.plan_of(bad, "llama", 10)
    assert model.site_executor.n_layers == 10


def test_kv_cache_generation_matches(tiny_dense):
    plain = load_model(tiny_dense, device="cpu")
    native = load_model(tiny_dense, precision="sites", sites="native", device="cpu")
    kwargs = dict(attention_mask=torch.ones_like(IDS), do_sample=False, max_new_tokens=8,
                  eos_token_id=None, pad_token_id=0, use_cache=True)
    with torch.no_grad():
        assert torch.equal(plain.generate(IDS, **kwargs), native.generate(IDS, **kwargs))


def test_router_logits_recorded(tiny_moe):
    from crova.capture import position_logits

    plain = position_logits(load_model(tiny_moe, device="cpu"), [5, 17, 42], [8, 60, 11], moe=True)
    native = position_logits(load_model(tiny_moe, precision="sites", sites="native", device="cpu"),
                             [5, 17, 42], [8, 60, 11], moe=True)
    assert torch.equal(plain["router_logits"], native["router_logits"])
    assert torch.equal(plain["logits"], native["logits"])


def test_needs_bf16_eager(tiny_dense):
    model = load_model(tiny_dense, precision="fp32", device="cpu")
    with pytest.raises(ValueError):
        sites.SiteExecutor(model)


def test_sweep_matches_separate_forwards(tiny_dense, tmp_path):
    from conftest import make_workload

    from crova import capture, io
    from crova.sweep import run, summarize_sweep

    workload = make_workload(tmp_path / "workload")
    base = {"model": tiny_dense, "workload": str(workload), "device": "cpu", "splits": ["development"]}
    capture.generate({**base, "output": str(tmp_path / "responses"), "max_new_tokens": 6})
    capture.forward({**base, "responses": str(tmp_path / "responses"), "output": str(tmp_path / "ref")})
    capture.forward({**base, "responses": str(tmp_path / "responses"), "output": str(tmp_path / "x"),
                     "precision": "fp32"})
    settings = ["native", "on:head", "on:residual"]
    run({**base, "responses": str(tmp_path / "responses"), "settings": settings,
         "references": {"ref": str(tmp_path / "ref")}, "exact": str(tmp_path / "x"),
         "output": str(tmp_path / "sweep")})
    capture.forward({**base, "responses": str(tmp_path / "responses"), "precision": "sites",
                     "sites": "on:head", "reference": str(tmp_path / "ref"),
                     "exact": str(tmp_path / "x"), "output": str(tmp_path / "single")})
    ids = io.read_json(workload / "manifest.json")["splits"]["development"]
    pooled = summarize_sweep(tmp_path / "sweep", settings, "ref", ids)
    for cid in ids:
        a = io.read_json(io.case_file(tmp_path / "sweep" / "on_head" / "ref", cid, ".stats.json"))
        b = io.read_json(io.case_file(tmp_path / "single", cid, ".stats.json"))
        assert a == b
    assert pooled["native"]["raw_logit_mse"] == 0
    assert pooled["on:head"]["dec_a"] > 0
