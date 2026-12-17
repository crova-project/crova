import math

import torch

from crova import metrics


def test_sq_err_splits_into_target_reference_and_shared_parts():
    g = torch.Generator().manual_seed(0)
    exact = torch.randn(10, 50, generator=g)
    reference = (exact + 0.01 * torch.randn(10, 50, generator=g)).to(torch.bfloat16)
    target = (exact + 0.01 * torch.randn(10, 50, generator=g)).to(torch.bfloat16)
    response = torch.arange(10)
    stats = metrics.case_stats({"logits": reference, "response": response},
                               {"logits": target, "response": response},
                               exact={"logits": exact, "response": response})
    assert math.isclose(stats["sq_err"], stats["dec_a"] + stats["dec_r"] - 2 * stats["dec_c"],
                        rel_tol=1e-5)
    summary = metrics.summarize({"case": stats})
    assert math.isclose(summary["raw_logit_mse"],
                        summary["dec_a"] + summary["dec_r"] - 2 * summary["dec_c"], rel_tol=1e-5)


def test_identical_rounding_is_fully_shared():
    exact = torch.randn(4, 30)
    rounded = exact.to(torch.bfloat16)
    response = torch.arange(4)
    stats = metrics.case_stats({"logits": rounded, "response": response},
                               {"logits": rounded, "response": response},
                               exact={"logits": exact, "response": response})
    assert stats["sq_err"] == 0
    assert math.isclose(stats["dec_c"], stats["dec_a"]) and math.isclose(stats["dec_a"], stats["dec_r"])
