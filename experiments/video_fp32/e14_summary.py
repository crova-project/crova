"""E14 summary (experiments/E14_fp32-denoiser-amplification.md) from patch_and_steps.py outputs, one per prompt.

  python3 experiments/video_fp32/e14_summary.py runs/analysis/2026-10-19/e14/p*_s1001.json --out X.json

Primary: final (step 49) relative RMS, matched start: FP32 pair (pert-fp32 vs fast) / BF16 pair (pert-bf16 vs v2),
median over prompts. Secondary: solver pair FP32 (forced vs fast) vs BF16 (v1 vs v2): step 0, final, growth factor,
mean per-step log-slope in steps 10-49. Also the FP32 intervention's own perturbation (fast vs v2).
r (E05's definition): mean abs final-latent distance / the prompt's v2 seed spread (mean over 6 seed pairs, E05 file).
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median

import torch

E05 = Path("runs/analysis/2026-10-18/e05_latent.json")
E14 = Path("runs/e14-fp32-denoiser")
V = {"v1": Path("runs/wan5b-bridge-v1/diffusers-bf16"), "v2": Path("runs/wan5b-bridge-v2/diffusers-bf16")}
R_PAIRS = [("forced", "fast"), ("v1", "v2"), ("pert-fp32", "fast"), ("pert-bf16", "v2"), ("fast", "v2")]


def final(name, run):
    return torch.load((V[name] if name in V else E14 / name) / run / "final_latent.pt").double()


def get(runs, x, y):
    return runs.get(f"{x}|{y}") or runs[f"{y}|{x}"]


def curve_stats(c):
    return {"step0": c[0], "final": c[49], "growth": c[49] / c[0],
            "log_slope_10_49": (math.log(c[49]) - math.log(c[10])) / 39}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    spread = {e["prompt"]: sum(e["seed_pairs_v2"]) / len(e["seed_pairs_v2"]) for e in json.loads(E05.read_text())["prompts"]}
    per = {}
    for f in a.files:
        R = json.loads(f.read_text())["runs"]
        m32, m16 = get(R, "pert-fp32", "fast"), get(R, "pert-bf16", "v2")
        s32, s16 = get(R, "forced", "fast"), get(R, "v1", "v2")
        per[f.stem] = {"matched_fp32": curve_stats(m32), "matched_bf16": curve_stats(m16),
                       "matched_ratio_final": m32[49] / m16[49],
                       "solver_fp32": curve_stats(s32), "solver_bf16": curve_stats(s16),
                       "solver_ratio_final": s32[49] / s16[49], "solver_ratio_growth": (s32[49] / s32[0]) / (s16[49] / s16[0]),
                       "fp32_vs_bf16_v2": curve_stats(get(R, "fast", "v2")),
                       "r": {f"{x}|{y}": float((final(x, f.stem) - final(y, f.stem)).abs().mean()) / spread[f.stem.split("_")[0]]
                             for x, y in R_PAIRS},
                       "curves": {"matched_fp32": m32, "matched_bf16": m16, "solver_fp32": s32, "solver_bf16": s16}}
    summ = {k: median(p[k] for p in per.values()) for k in ("matched_ratio_final", "solver_ratio_final", "solver_ratio_growth")}
    for arm in ("matched_fp32", "matched_bf16", "solver_fp32", "solver_bf16", "fp32_vs_bf16_v2"):
        for s in ("step0", "final", "growth", "log_slope_10_49"):
            summ[f"{arm}_{s}"] = median(p[arm][s] for p in per.values())
    for x, y in R_PAIRS:
        summ[f"r_{x}|{y}"] = median(p["r"][f"{x}|{y}"] for p in per.values())
    a.out.write_text(json.dumps({"summary": summ, "per_prompt": per}, indent=2))
    for k, p in per.items():
        print(k, " ".join(f"{n}={p[n]:.3g}" for n in ("matched_ratio_final", "solver_ratio_final", "solver_ratio_growth")))
        for arm in ("matched_fp32", "matched_bf16", "solver_fp32", "solver_bf16", "fp32_vs_bf16_v2"):
            print("  ", arm, " ".join(f"{s}={v:.3g}" for s, v in p[arm].items()))
    print("median", {k: float(f"{v:.3g}") for k, v in summ.items()})


if __name__ == "__main__":
    main()
