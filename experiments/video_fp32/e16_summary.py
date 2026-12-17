"""E16 summary (experiments/E16_fp32-input-matched-start.md). Host.

  python3 experiments/video_fp32/e16_summary.py --out X.json

Per prompt (p000, p012, p024, p036; seed 1001), relative RMS per step rms(a - b) / rms(b), b the unperturbed run:
FP32 pair cast-fp32 vs E14's `fast`; BF16 pair cast-bf16 vs v2. Both start from the same noise pair (A, C), so they are
matched in the scheduler latents and in the step-0 transformer input. Primary: final (step 49) ratio FP32 pair / BF16 pair,
median over prompts. Also, from E14's per-prompt files: linearity in FP32 (cast-fp32 pair / pert-fp32 pair, final) and the
scheduler-latent effect in BF16 (cast-bf16 pair / pert-bf16 pair, final). Preconditions checked: noise hash in every
manifest, step 0 of both new pairs within 2x of 5.9e-4.
"""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
from patch_and_steps import rel_rms

RUNS = ["p000_s1001", "p012_s1001", "p024_s1001", "p036_s1001"]
E14 = Path("runs/e14-fp32-denoiser")
E14A = Path("runs/analysis/2026-10-19/e14")
E16 = Path("runs/e16-input-matched")
V2 = Path("runs/wan5b-bridge-v2/diffusers-bf16")
NOISE_SHA = "5fc80af85dd1681743f1214f5c0e560135b0a7dd24305ebc14b603554f605084"


def curve(a: Path, b: Path):
    return [rel_rms(torch.load(a / "step_latents" / f"step_{k:03d}.pt"), torch.load(b / "step_latents" / f"step_{k:03d}.pt"))
            for k in range(50)]


def get(runs, x, y):
    return runs.get(f"{x}|{y}") or runs[f"{y}|{x}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    per = {}
    for run in RUNS:
        for arm in ("cast-fp32", "cast-bf16"):
            sha = json.loads((E16 / arm / run / "manifest.json").read_text())["noise_sha256"]
            if sha != NOISE_SHA:
                raise RuntimeError(f"{arm}/{run}: noise {sha}")
        c32, c16 = curve(E16 / "cast-fp32" / run, E14 / "fast" / run), curve(E16 / "cast-bf16" / run, V2 / run)
        for name, c in (("cast-fp32", c32), ("cast-bf16", c16)):
            if not 0.5 * 5.94e-4 <= c[0] <= 2 * 5.94e-4:
                raise RuntimeError(f"{name}/{run}: step 0 {c[0]:.3g} not within 2x of 5.9e-4")
        R = json.loads((E14A / f"{run}.json").read_text())["runs"]
        m32, m16 = get(R, "pert-fp32", "fast"), get(R, "pert-bf16", "v2")
        per[run] = {"ratio_final_cast_fp32_over_cast_bf16": c32[49] / c16[49],
                    "ratio_final_pert_fp32_over_pert_bf16": m32[49] / m16[49],
                    "linearity_fp32_cast_over_pert": c32[49] / m32[49], "bf16_cast_over_pert": c16[49] / m16[49],
                    "curves": {"cast_fp32": c32, "cast_bf16": c16, "pert_fp32": m32, "pert_bf16": m16}}
    summ = {k: median(p[k] for p in per.values()) for k in
            ("ratio_final_cast_fp32_over_cast_bf16", "ratio_final_pert_fp32_over_pert_bf16",
             "linearity_fp32_cast_over_pert", "bf16_cast_over_pert")}
    for arm in ("cast_fp32", "cast_bf16", "pert_fp32", "pert_bf16"):
        for s in (0, 9, 19, 29, 39, 49):
            summ[f"{arm}_step{s}"] = median(p["curves"][arm][s] for p in per.values())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summ, "per_prompt": per}, indent=2))
    for k, p in per.items():
        print(k, {n: round(v, 4) for n, v in p.items() if n != "curves"})
    print("median", {k: float(f"{v:.3g}") for k, v in summ.items()})


if __name__ == "__main__":
    main()
