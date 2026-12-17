"""Algorithm-selection difference against the seed spread, in latent and frame space (experiments/E05).

Runs on the host (numpy + torch CPU). Writes one JSON.

  python3 -m crova.video.analyze.divergence --out X.json [--frames]

Latent space (primary), per prompt of diffusers-bf16, from final latents:
  algorithm selection  a = mean over seeds of mean|v1 - v2|                        (4 values per prompt)
  seed spread          s = mean over the 6 seed pairs of mean|v2_si - v2_sj|
  r = a / s; also the v1 controlled / shipped bridge against v1's own seed spread (same campaign).
Step-wise (seed 1001, step latents kept): relative RMS |v1 - v2| per step.
Frame space (--frames), seed 1001 vs 1002, all frames decoded by decode_latent.py under the rule (E02, E05):
  algorithm selection = v1 latent decoded vs v2 latent decoded (denoiser part only), seed spread = v2 s1001 vs
  v2 s1002; mean abs, PSNR, SSIM on 4x-downsampled luminance; PSNR gap = PSNR(alg) - PSNR(seed).
Motion proxy: mean abs between consecutive frames of v2 s1001 (tool decode). Intervals: bootstrap over prompts.
"""
import argparse
import json
import random
import statistics
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

V1, V2 = Path("runs/wan5b-bridge-v1"), Path("runs/wan5b-bridge-v2")
DEC = Path("runs/e02-decode-tool")
SEEDS = [1001, 1002, 1003, 1004]


def lat(root: Path, cond: str, p: str, s: int) -> torch.Tensor:
    return torch.load(root / cond / f"{p}_s{s}" / "final_latent.pt").double()


def mad(a, b) -> float:
    return float((a - b).abs().mean())


def boot_median(xs, n=2000, seed=0):
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choice(xs) for _ in xs) for _ in range(n))
    return [meds[int(0.025 * n)], meds[int(0.975 * n) - 1]]


def ssim_lum(a: np.ndarray, b: np.ndarray, win: int = 7) -> float:
    """Mean SSIM over frames on 4x-downsampled luminance, uniform window (data range 1)."""
    def lum(x):
        y = x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114
        T, H, W = y.shape
        return y[:, :H // 4 * 4, :W // 4 * 4].reshape(T, H // 4, 4, W // 4, 4).mean(axis=(2, 4))

    def box(x):
        c = np.cumsum(np.cumsum(np.pad(x, ((0, 0), (1, 0), (1, 0))), axis=1), axis=2)
        return (c[:, win:, win:] - c[:, :-win, win:] - c[:, win:, :-win] + c[:, :-win, :-win]) / win ** 2

    x, y = lum(a.astype(np.float64)), lum(b.astype(np.float64))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mx, my = box(x), box(y)
    vx, vy, cxy = box(x * x) - mx ** 2, box(y * y) - my ** 2, box(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return float(s.mean())


def frame_pair(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    mse = float((d ** 2).mean())
    return {"mean_abs": float(d.mean()), "psnr_db": 10 * np.log10(1 / mse) if mse else float("inf"),
            "ssim_lum4": ssim_lum(a, b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", action="store_true")
    args = ap.parse_args()
    import tomllib  # here, not at the top: lpips_videos.py imports this module under Python 3.10 (E08)
    prompts = tomllib.loads(Path("configs/prompts/vbench48_v1.toml").read_text())["prompts"]
    rows = []
    for pr in prompts:
        p = pr["id"]
        cond = "diffusers-bf16"
        v1 = {s: lat(V1, cond, p, s) for s in SEEDS}
        v2 = {s: lat(V2, cond, p, s) for s in SEEDS}
        a = [mad(v1[s], v2[s]) for s in SEEDS]
        s2 = [mad(v2[i], v2[j]) for i, j in combinations(SEEDS, 2)]
        s1 = [mad(v1[i], v1[j]) for i, j in combinations(SEEDS, 2)]
        row = {"prompt": p, "category": pr.get("category"), "alg": a, "seed_pairs_v2": s2,
               "r": statistics.mean(a) / statistics.mean(s2),
               "r_range_over_pairs": [statistics.mean(a) / max(s2), statistics.mean(a) / min(s2)]}
        for b in ("fastvideo-controlled", "fastvideo-shipped"):
            row[f"r_bridge_{b}"] = statistics.mean(mad(v1[s], lat(V1, b, p, s)) for s in SEEDS) / statistics.mean(s1)
        st1 = V1 / cond / f"{p}_s1001" / "step_latents"
        st2 = V2 / cond / f"{p}_s1001" / "step_latents"
        if st1.exists() and st2.exists():
            curve = []
            for k in range(50):
                x = torch.load(st1 / f"step_{k:03d}.pt").double(); y = torch.load(st2 / f"step_{k:03d}.pt").double()
                curve.append(float((x - y).pow(2).mean().sqrt() / x.pow(2).mean().sqrt()))
            row["step_rel_rms_v1_v2_s1001"] = curve
        if args.frames:
            f = lambda camp, c, run: np.load(DEC / camp / c / run / "frames.npy")
            v1f, v2f = f("wan5b-bridge-v1", cond, f"{p}_s1001"), f("wan5b-bridge-v2", cond, f"{p}_s1001")
            v2f2 = f("wan5b-bridge-v2", "diffusers-bf16-s1002", f"{p}_s1002")
            fa, fs = frame_pair(v1f, v2f), frame_pair(v2f, v2f2)
            row["frames"] = {"alg": fa, "seed": fs, "r_mean_abs": fa["mean_abs"] / fs["mean_abs"],
                             "psnr_gap_db": fa["psnr_db"] - fs["psnr_db"],
                             "motion": float(np.abs(np.diff(v2f.astype(np.float32), axis=0)).mean())}
        rows.append(row)
        print(p, round(row["r"], 3), flush=True)
    rs = [r["r"] for r in rows]
    summary = {"prompts": len(rows), "r_median": statistics.median(rs), "r_median_ci95": boot_median(rs),
               "frac_r_gt_0.8": sum(r > 0.8 for r in rs) / len(rs),
               "r_bridge_controlled_median": statistics.median(r["r_bridge_fastvideo-controlled"] for r in rows),
               "r_bridge_shipped_median": statistics.median(r["r_bridge_fastvideo-shipped"] for r in rows)}
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["r"])
    summary["r_median_by_category"] = {k: statistics.median(v) for k, v in sorted(by_cat.items(), key=str)}
    if args.frames:
        fr = [r["frames"] for r in rows]
        mo = [x["motion"] for x in fr]
        rf = [x["r_mean_abs"] for x in fr]
        rank = lambda xs: [sorted(xs).index(x) for x in xs]
        summary["frames"] = {
            "r_mean_abs_median": statistics.median(rf), "r_mean_abs_median_ci95": boot_median(rf),
            "psnr_gap_db_median": statistics.median(x["psnr_gap_db"] for x in fr),
            "alg_psnr_median": statistics.median(x["alg"]["psnr_db"] for x in fr),
            "seed_psnr_median": statistics.median(x["seed"]["psnr_db"] for x in fr),
            "alg_ssim_median": statistics.median(x["alg"]["ssim_lum4"] for x in fr),
            "seed_ssim_median": statistics.median(x["seed"]["ssim_lum4"] for x in fr),
            "spearman_r_vs_motion": float(np.corrcoef(rank(rf), rank(mo))[0, 1]),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "prompts": rows}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
