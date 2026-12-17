"""Compare two sets of runs of the same prompts, seeds and settings: the first three metric families (ADR 0024).

Built for NVIDIA (A100) against AMD (MI210); any two run folders work (e.g. v1 against v2 on one vendor). Runs on the
host (numpy + torch CPU). REF is the reference (NVIDIA, ADR 0001); OTHER the compared side. Each is a condition folder
of run directories <prompt>_s<seed>/ with manifest.json.

  python3 -m crova.video.analyze.crossvendor --ref runs/nvidia-wan5b-ref/diffusers-bf16 \
      --other runs/wan5b-bridge-v2/diffusers-bf16 [--seed-scale DIR] [--x0-seeds DIR] --out X.json

Pairs are the run names present in both. A pair counts only if both manifests agree on the inputs (noise hash, prompt,
negative prompt, model, size, frames, steps, guidance, timesteps); a mismatch is reported and the pair excluded.
Family 1, bit-identical: per pair, the number of equal leading step latents and the first differing step, and whether
the final latent, the float frames, the 8-bit frames and the predicted clean latents (x0, where both record them) are
equal. Family 2, how far apart: per prompt with every seed, r = mean over seeds of mean|ref - other| (final latents)
divided by the mean over the seed pairs of --seed-scale (default REF; at least two seeds of the prompt) of
mean|x_i - x_j| (as divergence.py, E05); median over prompts with a bootstrap 95% interval (2000 resamples, seed 0);
and, where both keep step latents, the relative RMS per step. With one REF seed (the NVIDIA pilot), the seed scale
must come from another folder (AMD's v2); the output names the folder. Prompts without a seed scale are listed.
Family 3, predicted video (ADR 0024, E22): where both keep x0 tensors, D_4(i) = RMS of the 4x4-average-pooled x0
difference on the 24 x 48 crop, divided by the mean D_4 over the seed pairs of --x0-seeds (default REF; at least two
seeds of that prompt with x0 tensors), per step; the commitment step of D_4 at tau = 0.1. Medians with min and max.
Seed-scale runs must agree with the pair's REF run on every input but the noise, or they are left out (reported).
Also reported per side: the devices, kernel-selection settings, offload, and the largest peak memory.
"""
import argparse
import json
import random
import statistics
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F

INPUT_KEYS = ("noise_sha256", "prompt", "negative_prompt", "model", "height", "width", "frames", "steps", "guidance",
              "timesteps")
H, W, S, TAU = 24, 48, 4, 0.1
STEPS_REPORTED = (0, 10, 25, 40, 49)


SEED_KEYS = tuple(k for k in INPUT_KEYS if k != "noise_sha256")


def runs(d: Path) -> dict[str, dict]:
    return {p.parent.name: json.loads(p.read_text()) for p in sorted(d.glob("*_s*/manifest.json"))}


def split(name: str) -> tuple[str, int]:
    p, s = name.rsplit("_s", 1)
    return p, int(s)


def lat(path: Path) -> torch.Tensor:
    return torch.load(path).double()


def mad(a, b) -> float:
    return float((a - b).abs().mean())


def boot_median(xs, n=2000, seed=0):
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choice(xs) for _ in xs) for _ in range(n))
    return [meds[int(0.025 * n)], meds[int(0.975 * n) - 1]]


def first_diff(a: list, b: list) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def d4(x: torch.Tensor, y: torch.Tensor) -> float:
    z = F.avg_pool3d((x - y)[..., :H, :W], kernel_size=(1, S, S))
    return z.pow(2).mean().sqrt().item()


def commitment(d, tau):
    for i in range(len(d)):
        if all(d[j] <= (1 + tau) * d[i] for j in range(i, len(d))):
            return i
    return len(d) - 1


def x0(d: Path, name: str, steps: int) -> list[torch.Tensor] | None:
    p = d / name / "pred_x0"
    return [lat(p / f"step_{i:03d}.pt") for i in range(steps)] if p.exists() else None


def spread(vals):
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals), "n": len(vals)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--other", type=Path, required=True)
    ap.add_argument("--seed-scale", type=Path, help="folder whose seed pairs give the latent seed scale (default --ref)")
    ap.add_argument("--x0-seeds", type=Path, help="folder whose seed pairs give the x0 seed scale (default --ref)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ref, oth = runs(args.ref), runs(args.other)
    names = sorted(set(ref) & set(oth))
    if not names:
        raise SystemExit(f"no run in both {args.ref} and {args.other}")
    excluded, pairs = {}, []
    for n in names:
        bad = [k for k in INPUT_KEYS if ref[n].get(k) != oth[n].get(k)]
        if bad:
            excluded[n] = f"inputs differ: {', '.join(bad)}"
        else:
            pairs.append(n)
    out = {"ref": str(args.ref), "other": str(args.other), "pairs": len(pairs), "excluded": excluded,
           "only_in_ref": sorted(set(ref) - set(oth)), "only_in_other": sorted(set(oth) - set(ref)),
           "dirty_runs": sorted(f"{side}:{n}" for side, ms in (("ref", ref), ("other", oth))
                                for n in pairs if ms[n]["git_dirty"]),
           "peak_mem_gb_max": {side: max(ms[n].get("peak_mem_gb") or 0 for n in pairs)
                               for side, ms in (("ref", ref), ("other", oth))},
           "kernel_selection": {side: sorted({json.dumps({k: ms[n].get(k) for k in
                                ("device", "cudnn_benchmark", "miopen_find_mode", "offload")}) for n in pairs})
                                for side, ms in (("ref", ref), ("other", oth))}}

    # Family 1
    f1 = {}
    for n in pairs:
        a, b = ref[n], oth[n]
        fd = first_diff(a["step_latent_sha256"], b["step_latent_sha256"])
        row = {"first_diff_step": fd, "equal_leading_steps": len(a["step_latent_sha256"]) if fd is None else fd,
               "final_equal": a["final_latent_sha256"] == b["final_latent_sha256"],
               "frames_equal": a["frames_sha256"] == b["frames_sha256"],
               "frames_uint8_equal": a["frames_uint8_sha256"] == b["frames_uint8_sha256"]}
        if "pred_x0_sha256" in a and "pred_x0_sha256" in b:
            row["x0_first_diff_step"] = first_diff(a["pred_x0_sha256"], b["pred_x0_sha256"])
        f1[n] = row
    fds = [r["first_diff_step"] for r in f1.values() if r["first_diff_step"] is not None]
    x0r = [r for r in f1.values() if "x0_first_diff_step" in r]
    out["family1"] = {"final_equal": sum(r["final_equal"] for r in f1.values()),
                      "x0_equal": sum(r["x0_first_diff_step"] is None for r in x0r), "x0_compared": len(x0r),
                      "frames_equal": sum(r["frames_equal"] for r in f1.values()),
                      "frames_uint8_equal": sum(r["frames_uint8_equal"] for r in f1.values()),
                      "first_diff_step": spread(fds) if fds else None, "runs": f1}

    # Family 2
    by_prompt = {}
    for n in pairs:
        p, s = split(n)
        by_prompt.setdefault(p, []).append(s)
    def scale_runs(folder: Path, folder_runs: dict, p: str, need_x0: bool) -> list[str]:
        """Runs of prompt p in folder usable for a seed scale: inputs (but the noise) equal to p's REF runs."""
        anchor = ref[next(n for n in pairs if split(n)[0] == p)]
        ok = []
        for m in sorted(folder_runs):
            if split(m)[0] != p or (need_x0 and not (folder / m / "pred_x0").exists()):
                continue
            bad = [k for k in SEED_KEYS if folder_runs[m].get(k) != anchor.get(k)]
            if bad:
                skipped_scale.append(f"{folder}/{m}: {', '.join(bad)} differ")
            else:
                ok.append(m)
        return ok

    skipped_scale = []
    ss = args.seed_scale or args.ref
    ss_runs = ref if ss == args.ref else runs(ss)
    rows, curves, no_scale = {}, {}, []
    for p, seeds in sorted(by_prompt.items()):
        sr = scale_runs(ss, ss_runs, p, need_x0=False)
        if len(sr) < 2:
            no_scale.append(p)
            continue
        L = {m: lat(ss / m / "final_latent.pt") for m in sr}
        alg = [mad(lat(args.ref / f"{p}_s{s}" / "final_latent.pt"), lat(args.other / f"{p}_s{s}" / "final_latent.pt"))
               for s in sorted(seeds)]
        seedp = [mad(L[i], L[j]) for i, j in combinations(sr, 2)]
        rows[p] = {"seeds": sorted(seeds), "seed_scale_runs": sr, "diff": alg, "seed_pairs": seedp,
                   "r": statistics.mean(alg) / statistics.mean(seedp)}
    for n in pairs:
        sa, sb = args.ref / n / "step_latents", args.other / n / "step_latents"
        if sa.exists() and sb.exists():
            c = []
            for k in range(len(ref[n]["step_latent_sha256"])):
                x, y = lat(sa / f"step_{k:03d}.pt"), lat(sb / f"step_{k:03d}.pt")
                c.append(float((x - y).pow(2).mean().sqrt() / x.pow(2).mean().sqrt()))
            curves[n] = c
    rs = [r["r"] for r in rows.values()]
    out["family2"] = {"seed_scale_folder": str(ss), "prompts_without_seed_scale": no_scale, "prompts": len(rs), "r_median": statistics.median(rs) if rs else None,
                      "r_median_ci95": boot_median(rs) if len(rs) > 1 else None, "per_prompt": rows,
                      "step_rel_rms": curves}

    # Family 3
    xs = args.x0_seeds or args.ref
    xs_runs = runs(xs)
    f3 = {}
    for n in pairs:
        steps = len(ref[n]["step_latent_sha256"])
        a, b = x0(args.ref, n, steps), x0(args.other, n, steps)
        if a is None or b is None:
            continue
        p, _ = split(n)
        seed_runs = scale_runs(xs, xs_runs, p, need_x0=True)
        if len(seed_runs) < 2:
            continue
        X = {m: x0(xs, m, steps) for m in seed_runs}
        dpair = [d4(a[i], b[i]) for i in range(steps)]
        dseed = [statistics.mean(d4(X[u][i], X[v][i]) for u, v in combinations(seed_runs, 2)) for i in range(steps)]
        f3[n] = {"seed_runs": seed_runs, "d4": dpair, "d4_seed": dseed,
                 "r4": [x / y for x, y in zip(dpair, dseed)], "commitment_tau0.1": commitment(dpair, TAU)}
    out["family3"] = {"pairs": len(f3), "x0_seed_folder": str(xs), "runs": f3}
    out["seed_scale_runs_left_out"] = sorted(set(skipped_scale))
    if f3:
        out["family3"]["r4_by_step"] = {i: spread([r["r4"][i] for r in f3.values()]) for i in STEPS_REPORTED}
        out["family3"]["commitment"] = spread([r["commitment_tau0.1"] for r in f3.values()])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    summary = {k: out[k] for k in ("pairs", "excluded", "dirty_runs", "kernel_selection", "peak_mem_gb_max",
                                   "seed_scale_runs_left_out")}
    summary["family1"] = {k: v for k, v in out["family1"].items() if k != "runs"}
    summary["family2"] = {k: out["family2"][k] for k in ("seed_scale_folder", "prompts_without_seed_scale", "prompts",
                                                          "r_median", "r_median_ci95")}
    summary["family3"] = {k: v for k, v in out["family3"].items() if k != "runs"}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
