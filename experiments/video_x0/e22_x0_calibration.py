"""E22: predicted-clean-latent (x0) distances per step and pooling scale, algorithm pair against seed pairs.

Every quantity is computed on the latent cropped to H x W = 24 x 48 (so all pooling factors s in {1, 2, 4, 8} cover
the same region; s = 1 is also reported uncropped). P_s average-pools H and W by s. Unnormalised distance
D_s(a, b, i) = RMS(P_s(x0_a,i) - P_s(x0_b,i)); the ratio r_s(i) = D_s(alg, i) / mean of the seed pairs' D_s(i), with
the algorithm pair `timing` vs `rule` at seed 1001 and the seed pairs `rule` 1001-1002, 1001-1003, 1002-1003.
Velocity ratio r^v(i): the same with v = (x_in - x0) / sigma, x_in the step's input latent (the noise at step 0, else
the previous step latent), from v1's and v2's saved step latents (seed 1001) and E22's `rule` seed 1002 (--save-full);
one seed pair (1001-1002). Commitment of a curve D: min{i : D(j) <= (1 + tau) D(i) for all j >= i}; per-run
convergence: min{i : RMS(P_s(x0_j) - P_s(x0_49)) / RMS(P_s(x0_49)) <= tau for all j >= i}; tau in {0.05, 0.1, 0.2}.
Equivalence tests: 95% prompt-bootstrap interval of the mean over steps 10-49 of log(r_4 / r_1) (x0 against x0) and of
log(r_4 / r^v_1) (coarse x0 against raw velocity) inside +-log(1.1). Every run's manifest is re-checked against v1/v2;
a prompt with a failed or missing run is dropped from every pair (experiments/E22_x0-calibration.md).

  python3 experiments/video_x0/e22_x0_calibration.py --out runs/analysis/2026-10-20/e22_x0_calibration.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("runs/e22-x0-calibration")
V1 = Path("runs/wan5b-bridge-v1/diffusers-bf16")
V2 = Path("runs/wan5b-bridge-v2/diffusers-bf16")
PROMPTS = ["p000", "p006", "p014", "p019", "p025", "p030", "p036", "p042"]
SEEDS = [1001, 1002, 1003]
SCALES = [1, 2, 4, 8]
TAUS = [0.05, 0.1, 0.2]
STEPS = 50
SEED_PAIRS = [(1001, 1002), (1001, 1003), (1002, 1003)]
H, W = 24, 48


def crop(x: torch.Tensor) -> torch.Tensor:
    return x[..., :H, :W]


def pool(x: torch.Tensor, s: int) -> torch.Tensor:
    return x if s == 1 else F.avg_pool3d(x, kernel_size=(1, s, s))


def rms(x: torch.Tensor) -> float:
    return x.pow(2).mean().sqrt().item()


def commitment(d, tau):
    for i in range(len(d)):
        if all(d[j] <= (1 + tau) * d[i] for j in range(i, len(d))):
            return i
    return len(d) - 1


def convergence(c, tau):
    for i in range(len(c)):
        if all(c[j] <= tau for j in range(i, len(c))):
            return i
    return len(c) - 1


def boot(v: np.ndarray, stat=np.median, n: int = 10000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    m = stat(v[idx], axis=1)
    return [float(stat(v)), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def check(prompt: str) -> list[str]:
    """Problems with a prompt's runs (empty if all preconditions hold)."""
    bad = []
    for arm, seeds in (("rule", SEEDS), ("timing", [1001])):
        for s in seeds:
            d = ROOT / arm / f"{prompt}_s{s}"
            mf = d / "manifest.json"
            if not mf.exists():
                bad.append(f"{arm} s{s}: missing"); continue
            m = json.loads(mf.read_text())
            ref = json.loads(((V1 if arm == "timing" else V2) / f"{prompt}_s{s}" / "manifest.json").read_text())
            for k in ("noise_sha256", "step_latent_sha256", "final_latent_sha256"):
                if m[k] != ref[k]:
                    bad.append(f"{arm} s{s}: {k} differs")
            if m.get("pred_x0_sha256", [None])[-1] != m["final_latent_sha256"] or not m.get("pred_x0_saved"):
                bad.append(f"{arm} s{s}: x0 missing or last x0 is not the final latent")
    return bad


def load(path: Path) -> torch.Tensor:
    return torch.load(path).double()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    excluded = {p: check(p) for p in PROMPTS}
    prompts = [p for p in PROMPTS if not excluded[p]]
    excluded = {p: v for p, v in excluded.items() if v}
    print("excluded:", excluded or "none", flush=True)

    D = {}      # D[pair][p][s] -> list over steps (unnormalised, cropped)
    D_full = {}  # uncropped s = 1
    Dv = {}     # velocity, cropped, s = 1: Dv[pair][p]
    conv = {}   # conv[run][s] -> list over steps
    sig = None
    for p in prompts:
        man = json.loads((ROOT / "rule" / f"{p}_s1001" / "manifest.json").read_text())
        sig = man["pred_x0_sigmas"]
        noise = {s: load(Path(json.loads((V2 / f"{p}_s{s}" / "manifest.json").read_text())["noise_file"]))
                 for s in (1001, 1002)}
        x0_last = {}
        for run in [("rule", s) for s in SEEDS] + [("timing", 1001)]:
            x0_last[run] = crop(load(ROOT / run[0] / f"{p}_s{run[1]}" / "pred_x0" / "step_049.pt"))
        for i in range(STEPS):
            x0 = {run: load(ROOT / run[0] / f"{p}_s{run[1]}" / "pred_x0" / f"step_{i:03d}.pt") for run in x0_last}
            pairs = {"alg": (("timing", 1001), ("rule", 1001))}
            pairs.update({f"seed:{a}-{b}": (("rule", a), ("rule", b)) for a, b in SEED_PAIRS})
            for name, (ra, rb) in pairs.items():
                D_full.setdefault(name, {}).setdefault(p, []).append(rms(x0[ra] - x0[rb]))
                for s in SCALES:
                    D.setdefault(name, {}).setdefault(p, {}).setdefault(s, []).append(
                        rms(pool(crop(x0[ra]), s) - pool(crop(x0[rb]), s)))
            for run in x0_last:
                for s in SCALES:
                    last = pool(x0_last[run], s)
                    conv.setdefault(f"{p}:{run[0]}:{run[1]}", {}).setdefault(s, []).append(
                        rms(pool(crop(x0[run]), s) - last) / rms(last))
            # velocity at the run's own input: x_in = noise (i = 0) or the previous step latent
            def x_in(base: Path, seed: int) -> torch.Tensor:
                if i == 0:
                    return noise[seed]
                return load(base / f"{p}_s{seed}" / "step_latents" / f"step_{i - 1:03d}.pt")
            v = {"timing": (x_in(V1, 1001) - x0[("timing", 1001)]) / sig[i],
                 "rule1001": (x_in(V2, 1001) - x0[("rule", 1001)]) / sig[i],
                 "rule1002": (x_in(ROOT / "rule", 1002) - x0[("rule", 1002)]) / sig[i]}
            Dv.setdefault("alg", {}).setdefault(p, []).append(rms(crop(v["timing"] - v["rule1001"])))
            Dv.setdefault("seed:1001-1002", {}).setdefault(p, []).append(rms(crop(v["rule1001"] - v["rule1002"])))
        print(f"{p} done", flush=True)

    seed_keys = [f"seed:{a}-{b}" for a, b in SEED_PAIRS]
    ratio = {s: np.array([[D["alg"][p][s][i] / np.mean([D[k][p][s][i] for k in seed_keys]) for i in range(STEPS)]
                          for p in prompts]) for s in SCALES}
    ratio_full = np.array([[D_full["alg"][p][i] / np.mean([D_full[k][p][i] for k in seed_keys]) for i in range(STEPS)]
                           for p in prompts])
    ratio_v = np.array([[Dv["alg"][p][i] / Dv["seed:1001-1002"][p][i] for i in range(STEPS)] for p in prompts])
    ratio_4_1pair = np.array([[D["alg"][p][4][i] / D["seed:1001-1002"][p][4][i] for i in range(STEPS)] for p in prompts])

    out = {"prompts": prompts, "excluded": excluded, "sigmas": sig, "crop_hw": [H, W]}
    out["ratio_median_ci"] = {str(s): [boot(ratio[s][:, i]) for i in range(STEPS)] for s in SCALES}
    out["ratio_per_prompt"] = {str(s): {p: ratio[s][j].tolist() for j, p in enumerate(prompts)} for s in SCALES}
    out["ratio_s1_uncropped_median"] = [float(np.median(ratio_full[:, i])) for i in range(STEPS)]
    out["ratio_velocity_s1_median_ci"] = [boot(ratio_v[:, i]) for i in range(STEPS)]
    out["ratio_velocity_s1_per_prompt"] = {p: ratio_v[j].tolist() for j, p in enumerate(prompts)}

    def equivalence(num, den):
        lr = np.log(num[:, 10:] / den[:, 10:]).mean(axis=1)  # per prompt, mean over steps 10-49
        m, lo, hi = boot(lr, stat=np.mean)
        return {"mean_log_ratio": m, "ci95": [lo, hi], "ratio": float(np.exp(m)),
                "equivalent_within_10pct": bool(-np.log(1.1) < lo and hi < np.log(1.1)),
                "per_prompt": dict(zip(prompts, lr.tolist()))}
    out["equivalence"] = {"x0_s4_vs_x0_s1": equivalence(ratio[4], ratio[1]),
                          "x0_s4_vs_velocity_s1 (seed pair 1001-1002 both)": equivalence(ratio_4_1pair, ratio_v)}
    out["commitment_alg"] = {str(s): {str(t): {p: commitment(D["alg"][p][s], t) for p in prompts} for t in TAUS}
                             for s in SCALES}
    out["commitment_ratio"] = {str(s): {str(t): {p: commitment(ratio[s][j].tolist(), t) for j, p in enumerate(prompts)}
                                        for t in TAUS} for s in SCALES}
    out["convergence"] = {str(s): {str(t): {r: convergence(c[s], t) for r, c in conv.items()} for t in TAUS}
                          for s in SCALES}
    out["distances"] = {k: {p: {str(s): v for s, v in ps.items()} for p, ps in kv.items()} for k, kv in D.items()}
    out["velocity_distances"] = Dv
    out["size_flag_r4_step49_gt_0.5"] = out["ratio_median_ci"]["4"][-1][0] > 0.5
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))

    for s in SCALES:
        m = out["ratio_median_ci"][str(s)]
        ks = list(out["commitment_alg"][str(s)]["0.1"].values())
        print(f"s={s}: r(0)={m[0][0]:.3g} r(10)={m[10][0]:.3g} r(25)={m[25][0]:.3g} r(40)={m[40][0]:.3g} "
              f"r(49)={m[49][0]:.3g} [{m[49][1]:.3g}, {m[49][2]:.3g}]  k_alg(10%) median={np.median(ks)} {ks}")
    mv = out["ratio_velocity_s1_median_ci"]
    print(f"velocity s=1: r(0)={mv[0][0]:.3g} r(10)={mv[10][0]:.3g} r(25)={mv[25][0]:.3g} r(49)={mv[49][0]:.3g}")
    for k, e in out["equivalence"].items():
        print(k, f"ratio {e['ratio']:.3f} CI [{np.exp(e['ci95'][0]):.3f}, {np.exp(e['ci95'][1]):.3f}]",
              "equivalent" if e["equivalent_within_10pct"] else "not equivalent")
    print("size flag:", out["size_flag_r4_step49_gt_0.5"])


if __name__ == "__main__":
    main()
