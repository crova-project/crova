"""E23: one-step velocity error and Flow-GRPO importance ratios under the algorithm-selection pair.

Flow-GRPO's SDE step as in verl's port (examples/flowgrpo_trainer/scheduler/scheduling_flow_match_sde_discrete.py,
sde_type "sde"): std = noise_level * sqrt(sigma / (1 - sigma')), sigma' = sigma_max (= sigma_1) when sigma is 1 (here
sigma > 1 - 1e-5, since Wan's UniPC grid starts at 0.99999899); dt = sigma_next - sigma;
mean = x (1 + std^2 dt / (2 sigma)) + v (1 + std^2 (1 - sigma) / (2 sigma)) dt; s = std sqrt(-dt);
log p(x') = mean over elements of the Gaussian log-density N(x'; mean, s^2). The rule arm is the rollout engine:
x' = mean_rule + s eps, eps saved CPU noise per step (noise/e23_sde_eps/, made here if missing). Delta = log p_timing(x')
- log p_rule(x'); rho = exp(Delta); Flow-GRPO clips |rho - 1| > 1e-4. Computed in float64 on the CPU. Primary: Wan's
50-step grid, by sigma band (early >= 0.8, middle 0.3-0.8, late < 0.3, step 49 included). Secondary: the same with
Flow-GRPO's 10-step spacing at each sigma (dt = -min(0.1, sigma)). Exploratory: verl's own numerics (bf16 noise, as
verl draws it in the model output's dtype). A prompt whose arms' prompt embeddings differ is excluded.

  python3 experiments/video_x0/e23_logprob.py --out runs/analysis/2026-10-20/e23_logprob.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

ROOT = Path("runs/e23-learning-signal")
V2 = Path("runs/wan5b-bridge-v2/diffusers-bf16")
EPS = Path("noise/e23_sde_eps")
PROMPTS = ["p000", "p006", "p014", "p019", "p025", "p030", "p036", "p042"]
NOISE_LEVEL = 0.7
CLIP = 1e-4
SHAPE = (1, 48, 31, 30, 52)


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def eps(step: int) -> torch.Tensor:
    """CPU noise for the SDE sample at a step: torch.randn with generator seed 23000 + step, float32, saved once."""
    EPS.mkdir(parents=True, exist_ok=True)
    f = EPS / f"step_{step:03d}.pt"
    if not f.exists():
        g = torch.Generator().manual_seed(23000 + step)
        torch.save(torch.randn(SHAPE, generator=g, dtype=torch.float32), f)
        (EPS / f"step_{step:03d}.sha256").write_text(sha(torch.load(f)) + "\n")
    t = torch.load(f)
    assert sha(t) == (EPS / f"step_{step:03d}.sha256").read_text().strip(), f"{f} changed"
    return t


BANDS = {"early (sigma >= 0.8)": (0.8, 2.0), "middle (0.3 <= sigma < 0.8)": (0.3, 0.8), "late (sigma < 0.3)": (0.0, 0.3)}


def band(sigma: float) -> str:
    return next(k for k, (lo, hi) in BANDS.items() if lo <= sigma < hi)


def boot(v: np.ndarray, n: int = 10000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    m = np.median(v[rng.integers(0, len(v), size=(n, len(v)))], axis=1)
    return [float(np.median(v)), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def sde(x, v, sigma, sigma_next, sigma_max):
    sig_d = sigma_max if sigma > 1 - 1e-5 else sigma
    std = NOISE_LEVEL * math.sqrt(sigma / (1 - sig_d))
    dt = sigma_next - sigma
    mean = x * (1 + std**2 / (2 * sigma) * dt) + v * (1 + std**2 * (1 - sigma) / (2 * sigma)) * dt
    return mean, std * math.sqrt(-dt)


def sde_verl(x, v, sigma, sigma_next, sigma_max):
    """verl's numerics: float32 sample, bf16 velocity times 0-dim float32 tensors (so that term stays bf16)."""
    sg, sn, sm = (torch.tensor(t, dtype=torch.float32) for t in (sigma, sigma_next, sigma_max))
    dt = sn - sg
    std = torch.sqrt(sg / (1 - torch.where(sg > 1 - 1e-5, sm, sg))) * NOISE_LEVEL
    mean = x * (1 + std**2 / (2 * sg) * dt) + v * (1 + std**2 * (1 - sg) / (2 * sg)) * dt
    return mean, std * torch.sqrt(-1 * dt)


def logp_verl(xp, mean, s):
    lp = (-((xp - mean) ** 2) / (2 * (s**2)) - torch.log(s) - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi))))
    return lp.mean().item()


def logp(xp, mean, s):
    return (-((xp - mean) ** 2) / (2 * s**2) - math.log(s) - 0.5 * math.log(2 * math.pi)).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows, excluded = [], {}
    steps = None
    for p in PROMPTS:
        d = {arm: ROOT / arm / f"{p}_s1001" for arm in ("rule", "timing")}
        if not all((d[a] / "run" / "manifest.json").exists() and (d[a] / "tf" / "teacher_force.json").exists()
                   for a in d):
            excluded[p] = "missing run"; continue
        man = json.loads((d["rule"] / "run" / "manifest.json").read_text())
        tf = {a: json.loads((d[a] / "tf" / "teacher_force.json").read_text()) for a in d}
        if any(tf["rule"][k] != tf["timing"][k] for k in ("prompt_embeds_sha256", "negative_prompt_embeds_sha256")):
            excluded[p] = "prompt embeddings differ between arms"; continue
        sig = man["pred_x0_sigmas"] + [0.0]
        steps = tf["rule"]["saved_steps"]
        noise = torch.load(json.loads((V2 / f"{p}_s1001" / "manifest.json").read_text())["noise_file"]).double()
        for i in steps:
            x = noise if i == 0 else torch.load(V2 / f"{p}_s1001" / "step_latents" / f"step_{i - 1:03d}.pt").double()
            v = {a: torch.load(d[a] / "tf" / f"v_step_{i:03d}.pt") for a in d}
            for a in d:
                assert sha(v[a]) == tf[a]["v_sha256"][i], f"{p} {a} step {i}: saved v does not match its hash"
            # exploratory: verl's own float32/bf16 numerics, same rollout sample construction
            xf = x.float()
            mv_r, sv = sde_verl(xf, v["rule"], sig[i], sig[i + 1], sig[1])
            mv_t, _ = sde_verl(xf, v["timing"], sig[i], sig[i + 1], sig[1])
            xpv = mv_r + sv * eps(i).bfloat16()
            delta_verl = logp_verl(xpv, mv_t, sv) - logp_verl(xpv, mv_r, sv)
            v = {a: t.double() for a, t in v.items()}
            e = ((v["timing"] - v["rule"]).pow(2).mean().sqrt() / v["rule"].pow(2).mean().sqrt()).item()
            m_r, s = sde(x, v["rule"], sig[i], sig[i + 1], sig[1])
            m_t, _ = sde(x, v["timing"], sig[i], sig[i + 1], sig[1])
            ep = eps(i).double()
            xp = m_r + s * ep
            delta = logp(xp, m_t, s) - logp(xp, m_r, s)
            dlt = m_t - m_r
            noise_part = ((ep * dlt).mean() / s).item()
            det_part = (-(dlt.pow(2).mean()) / (2 * s**2)).item()
            # secondary: Flow-GRPO's 10-step spacing at this sigma
            sn10 = max(sig[i] - 0.1, 0.0)
            m_r10, s10 = sde(x, v["rule"], sig[i], sn10, sig[1])
            m_t10, _ = sde(x, v["timing"], sig[i], sn10, sig[1])
            xp10 = m_r10 + s10 * ep
            delta10 = logp(xp10, m_t10, s10) - logp(xp10, m_r10, s10)
            # exploratory: timing as the rollout engine
            xp_t = m_t + s * ep
            delta_swap = logp(xp_t, m_r, s) - logp(xp_t, m_t, s)
            rows.append({"prompt": p, "step": i, "sigma": sig[i], "s": s, "v_rel_err": e, "delta": delta,
                         "rho_minus_1": math.expm1(delta), "noise_part": noise_part, "det_part": det_part,
                         "delta_swapped": delta_swap, "delta_verl_numerics": delta_verl,
                         "delta_10step_spacing": delta10, "band": band(sig[i])})
        print(f"{p} done", flush=True)

    if not rows:
        raise SystemExit(f"no prompt left: {excluded}")
    out = {"excluded": excluded, "clip": CLIP, "noise_level": NOISE_LEVEL, "saved_steps": steps, "rows": rows}
    counted = [r for r in rows if r["step"] >= 1]
    f = float(np.mean([abs(r["rho_minus_1"]) > CLIP for r in counted]))
    out["clip_fraction_steps_1_49"] = f
    out["median_abs_rho_minus_1_over_clip"] = float(np.median([abs(r["rho_minus_1"]) / CLIP for r in counted]))
    out["bands"] = {}
    for b in BANDS:
        rs = [r for r in counted if r["band"] == b]
        fb = float(np.mean([abs(r["rho_minus_1"]) > CLIP for r in rs]))
        f10 = float(np.mean([abs(math.expm1(r["delta_10step_spacing"])) > CLIP for r in rs]))
        out["bands"][b] = {"steps": sorted({r["step"] for r in rs}), "clip_fraction": fb,
                           "verdict": "inside clip" if fb <= 0.05 else "past clip" if fb >= 0.5 else "ambiguous",
                           "clip_fraction_10step_spacing": f10,
                           "per_prompt_clip_fraction": {p: float(np.mean([abs(r["rho_minus_1"]) > CLIP for r in rs
                                                                          if r["prompt"] == p]))
                                                        for p in sorted({r["prompt"] for r in rs})}}
    out["by_step"] = {}
    for i in steps:
        rs = [r for r in rows if r["step"] == i]
        out["by_step"][str(i)] = {
            "v_rel_err_median_ci": boot(np.array([r["v_rel_err"] for r in rs])),
            "abs_rho_minus_1_median_ci": boot(np.array([abs(r["rho_minus_1"]) for r in rs])),
            "clip_fraction": float(np.mean([abs(r["rho_minus_1"]) > CLIP for r in rs])),
            "noise_part_median_abs": float(np.median([abs(r["noise_part"]) for r in rs])),
            "det_part_median": float(np.median([r["det_part"] for r in rs])),
            "abs_rho_minus_1_verl_numerics_median": float(np.median([abs(math.expm1(r["delta_verl_numerics"]))
                                                                    for r in rs]))}
    out["verdict_by_band"] = {b: v["verdict"] for b, v in out["bands"].items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    for i in steps:
        b = out["by_step"][str(i)]
        print(f"step {i:2d}: v_err {b['v_rel_err_median_ci'][0]:.3g}  |rho-1| {b['abs_rho_minus_1_median_ci'][0]:.3g}  "
              f"clip {b['clip_fraction']:.2f}  noise {b['noise_part_median_abs']:.3g}  det {b['det_part_median']:.3g}")
    for b, v in out["bands"].items():
        print(f"{b}: clip fraction {v['clip_fraction']:.3f} ({v['verdict']}); 10-step spacing {v['clip_fraction_10step_spacing']:.3f}")
    print(f"all steps 1-49: clip fraction {f:.3f}; median |rho-1|/clip {out['median_abs_rho_minus_1_over_clip']:.3g}; "
          f"excluded {excluded or 'none'}")


if __name__ == "__main__":
    main()
