"""E30: families 4 and 5 across vendors (NVIDIA reference vs AMD v2), with E25/E26's v1 - v2 as the same-vendor scale.

Host, stdlib only. Registered in experiments/E30_crossvendor-outcome.md. Inputs: runs/e30-outcome/{decode,nvlat,vbench,
smoke}/ (experiments/jobs/e30.sh); E25's VideoReward scores (runs/e25-protocol-selection/{v1lat,v2lat,decode}); E26's
VBench scores (runs/e26-vbench).

  python3 experiments/video_crossvendor/e30_outcome.py --gate p000 --out runs/analysis/2026-11-25/e30_smoke_gate.json
  python3 experiments/video_crossvendor/e30_outcome.py --out runs/analysis/DATE/e30_outcome.json

--gate: the smoke gate (exit 1 unless all hold): 1. decoded latents equal each run's final latent; v2 decodes equal v2's
in-pipeline frames; v2's lossless mp4s equal E25's; every scored video (also in the repeat) is the decoded one; clean
tree, rule selection. 2. VBench repeat within TOL on every dimension. 3. v2's scores on E26's four dimensions within TOL
of E26's. 4. VideoReward on v2's videos equal to E25's scores exactly.
Part A (nv, v2); v1's VBench arm is part B (after v1's latents are restored), so the VBench v1 - v2 scale comes
from E26 (four dimensions). Gate 3 uses v2 only.
Full analysis: check 1 per prompt (a failing prompt is excluded and listed); VideoReward with selection.py's metrics,
nv as reference and v2 as other, and E25's v2 (reference) vs v1, paired by prompt and seed; VBench per dimension, nv - v2
(the verdict uses the relative point estimate and the CI, as registered), benchmark numbers, bootstrap CI over prompts (2000 resamples, seed 0), per-video |diff| / v2 seed SD; and
E26's own files analysed again under the repeat tolerance. Imaging quality is divided by 100 (VBench's scale).
"""
import argparse
import json
import random
import statistics as st
import subprocess
import sys
from pathlib import Path

from crova.video.analyze import selection  # noqa: E402

ROOT = Path("runs/e30-outcome")
E25, E26 = Path("runs/e25-protocol-selection"), Path("runs/e26-vbench")
SRC = {"nv": Path("runs/nvidia-wan5b-ref/diffusers-bf16"), "v2": Path("runs/wan5b-bridge-v2/diffusers-bf16"),
       "v1": Path("runs/wan5b-bridge-v1/diffusers-bf16")}
PROMPTS = [f"p{i:03d}" for i in range(48)]
SEEDS = [1001, 1002, 1003, 1004]
E26_DIMS = ["subject_consistency", "imaging_quality", "motion_smoothness", "temporal_flickering"]
DIMS = E26_DIMS + ["background_consistency", "aesthetic_quality"]
TOL = 1e-6        # repeat and weight-check tolerance on the 0-1 scale (registered, post hoc after E26's 2.1e-8)
THRESHOLD = 0.002  # practical size: 0.2% of the benchmark number (E26's revised rule)
N_BOOT = 2000


def load(p: Path):
    return json.loads(p.read_text())


def scale(dim, v):
    return v / 100 if dim == "imaging_quality" else v


def q(v):
    v = sorted(v)
    return [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]


def decode_checks(p: str) -> tuple[list[str], dict]:
    """Check 1 for one prompt: returns (problems, {video name: mp4 sha256})."""
    bad, mp4 = [], {}
    for arm in ("nv", "v2"):
        f = ROOT / "decode" / f"{arm}_{p}.json"
        if not f.exists():
            return [f"{arm} decode missing"], mp4
        d = load(f)
        if d["git_dirty"] or d["miopen_find_mode"] != "FAST":
            bad.append(f"{arm} decode not clean or not under the rule")
        names = [r["name"] for r in d["results"]]
        if names != [f"{arm}_{p}_s{s}" for s in SEEDS]:
            bad.append(f"{arm} decode names or order {names}")
        e25 = None
        if arm == "v2":
            e25 = {r["name"]: r for r in load(E25 / "decode" / f"{arm}lat_{p}.json")["results"]}
        for r in d["results"]:
            run = r["name"].split("_", 1)[1]
            man = load(SRC[arm] / run / "manifest.json")
            mp4[r["name"]] = r["mp4_sha256"]
            if r["latent_sha256"] != man["final_latent_sha256"]:
                bad.append(f"{r['name']}: latent differs from the run's final latent")
            if arm == "v2" and r["frames_sha256"] != man["frames_sha256"]:
                bad.append(f"{r['name']}: frames differ from v2's in-pipeline frames")
            if e25 is not None and r["mp4_sha256"] != e25[run]["mp4_sha256"]:
                bad.append(f"{r['name']}: lossless mp4 differs from E25's")
    return bad, mp4


def scored_checks(p: str, mp4: dict, vb_file: Path | None = None) -> list[str]:
    bad = []
    vb = load(vb_file or ROOT / "vbench" / f"{p}.json")
    if vb["git_dirty"] or vb["miopen_enabled"] or vb["dims"] != DIMS:
        bad.append("VBench call not clean, MIOpen on, or other dimensions")
    for r in vb["results"]:
        if mp4.get(r["name"]) != r["video_sha256"]:
            bad.append(f"VBench {r['name']}: not the decoded video")
    vr = load(ROOT / "nvlat" / f"{p}.json")
    if vr["git_dirty"] or vr["dtype"] != "float32":
        bad.append("VideoReward call not clean or not FP32")
    for r, s in zip(vr["results"], SEEDS):
        if mp4.get(f"nv_{p}_s{s}") != r["video_sha256"]:
            bad.append(f"VideoReward nv_{p}_s{s}: not the decoded video")
    return bad


def vb_scores(f: Path) -> dict:
    return {r["name"]: {d: scale(d, v) for d, v in r["scores"].items()} for r in load(f)["results"]}


def gate(p: str) -> dict:
    out = {}
    bad, mp4 = decode_checks(p)
    bad += scored_checks(p, mp4)
    bad += [f"repeat: {b}" for b in scored_checks(p, mp4, ROOT / "smoke" / f"vbench_repeat_{p}.json")]
    out["1_decode_and_files"] = {"ok": not bad, "problems": bad}
    a, b = vb_scores(ROOT / "vbench" / f"{p}.json"), vb_scores(ROOT / "smoke" / f"vbench_repeat_{p}.json")
    rep = {d: max(abs(a[n][d] - b[n][d]) for n in a) for d in DIMS}
    out["2_vbench_repeat"] = {"ok": all(v <= TOL for v in rep.values()), "max_abs_diff": rep, "tol": TOL}
    e26 = load(E26 / f"{p}.json")
    e26s = {r["name"]: {d: scale(d, v) for d, v in r["scores"].items()} for r in e26["results"]}
    e26h = {r["name"]: r["video_sha256"] for r in e26["results"]}
    v2n = [n for n in e26h if n.startswith("v2_")]
    same_files = all(mp4[n] == e26h[n] for n in v2n)
    w = {d: max(abs(a[n][d] - e26s[n][d]) for n in v2n) for d in E26_DIMS}
    out["3_weights_vs_e26"] = {"ok": same_files and all(v <= TOL for v in w.values()), "same_video_files": same_files,
                               "max_abs_diff": w, "tol": TOL}
    new = load(ROOT / "smoke" / f"vr_v2_{p}.json")["results"]
    old = load(E25 / "v2lat" / f"{p}.json")["results"]
    eq = [x["raw"][0] == y["raw"][0] and x["normalized"] == y["normalized"] and x["video_sha256"] == y["video_sha256"]
          for x, y in zip(new, old)]
    out["4_videoreward_v2_vs_e25"] = {"ok": len(eq) == 4 and all(eq), "equal": eq}
    out["ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    return out


def verdict(rel, ci_rel):
    """E26's revised rule, registered order: shift needs the CI to exclude 0 and |relative diff| > 0.2%."""
    lo, hi = ci_rel
    excludes0 = lo > 0 or hi < 0
    inside = -THRESHOLD < lo and hi < THRESHOLD
    if excludes0 and abs(rel) > THRESHOLD:
        return "shifts a VBench benchmark number"
    if excludes0:
        return "detectable but below 0.2%"
    if inside:
        return "equivalent within 0.2%"
    return "no difference detected, equivalence not shown"


def vbench_pair(S: dict, prompts: list[str], a: str, ref: str, dims: list[str]) -> dict:
    """S[prompt][arm][seed][dim]; a - ref per dimension."""
    res = {}
    rng = random.Random(0)
    boot_idx = [[rng.randrange(len(prompts)) for _ in prompts] for _ in range(N_BOOT)]
    for d in dims:
        per_p = [st.mean(S[p][a][s][d] - S[p][ref][s][d] for s in SEEDS) for p in prompts]
        bench_a = st.mean(S[p][a][s][d] for p in prompts for s in SEEDS)
        bench_r = st.mean(S[p][ref][s][d] for p in prompts for s in SEEDS)
        diff = st.mean(per_p)
        ci = q([st.mean(per_p[i] for i in idx) for idx in boot_idx])
        ratios, sd0 = [], 0
        for p in prompts:
            sd = st.stdev([S[p][ref][s][d] for s in SEEDS])
            if sd == 0:
                sd0 += 1; continue
            ratios += [abs(S[p][a][s][d] - S[p][ref][s][d]) / sd for s in SEEDS]
        rr = random.Random(0)
        ratio_ci = q([st.median(rr.choice(ratios) for _ in ratios) for _ in range(N_BOOT)])
        ci_rel = [c / bench_r for c in ci]
        res[d] = {"benchmark": {a: bench_a, ref: bench_r}, "diff": diff, "ci95": ci, "relative": diff / bench_r,
                  "relative_ci95": ci_rel, "verdict": verdict(diff / bench_r, ci_rel),
                  "abs_diff_over_seed_sd_median": st.median(ratios), "abs_diff_over_seed_sd_ci95": ratio_ci,
                  "seed_sd_median": st.median(st.stdev([S[p][ref][s][d] for s in SEEDS]) for p in prompts),
                  "seed_sd_zero_prompts": sd0,
                  "exact_equal_frac": sum(S[p][a][s][d] == S[p][ref][s][d] for p in prompts for s in SEEDS)
                  / (4 * len(prompts))}
    return res


def flips(a, b):
    return selection.per_prompt(a, b)["sign_flips"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", metavar="PROMPT")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if args.gate:
        res = {"analysis_commit": commit, "prompt": args.gate, **gate(args.gate)}
        if args.out.exists():
            raise SystemExit(f"{args.out} exists; refusing to overwrite")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["ok"] else 1)

    excluded, S, VR = {}, {}, {}
    for p in PROMPTS:
        if not (ROOT / "vbench" / f"{p}.json").exists() or not (ROOT / "nvlat" / f"{p}.json").exists():
            excluded[p] = ["missing"]; continue
        bad, mp4 = decode_checks(p)
        bad += scored_checks(p, mp4)
        if bad:
            excluded[p] = bad; continue
        sc = vb_scores(ROOT / "vbench" / f"{p}.json")
        S[p] = {arm: {s: sc[f"{arm}_{p}_s{s}"] for s in SEEDS} for arm in ("nv", "v2")}
        VR[p] = {arm: [r["normalized"]["Overall"] for r in load(f)["results"]]
                 for arm, f in (("nv", ROOT / "nvlat" / f"{p}.json"), ("v2", E25 / "v2lat" / f"{p}.json"),
                                ("v1", E25 / "v1lat" / f"{p}.json"))}
    prompts = sorted(S)
    out = {"analysis_commit": commit, "prompts": len(prompts), "excluded": excluded, "tol": TOL}

    # VideoReward: cross-vendor (nv reference, v2 other) and same-vendor (v2 reference, v1 other, as E25)
    for name, ref, oth in (("crossvendor_nv_vs_v2", "nv", "v2"), ("samevendor_v2_vs_v1", "v2", "v1")):
        rows = [{"prompt": p, **selection.per_prompt(VR[p][ref], VR[p][oth])} for p in prompts]
        point = selection.summarize(rows)
        rng = random.Random(0)
        boots = [selection.summarize([rng.choice(rows) for _ in rows]) for _ in range(N_BOOT)]
        ci = {k: q([b[k] for b in boots if b[k] is not None]) for k, v in point.items() if isinstance(v, float)}
        out[f"videoreward_{name}"] = {"summary": point, "ci95": ci}
    fc = [flips(VR[p]["nv"], VR[p]["v2"]) for p in prompts]
    fs = [flips(VR[p]["v2"], VR[p]["v1"]) for p in prompts]
    n = 4 * len(prompts)
    rng = random.Random(0)
    bd = []
    for _ in range(N_BOOT):
        idx = [rng.randrange(len(prompts)) for _ in prompts]
        bd.append((sum(fc[i] for i in idx) - sum(fs[i] for i in idx)) / n)
    out["videoreward_paired_flip_rate_cross_minus_same"] = {"diff": (sum(fc) - sum(fs)) / n, "ci95": q(bd),
                                                            "cross_flips": sum(fc), "same_flips": sum(fs), "videos": n}

    out["vbench_nv_minus_v2"] = vbench_pair(S, prompts, "nv", "v2", DIMS)

    # E26 analysed again under the repeat tolerance (its own files; no E30 data)
    rep_a, rep_b = vb_scores(E26 / "p000.json"), vb_scores(E26 / "p000_repeat.json")
    rep = {d: max(abs(rep_a[k][d] - rep_b[k][d]) for k in rep_a) for d in E26_DIMS}
    S26, mi = {}, set()
    for p in PROMPTS:
        m = load(E26 / f"{p}.json")
        mi.add(m["miopen_enabled"])
        sc = vb_scores(E26 / f"{p}.json")
        S26[p] = {arm: {s: sc[f"{arm}_{p}_s{s}"] for s in SEEDS} for arm in ("v1", "v2")}
    out["e26_reread"] = {"repeat_max_abs_diff": rep, "repeat_ok": all(v <= TOL for v in rep.values()),
                         "miopen_enabled_values": sorted(mi),
                         "v1_minus_v2": vbench_pair(S26, PROMPTS, "v1", "v2", E26_DIMS)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "excluded"}, indent=1)[:6000])


if __name__ == "__main__":
    main()
