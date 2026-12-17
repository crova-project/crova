"""E26: VBench quality dimensions, v1 (timing-based algorithm choice) vs v2 (rule), 48 prompts x 4 seeds.

Host, stdlib only. Inputs: runs/e26-vbench/pXXX.json (crova.video.score.vbench_quality) on the rule re-decodes of v1's
and v2's final latents (lossless; runs/e26-vbench/decode/{v1,v2}_pXXX.json from decode_lossless.py). Checks: each scored
video's SHA-256 equals its decode's mp4_sha256; each decoded latent equals the run's final latent; v2 decodes equal v2's
in-pipeline frames; clean trees; the repeat of p000 (same files, second process) gives identical scores. Imaging quality
is divided by 100 (VBench's reported scale). Per dimension: the benchmark number (mean over the 192 videos) for each arm; v1 - v2 with
a bootstrap 95% CI over prompts (2000 resamples, seed 0); per video |v1 - v2| / that prompt's v2 seed SD (median, CI);
the v2 seed SD itself (median). Registered in experiments/E26_vbench-algorithm-choice.md.

  python3 experiments/video_algorithm_choice/e26_vbench.py --out runs/analysis/2026-10-21/e26_vbench.json
"""
import argparse
import json
import random
import statistics as st
from pathlib import Path

V = {"v1": Path("runs/wan5b-bridge-v1/diffusers-bf16"), "v2": Path("runs/wan5b-bridge-v2/diffusers-bf16")}
THRESHOLD = 0.002  # practical size: 0.2% of the benchmark number (registered)
ROOT = Path("runs/e26-vbench")
PROMPTS = [f"p{i:03d}" for i in range(48)]
SEEDS = [1001, 1002, 1003, 1004]


def q(v: list[float]) -> list[float]:
    v = sorted(v)
    return [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data, problems, commits, dims = {}, {}, set(), None
    for p in PROMPTS:
        f = ROOT / f"{p}.json"
        if not f.exists():
            problems[p] = "missing"; continue
        m = json.loads(f.read_text())
        bad = []
        dec = {}
        for v in ("v1", "v2"):
            df = ROOT / "decode" / f"{v}_{p}.json"
            if not df.exists():
                bad.append(f"{v} decode missing"); continue
            dj = json.loads(df.read_text())
            commits.add(dj["git_commit"])
            if dj["git_dirty"] or dj["miopen_find_mode"] != "FAST":
                bad.append(f"{v} decode not clean or not under the rule")
            for r in dj["results"]:
                dec[r["name"]] = r
                man = json.loads((V[v] / r["name"].split("_", 1)[1] / "manifest.json").read_text())
                if r["latent_sha256"] != man["final_latent_sha256"]:
                    bad.append(f"{r['name']}: latent mismatch")
                if v == "v2" and r["frames_sha256"] != man["frames_sha256"]:
                    bad.append(f"{r['name']}: frames differ from in-pipeline")
        for r in m["results"]:
            if r["name"] not in dec or r["video_sha256"] != dec[r["name"]]["mp4_sha256"]:
                bad.append(f"{r['name']}: scored video is not the decoded one")
        if m["git_dirty"]:
            bad.append("score: dirty tree")
        commits.add(m["git_commit"])
        if bad:
            problems[p] = bad; continue
        data[p] = {r["name"]: dict(r["scores"]) for r in m["results"]}
        for sc in data[p].values():
            if "imaging_quality" in sc:
                sc["imaging_quality"] /= 100.0
        dims = m["dims"]
    if dims is None:
        raise SystemExit(f"no prompt loaded: {problems}")
    rf = ROOT / "p000_repeat.json"
    if "p000" in data and rf.exists():
        rep = json.loads(rf.read_text())
        rs = {r["name"]: dict(r["scores"]) for r in rep["results"]}
        for sc in rs.values():
            if "imaging_quality" in sc:
                sc["imaging_quality"] /= 100.0
        repeat_identical = (rs == data["p000"] and not rep["git_dirty"]
                            and [r["video_sha256"] for r in rep["results"]] == [r["video_sha256"] for r in json.loads((ROOT / "p000.json").read_text())["results"]])
    else:
        repeat_identical = None  # repeat not available: not tested
    out = {"prompts": len(data), "excluded": problems, "repeat_identical_p000": repeat_identical,
           "commits": sorted(commits), "threshold_fraction": THRESHOLD, "dims": {}}
    rng = random.Random(0)
    keys = list(data)
    boots = [[rng.choice(keys) for _ in keys] for _ in range(2000)]
    for d in dims:
        v1 = {p: [data[p][f"v1_{p}_s{s}"][d] for s in SEEDS] for p in keys}
        v2 = {p: [data[p][f"v2_{p}_s{s}"][d] for s in SEEDS] for p in keys}
        diff = {p: st.mean(v1[p]) - st.mean(v2[p]) for p in keys}
        sd = {p: st.stdev(v2[p]) for p in keys}
        ratio = [abs(a - b) / sd[p] for p in keys for a, b in zip(v1[p], v2[p]) if sd[p] > 0]
        zero_sd = [p for p in keys if sd[p] == 0]
        boot_diff = [st.mean(diff[k] for k in b) for b in boots]
        boot_ratio = [st.median([abs(x - y) / sd[k] for k in bs for x, y in zip(v1[k], v2[k]) if sd[k] > 0])
                      for bs in boots[:500]]
        m1 = st.mean(x for p in keys for x in v1[p])
        m2 = st.mean(x for p in keys for x in v2[p])
        ci = q(boot_diff)
        excl = not (ci[0] <= 0 <= ci[1])
        big = abs(m1 - m2) > THRESHOLD * abs(m2)
        verdict = ("shifted (CI excludes 0 and |diff| > 0.2%)" if excl and big else
                   "equivalent within 0.2%" if max(abs(ci[0]), abs(ci[1])) <= THRESHOLD * abs(m2) else
                   "no difference detected, equivalence not shown" if not excl else "detectable but below 0.2%")
        out["dims"][d] = {"benchmark_v1": m1, "benchmark_v2": m2, "diff_v1_minus_v2": m1 - m2,
                          "diff_relative": (m1 - m2) / m2, "verdict": verdict, "zero_seed_sd_prompts": zero_sd,
                          "diff_ci95": ci, "diff_ci_excludes_0": excl,
                          "abs_diff_over_seed_sd_median": st.median(ratio), "abs_diff_over_seed_sd_ci95": q(boot_ratio),
                          "seed_sd_median": st.median(sd.values()),
                          "exact_equal_frac": st.mean(float(a == b) for p in keys for a, b in zip(v1[p], v2[p]))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
