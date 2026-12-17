"""E25: preconditions, and GRPO sign flips v2 (reference) vs v1 under the full scoring protocol (E25) against E19.

Host, stdlib only. Preconditions from runs/e25-protocol-selection/decode/*.json: every v2lat decode's float-frame hash
equals that v2 run's in-pipeline frames_sha256 (wan5b-bridge-v2 manifest); every v1lat seed-1001 decode equals E02 C's
(runs/e02-decode-tool/wan5b-bridge-v1/diffusers-bf16/*/decode_manifest.json); every decoded latent's hash equals the run's
final_latent_sha256. Scores join E19 (FP32 scorer on the runs' own lossy video.mp4) by prompt and seed order. Flip
convention as selection.py / e19_paired.py (exact zero = neutral; a flip is + to - or - to +). Reports both rates, the
discordant counts, an exact two-sided McNemar p-value, and the E25 - E19 rate difference with a bootstrap CI over
prompts (2000 resamples, seed 0, quantile indices as e19_paired.py), and whether that CI lies inside +-0.03. Also:
each score's video_sha256 equals its decode's mp4_sha256; each decode ran on a clean tree under the rule (FAST); E19's
files are in seed order. --preconditions-only checks preconditions for --prompts only (E25's smoke gate).

  python3 experiments/video_scoring_protocol/e25_paired.py --out runs/analysis/2026-10-20/e25_paired.json
"""
import argparse
import json
import math
import random
from pathlib import Path

E25 = Path("runs/e25-protocol-selection")
E19 = Path("runs/e19-fp32-selection")
V = {"v1": Path("runs/wan5b-bridge-v1/diffusers-bf16"), "v2": Path("runs/wan5b-bridge-v2/diffusers-bf16")}
E02C = Path("runs/e02-decode-tool/wan5b-bridge-v1/diffusers-bf16")
PROMPTS = [f"p{i:03d}" for i in range(48)]
SEEDS = [1001, 1002, 1003, 1004]


def overall(f: Path) -> list[float]:
    return [r["normalized"]["Overall"] for r in json.loads(f.read_text())["results"]]


def sgn(x: float) -> int:
    return (x > 0) - (x < 0)


def flips(ref: list[float], oth: list[float]) -> list[int]:
    mr, mo = sum(ref) / len(ref), sum(oth) / len(oth)
    return [int(sgn(a - mr) * sgn(b - mo) < 0) for a, b in zip(ref, oth)]


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preconditions-only", action="store_true")
    ap.add_argument("--prompts", nargs="+", default=PROMPTS)
    args = ap.parse_args()

    problems, prompts = {}, []
    for p in args.prompts:
        bad = []
        for arm in ("v1", "v2"):
            f = E25 / "decode" / f"{arm}lat_{p}.json"
            if not f.exists() or not (E25 / f"{arm}lat" / f"{p}.json").exists():
                bad.append(f"{arm}: missing"); continue
            dec = json.loads(f.read_text())
            res = dec["results"]
            if dec["git_dirty"] or dec["miopen_find_mode"] != "FAST":
                bad.append(f"{arm}: decode not clean or not under the rule")
            sc = json.loads((E25 / f"{arm}lat" / f"{p}.json").read_text())["results"]
            if len(res) != 4 or len(sc) != 4:
                bad.append(f"{arm}: {len(res)} decodes, {len(sc)} scores"); continue
            for r, q in zip(res, sc):
                if q["video_sha256"] != r["mp4_sha256"]:
                    bad.append(f"{arm} {r['name']}: scored video is not the decoded one")
            for s, r in zip(SEEDS, res):
                man = json.loads((V[arm] / f"{p}_s{s}" / "manifest.json").read_text())
                if r["name"] != f"{p}_s{s}" or r["latent_sha256"] != man["final_latent_sha256"]:
                    bad.append(f"{arm} s{s}: latent mismatch")
                if arm == "v2" and r["frames_sha256"] != man["frames_sha256"]:
                    bad.append(f"v2 s{s}: frames differ from in-pipeline")
                if arm == "v1" and s == 1001:
                    c = json.loads((E02C / f"{p}_s1001" / "decode_manifest.json").read_text())["frames_sha256"]
                    if r["frames_sha256"] != c:
                        bad.append("v1 s1001: frames differ from E02 C")
        if bad:
            problems[p] = bad
        else:
            prompts.append(p)
    if args.preconditions_only:
        out = {"prompts_checked": args.prompts, "passed": prompts, "problems": problems}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        raise SystemExit(1 if problems else 0)

    for p in prompts:
        for arm in ("v1", "v2"):
            vids = [r["video"] for r in json.loads((E19 / arm / f"{p}.json").read_text())["results"]]
            assert [Path(v).parent.name for v in vids] == [f"{p}_s{s}" for s in SEEDS], f"E19 {arm} {p} not in seed order"
    per = {}
    for p in prompts:
        f25 = flips(overall(E25 / "v2lat" / f"{p}.json"), overall(E25 / "v1lat" / f"{p}.json"))
        f19 = flips(overall(E19 / "v2" / f"{p}.json"), overall(E19 / "v1" / f"{p}.json"))
        per[p] = (f25, f19)
    n = 4 * len(per)
    r25 = sum(sum(a) for a, _ in per.values()) / n
    r19 = sum(sum(b) for _, b in per.values()) / n
    both = sum(x & y for a, b in per.values() for x, y in zip(a, b))
    only25 = sum(x & (1 - y) for a, b in per.values() for x, y in zip(a, b))
    only19 = sum((1 - x) & y for a, b in per.values() for x, y in zip(a, b))
    rng = random.Random(0)
    keys = list(per)
    diffs, b25 = [], []
    for _ in range(2000):
        smp = [rng.choice(keys) for _ in keys]
        d25 = sum(sum(per[k][0]) for k in smp) / (4 * len(smp))
        d19 = sum(sum(per[k][1]) for k in smp) / (4 * len(smp))
        diffs.append(d25 - d19); b25.append(d25)
    diffs.sort(); b25.sort()
    ci = [diffs[int(0.025 * 2000)], diffs[int(0.975 * 2000) - 1]]
    out = {"prompts": len(prompts), "excluded": problems, "flip_rate_e25": r25,
           "flip_rate_e25_ci": [b25[int(0.025 * 2000)], b25[int(0.975 * 2000) - 1]],
           "flip_rate_e19": r19, "flipped_both": both, "e25_only": only25, "e19_only": only19,
           "mcnemar_p": mcnemar(only25, only19), "diff_e25_minus_e19": r25 - r19, "diff_ci95": ci,
           "diff_within_0.03": -0.03 < ci[0] and ci[1] < 0.03}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
