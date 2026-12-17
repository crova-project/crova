"""E19 paired comparison: GRPO sign flips v2 (reference) vs v1 under the BF16 scorer (E04) and the FP32 scorer (E19),
video by video. Host, stdlib only.

  python3 experiments/video_fp32/e19_paired.py --out X.json

Per video (48 prompts x 4 seeds): flip_bf16, flip_fp32 = sign of (score - prompt mean) differs between v2 and v1, with
selection.py's sign convention (exact zero = neutral, counted as a flip only between +/-). Reports both rates, the
discordant counts (BF16 only / FP32 only), an exact two-sided McNemar p-value, and the FP32 - BF16 rate difference with
a bootstrap CI over prompts (2000 resamples, seed 0, the same resamples for both). Joins files by video_sha256.
"""
import argparse
import json
import math
import random
from pathlib import Path

E04 = Path("runs/e04-selection")
E19 = Path("runs/e19-fp32-selection")


def scores(f: Path):
    return [(r["video_sha256"], r["normalized"]["Overall"]) for r in json.loads(f.read_text())["results"]]


def sgn(x):
    return (x > 0) - (x < 0)


def flips(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return [sgn(x - ma) * sgn(y - mb) == -1 for x, y in zip(a, b)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for i in range(48):
        p = f"p{i:03d}"
        b1, b2 = scores(E04 / "wan5b-bridge-v1/diffusers-bf16" / f"{p}.json"), scores(E04 / "wan5b-bridge-v2/diffusers-bf16" / f"{p}.json")
        f1, f2 = scores(E19 / "v1" / f"{p}.json"), scores(E19 / "v2" / f"{p}.json")
        if [h for h, _ in b1] != [h for h, _ in f1] or [h for h, _ in b2] != [h for h, _ in f2]:
            raise RuntimeError(f"{p}: E19 files differ from E04's or are in another order")
        fb = flips([s for _, s in b2], [s for _, s in b1])
        ff = flips([s for _, s in f2], [s for _, s in f1])
        rows.append({"prompt": p, "flip_bf16": fb, "flip_fp32": ff})
    n = 4 * len(rows)
    def rate(rs, k):
        return sum(sum(r[k]) for r in rs) / (4 * len(rs))
    only_b = sum(a and not b for r in rows for a, b in zip(r["flip_bf16"], r["flip_fp32"]))
    only_f = sum(b and not a for r in rows for a, b in zip(r["flip_bf16"], r["flip_fp32"]))
    m = only_b + only_f
    p_mc = min(1.0, 2 * sum(math.comb(m, k) for k in range(min(only_b, only_f) + 1)) / 2 ** m) if m else 1.0
    rng = random.Random(0)
    diffs = sorted(rate(s, "flip_fp32") - rate(s, "flip_bf16") for s in ([rng.choice(rows) for _ in rows] for _ in range(2000)))
    res = {"videos": n, "flip_rate_bf16": rate(rows, "flip_bf16"), "flip_rate_fp32": rate(rows, "flip_fp32"),
           "both": sum(a and b for r in rows for a, b in zip(r["flip_bf16"], r["flip_fp32"])),
           "bf16_only": only_b, "fp32_only": only_f, "mcnemar_exact_p": p_mc,
           "diff_fp32_minus_bf16": rate(rows, "flip_fp32") - rate(rows, "flip_bf16"),
           "diff_ci95": [diffs[int(0.025 * 2000)], diffs[int(0.975 * 2000) - 1]]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": res, "prompts": rows}, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
