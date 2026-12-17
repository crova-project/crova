"""FP32 scorer vs BF16 scorer on the same videos (experiments/E17). Host, stdlib only.

  python3 experiments/video_fp32/e17_scores.py --out X.json

Per prompt (48, seed 1001 unless noted): FP32 scores of v1 s1001-s1004 (lossy), E12 tool (lossy), E15 ll-reenc and
ll-tool (lossless); BF16 scores of the same files from E04 (v1), E12 (tool) and E15 (lossless). Seed SD = sample SD over
the 4 v1 seeds, in each scorer's own scores. Primary: median |s_ll-tool - s_ll-reenc| / seed SD under FP32, bootstrap CI.
Also the primary with the FP32 raw outputs rounded to BF16 afterwards (output rounding alone). Every file is joined to
its BF16 score by video_sha256. Secondary: the same for the lossy pair (tool vs v1 s1001); BF16 values recomputed here for side-by-side; FP32 vs BF16
agreement (median |FP32 - BF16| on the same video, in BF16 seed SD; signed mean offset; top-1 of 4 seeds agreement;
GRPO sign agreement; prompts with exact ties among the 4 BF16 seed scores). Paired BF16 - FP32 primary in BF16 seed SD.
Fails on any missing prompt or video order mismatch.
"""
import argparse
import json
import statistics
import struct
from pathlib import Path

from e12_scores import E04, boot_median, overall, signs, videos

E12 = Path("runs/e12-scorer-sensitivity")
E15 = Path("runs/e15-lossless")
E17 = Path("runs/e17-fp32-scorer/scores")
ORDER = ["s1001", "s1002", "s1003", "s1004", "tool", "ll-reenc", "ll-tool"]
NORM = {"VQ": (3.6757, 2.2476), "MQ": (1.1646, 1.3811), "TA": (2.8105, 2.5121)}  # VideoReward inference_config


def bf16(x: float) -> float:
    """Round an FP32 value to BF16 (round to nearest even), as the BF16 reward head's output is."""
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", b))[0]


def overall_rounded(f: Path) -> list:
    """Overall from the raw FP32 outputs rounded to BF16 (separates output rounding from in-model rounding)."""
    return [sum((bf16(r["raw"][0][k]) - m) / sd for k, (m, sd) in NORM.items()) for r in json.loads(f.read_text())["results"]]


def shas(f: Path) -> list:
    return [r["video_sha256"] for r in json.loads(f.read_text())["results"]]


def summary(xs):
    return {"median": statistics.median(xs), "ci95": boot_median(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for i in range(48):
        p = f"p{i:03d}"
        f32f = E17 / f"{p}.json"
        vs = videos(f32f)
        tags = [v.split("/")[-2].split("_")[-1] for v in vs[:4]] + [v.split("/")[-3] for v in vs[4:]]
        if tags != ORDER or not all(f"/{p}_s" in v for v in vs):
            raise RuntimeError(f"{p}: E17 video order {vs}")
        f, fr = overall(f32f), overall_rounded(f32f)
        e04f, e12f, e15f = E04 / "wan5b-bridge-v1/diffusers-bf16" / f"{p}.json", E12 / "scores" / f"{p}.json", E15 / "scores" / f"{p}.json"
        if shas(f32f) != shas(e04f) + [shas(e12f)[1]] + shas(e15f)[:2]:
            raise RuntimeError(f"{p}: E17 files are not the files the BF16 scores were computed on")
        v1 = overall(e04f)
        if [v.split("/")[-2] for v in videos(E04 / "wan5b-bridge-v1/diffusers-bf16" / f"{p}.json")] != [f"{p}_s100{k}" for k in range(1, 5)]:
            raise RuntimeError(f"{p}: E04 order")
        b_tool = overall(E12 / "scores" / f"{p}.json")[1]
        b_llr, b_llt, _ = overall(E15 / "scores" / f"{p}.json")
        sd32, sd16 = statistics.stdev(f[:4]), statistics.stdev(v1)
        bf = v1 + [b_tool, b_llr, b_llt]
        rows.append({"prompt": p, "fp32": f, "fp32_out_bf16": fr, "bf16": bf, "seed_sd_fp32": sd32, "seed_sd_bf16": sd16,
                     "ll_fp32": abs(f[6] - f[5]) / sd32, "ll_bf16": abs(b_llt - b_llr) / sd16,
                     "ll_fp32_out_bf16": abs(fr[6] - fr[5]) / statistics.stdev(fr[:4]),
                     "paired_ll_bf16_minus_fp32_over_sd16": (abs(b_llt - b_llr) - abs(f[6] - f[5])) / sd16,
                     "signed_fp32_minus_bf16_mean": statistics.mean(a - b for a, b in zip(f, bf)),
                     "bf16_seed_ties": len(v1) - len(set(v1)),
                     "lossy_fp32": abs(f[4] - f[0]) / sd32, "lossy_bf16": abs(b_tool - v1[0]) / sd16,
                     "fp32_vs_bf16_same_video": statistics.median(abs(a - b) for a, b in zip(f, bf)) / sd16,
                     "top1_same": max(range(4), key=lambda k: f[k]) == max(range(4), key=lambda k: v1[k]),
                     "sign_agree": sum(a == b for a, b in zip(signs(f[:4]), signs(v1)))})
    res = {"prompts": len(rows), "ll_fp32_exactly_equal": sum(r["fp32"][6] == r["fp32"][5] for r in rows)}
    res["ll_fp32_out_bf16_exactly_equal"] = sum(r["fp32_out_bf16"][6] == r["fp32_out_bf16"][5] for r in rows)
    for k in ("ll_fp32", "ll_fp32_out_bf16", "ll_bf16", "lossy_fp32", "lossy_bf16", "fp32_vs_bf16_same_video",
              "seed_sd_fp32", "seed_sd_bf16", "paired_ll_bf16_minus_fp32_over_sd16", "signed_fp32_minus_bf16_mean"):
        res[k] = summary([r[k] for r in rows])
    res["prompts_with_bf16_seed_ties"] = sum(r["bf16_seed_ties"] > 0 for r in rows)
    res["top1_agreement"] = sum(r["top1_same"] for r in rows) / len(rows)
    res["sign_agreement"] = sum(r["sign_agree"] for r in rows) / (4 * len(rows))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": res, "prompts": rows}, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
