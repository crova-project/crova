"""Compare VideoReward scores of the same videos under two scorer runs (experiments/E09).

  python3 experiments/video_algorithm_choice/scorer_mode.py REF_DIR OTHER_DIR [OTHER_DIR ...] --out X.json

Each DIR holds <prompt>.json from score_videos.py (one result per seed, seed order). For every OTHER_DIR against
REF_DIR, on the prompts both have: raw VQ/MQ/TA exact equality per video, normalized Overall |difference| (E04's
unit) and the same in BF16 ulps of the raw components, and whether each prompt's top-1 seed changes.
"""
import argparse
import json
import math
import statistics
from pathlib import Path


def load(d: Path) -> dict:
    out = {}
    for f in sorted(d.glob("p*.json")):
        m = json.loads(f.read_text())
        out[f.stem] = [{"video": r["video"], "raw": r["raw"][0], "overall": r["normalized"]["Overall"]} for r in m["results"]]
    return out


def bf16_ulp(x: float) -> float:
    return 2.0 ** (math.floor(math.log2(abs(x))) - 7) if x else 2.0 ** -133


def compare(ref: dict, oth: dict) -> dict:
    common = sorted(set(ref) & set(oth))
    if not common:
        raise SystemExit("no common prompts")
    vids, top1_changes = [], 0
    for p in common:
        a, b = ref[p], oth[p]
        if [x["video"] for x in a] != [x["video"] for x in b]:
            raise SystemExit(f"{p}: video lists differ")
        for x, y in zip(a, b):
            ulps = {k: abs(x["raw"][k] - y["raw"][k]) / bf16_ulp(x["raw"][k]) for k in ("VQ", "MQ", "TA")}
            vids.append({"prompt": p, "video": x["video"], "raw_equal": x["raw"] == y["raw"],
                         "overall_abs_diff": abs(x["overall"] - y["overall"]), "raw_diff_ulps": ulps})
        ia = max(range(len(a)), key=lambda i: a[i]["overall"])
        ib = max(range(len(b)), key=lambda i: b[i]["overall"])
        top1_changes += ia != ib
    d = [v["overall_abs_diff"] for v in vids]
    return {"prompts": common, "videos": len(vids), "raw_equal": sum(v["raw_equal"] for v in vids),
            "overall_abs_diff_median": statistics.median(d), "overall_abs_diff_max": max(d),
            "max_raw_diff_ulps": max(max(v["raw_diff_ulps"].values()) for v in vids),
            "top1_changes": top1_changes, "per_video": vids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", type=Path)
    ap.add_argument("others", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ref = load(args.ref)
    res = {"ref": str(args.ref), "comparisons": {str(o): compare(ref, load(o)) for o in args.others}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    for o, c in res["comparisons"].items():
        print(o, {k: v for k, v in c.items() if k != "per_video"})


if __name__ == "__main__":
    main()
