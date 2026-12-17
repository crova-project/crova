"""Selection metrics as a function of group size, on the same videos (experiments/E11).

  python3 experiments/video_algorithm_choice/selection_groups.py REF_DIR OTHER_DIR --out X.json [--check-ref DIR --check-other DIR]

REF_DIR / OTHER_DIR: score_videos.py outputs, one JSON per prompt with 16 results in seed order 1001..1016 (the
two must agree). Score = normalized Overall. For each prompt:
  fixed groups  - the 16 seeds split by seed order into 4 groups of 4 (1001-1004, ...), and the whole group of 16;
                  GRPO advantage = score - group mean (recomputed per group), sign flips between REF and OTHER
                  (exact zero = neutral, counted apart); top-1 agreement where REF has a single winner.
  curve         - the same two metrics averaged over all subsets of size N = 2, 4, 8, 16.
Primary (E11): per-prompt flip rate at 16 minus at 4 (fixed groups), mean over prompts, bootstrap over prompts
(2000, seed 0); likewise top-1. --check-*: the 1001-1004 scores must equal E04's for the same videos.
"""
import argparse
import json
import random
import statistics
from itertools import combinations
from pathlib import Path

SEEDS = [str(s) for s in range(1001, 1017)]


def load(d: Path) -> dict:
    out = {}
    for f in sorted(d.glob("p*.json")):
        m = json.loads(f.read_text())
        seeds = [Path(r["video"]).parent.name.rsplit("_s", 1)[1] for r in m["results"]]
        out[f.stem] = {"seeds": seeds, "scores": [r["normalized"]["Overall"] for r in m["results"]]}
    return out


def group_stats(a, b):
    """a, b: scores of one group under REF and OTHER. Returns (flips, from/to-neutral changes, n, top1 or None)."""
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    sa = [(x > ma) - (x < ma) for x in a]
    sb = [(y > mb) - (y < mb) for y in b]
    flips = sum(1 for x, y in zip(sa, sb) if x and y and x != y)
    neutral = sum(1 for x, y in zip(sa, sb) if (x == 0) != (y == 0))
    best = max(a)
    top1 = None
    if a.count(best) == 1:
        ib = max(range(len(b)), key=lambda i: b[i])
        top1 = float(b.count(max(b)) == 1 and ib == a.index(best))
    return flips, neutral, len(a), top1


def boot_mean(xs, n=2000, seed=0):
    rng = random.Random(seed)
    ms = sorted(statistics.fmean(rng.choice(xs) for _ in xs) for _ in range(n))
    return [ms[int(0.025 * n)], ms[int(0.975 * n) - 1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", type=Path)
    ap.add_argument("other", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check-ref", type=Path, help="E04 scores of REF's seeds 1001-1004 (4-seed files)")
    ap.add_argument("--check-other", type=Path, help="E04 scores of OTHER's seeds 1001-1004")
    a = ap.parse_args()
    R, O = load(a.ref), load(a.other)
    if sorted(R) != sorted(O):
        raise SystemExit(f"prompt sets differ: {sorted(R)} vs {sorted(O)}")
    rows = []
    for p in sorted(R):
        if R[p]["seeds"] != SEEDS or O[p]["seeds"] != SEEDS:
            raise SystemExit(f"{p}: seeds not 1001..1016 in order")
        ra, ob = R[p]["scores"], O[p]["scores"]
        row = {"prompt": p}
        g4 = [group_stats(ra[i:i + 4], ob[i:i + 4]) for i in range(0, 16, 4)]
        g16 = group_stats(ra, ob)
        row["flip_rate_4"] = sum(g[0] for g in g4) / 16
        row["flip_rate_16"] = g16[0] / 16
        row["neutral_changes_4"], row["neutral_changes_16"] = sum(g[1] for g in g4), g16[1]
        t4 = [g[3] for g in g4 if g[3] is not None]
        row["top1_4"] = statistics.fmean(t4) if t4 else None
        row["top1_4_groups_counted"] = len(t4)
        row["top1_16"] = g16[3]
        row["flip_rate_4_first_group"] = g4[0][0] / 4  # seeds 1001-1004: E04's design on this prompt
        row["top1_4_first_group"] = g4[0][3]
        curve = {}
        for n in (2, 4, 8, 16):
            fl, t1 = [], []
            for idx in combinations(range(16), n):
                f, _, k, t = group_stats([ra[i] for i in idx], [ob[i] for i in idx])
                fl.append(f / k)
                if t is not None:
                    t1.append(t)
            curve[n] = {"flip_rate": statistics.fmean(fl), "top1": statistics.fmean(t1) if t1 else None,
                        "subsets": len(fl), "subsets_with_single_ref_winner": len(t1)}
        row["curve"] = curve
        sd = statistics.stdev(ra)
        row["abs_diff_over_seed_sd_median"] = statistics.median(abs(x - y) / sd for x, y in zip(ra, ob))
        rows.append(row)
    d_flip = [r["flip_rate_16"] - r["flip_rate_4"] for r in rows]
    both = [r for r in rows if r["top1_16"] is not None and r["top1_4"] is not None]
    d_top = [r["top1_16"] - r["top1_4"] for r in both]
    summ = {
        "prompts": len(rows),
        "flip_rate_4_mean": statistics.fmean(r["flip_rate_4"] for r in rows),
        "flip_rate_16_mean": statistics.fmean(r["flip_rate_16"] for r in rows),
        "flip_diff_16_minus_4_mean": statistics.fmean(d_flip), "flip_diff_ci95": boot_mean(d_flip),
        "flip_rate_16_ci95": boot_mean([r["flip_rate_16"] for r in rows]),
        "top1_4_mean": statistics.fmean(r["top1_4"] for r in rows if r["top1_4"] is not None),
        "top1_16_mean": statistics.fmean(r["top1_16"] for r in rows if r["top1_16"] is not None),
        "top1_16_counted": sum(r["top1_16"] is not None for r in rows),
        "top1_diff_16_minus_4_mean": statistics.fmean(d_top) if d_top else None,
        "top1_diff_ci95": boot_mean(d_top) if len(d_top) > 1 else None,
        "first_group_flips": sum(round(r["flip_rate_4_first_group"] * 4) for r in rows),
        "first_group_top1": [r["top1_4_first_group"] for r in rows],
        "curve_mean": {n: {"flip_rate": statistics.fmean(r["curve"][n]["flip_rate"] for r in rows),
                           "top1": statistics.fmean(r["curve"][n]["top1"] for r in rows if r["curve"][n]["top1"] is not None)}
                       for n in (2, 4, 8, 16)},
        "per_prompt_flips_16": {r["prompt"]: round(r["flip_rate_16"] * 16) for r in rows},
        "per_prompt_top1_16": {r["prompt"]: r["top1_16"] for r in rows},
    }
    checks = {}
    for name, d, src in (("ref", a.check_ref, R), ("other", a.check_other, O)):
        if d:
            e = load(d)
            checks[name] = {p: e[p]["scores"] == src[p]["scores"][:4] for p in src if p in e}
    summ["e04_equality_checks"] = checks
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"ref": str(a.ref), "other": str(a.other), "summary": summ, "prompts": rows}, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
