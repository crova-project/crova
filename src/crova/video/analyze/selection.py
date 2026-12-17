"""Selection-family metrics between two scorings of the same prompts x seeds (ADR 0010, ADR 0015, ADR 0014).

Runs on the host (standard library only). Inputs are directories of score_videos.py outputs, one JSON per prompt
with one result per seed, in seed order. Score = VideoAlign normalized Overall (VQ + MQ + TA).

  python3 -m crova.video.analyze.selection REF_DIR OTHER_DIR --out X.json

Per prompt group: top-1 agreement (only where the reference has a single winner; reference tie rate reported),
Kendall tau-b, GRPO advantage (score - group mean) sign flips, with exactly zero counted as neutral and a change
from or to neutral reported separately; |score difference| per video against the within-prompt seed spread
(standard deviation of the reference scores). 95% intervals: bootstrap over prompts (2000 resamples, seed 0).
"""
import argparse
import json
import math
import random
import statistics
from pathlib import Path


def load(d: Path) -> dict:
    groups = {}
    for f in sorted(d.glob("p*.json")):
        m = json.loads(f.read_text())
        groups[f.stem] = {"scores": [r["normalized"]["Overall"] for r in m["results"]],
                          "seeds": [Path(r["video"]).parent.name.rsplit("_s", 1)[1] for r in m["results"]],
                          "repeats_identical": all(r["repeats_identical"] for r in m["results"])}
    return groups


def kendall_tau_b(x, y):
    n = len(x); conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return None if denom == 0 else (conc - disc) / denom


def sign(v):
    return 0 if v == 0 else (1 if v > 0 else -1)


def per_prompt(a, b):
    ma, mb = statistics.mean(a), statistics.mean(b)
    adv_a, adv_b = [sign(s - ma) for s in a], [sign(s - mb) for s in b]
    top = max(a)
    single = a.count(top) == 1
    return {
        "ref_single_winner": single,
        "top1_agree": (b.index(max(b)) == a.index(top) and b.count(max(b)) == 1) if single else None,
        "other_tied_top": b.count(max(b)) > 1,
        "tau_b": kendall_tau_b(a, b),
        "sign_flips": sum(1 for x, y in zip(adv_a, adv_b) if x * y == -1),
        "neutral_changes": sum(1 for x, y in zip(adv_a, adv_b) if (x == 0) != (y == 0)),
        "abs_diff": [abs(x - y) for x, y in zip(a, b)],
        "seed_sd": statistics.stdev(a),
    }


def summarize(rows):
    singles = [r for r in rows if r["ref_single_winner"]]
    taus = [r["tau_b"] for r in rows if r["tau_b"] is not None]
    n_videos = sum(len(r["abs_diff"]) for r in rows)
    diffs = [d for r in rows for d in r["abs_diff"]]
    ratio = [d / r["seed_sd"] for r in rows for d in r["abs_diff"] if r["seed_sd"] > 0]
    return {
        "prompts": len(rows),
        "tau_b_excluded": sum(1 for r in rows if r["tau_b"] is None),
        "seed_sd_zero": sum(1 for r in rows if r["seed_sd"] == 0),
        "other_tied_top_among_single": sum(1 for r in singles if r["other_tied_top"]),
        "ref_tie_rate": 1 - len(singles) / len(rows),
        "top1_agreement": sum(r["top1_agree"] for r in singles) / len(singles) if singles else None,
        "tau_b_mean": statistics.mean(taus) if taus else None,
        "sign_flip_rate": sum(r["sign_flips"] for r in rows) / n_videos,
        "neutral_change_rate": sum(r["neutral_changes"] for r in rows) / n_videos,
        "abs_diff_median": statistics.median(diffs),
        "abs_diff_over_seed_sd_median": statistics.median(ratio) if ratio else None,
        "exact_equal_scores_frac": sum(1 for d in diffs if d == 0) / len(diffs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", type=Path)
    ap.add_argument("other", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    A, B = load(args.ref), load(args.other)
    if set(A) != set(B) or not A:
        raise ValueError(f"prompt sets differ or are empty: only in ref {sorted(set(A) - set(B))}, "
                         f"only in other {sorted(set(B) - set(A))}")
    rows = []
    for p in sorted(A):
        if A[p]["seeds"] != B[p]["seeds"]:
            raise ValueError(f"{p}: seeds differ or are in a different order: {A[p]['seeds']} vs {B[p]['seeds']}")
        rows.append({"prompt": p, **per_prompt(A[p]["scores"], B[p]["scores"]),
                     "ref_scores": A[p]["scores"], "other_scores": B[p]["scores"]})
    point = summarize(rows)
    rng = random.Random(0)
    boots = [summarize([rng.choice(rows) for _ in rows]) for _ in range(2000)]
    ci = {}
    for k, v in point.items():
        if isinstance(v, float):
            vals = sorted(b[k] for b in boots if b[k] is not None)
            ci[k] = [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]] if vals else None
    point["scorer_repeats_identical"] = all(A[p]["repeats_identical"] and B[p]["repeats_identical"] for p in A)
    result = {"ref": str(args.ref), "other": str(args.other), "summary": point, "ci95": ci, "prompts": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps({"summary": point, "ci95": ci}, indent=2))


if __name__ == "__main__":
    main()
