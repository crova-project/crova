"""E18 summary from runs/e18-switch-decoder/{rule,switch}/*.json (experiments/E18). Host, stdlib only.

  python3 experiments/video_algorithm_choice/e18_summary.py --out X.json

Preconditions (rule = E02 C; switch frames hash = E11's recorded value; re-encoded switch mp4 = E11's) and the medians of
the 8-bit differing fraction from v1's frames per arm, the per-prompt ratio switch / rule, and switch vs rule.
"""
import argparse
import json
import statistics
from pathlib import Path

D = Path("runs/e18-switch-decoder")
P = ["p000", "p006", "p014", "p019", "p025", "p030", "p036", "p042"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for p in P:
        r, s = (json.loads((D / arm / f"{p}.json").read_text()) for arm in ("rule", "switch"))
        rows.append({"prompt": p, "rule_eq_e02c": r["refs"]["tool"]["equal"],
                     "switch_eq_e11_frames": s["expected_frames"]["e11switch"]["equal"],
                     "switch_eq_e11_mp4": s["mp4"]["e11switch"]["bytes_equal"],
                     "rule_v1": r["refs"]["v1"]["uint8_differ_frac"], "switch_v1": s["refs"]["v1"]["uint8_differ_frac"],
                     "switch_rule": s["refs"]["tool"]["uint8_differ_frac"],
                     "ratio": s["refs"]["v1"]["uint8_differ_frac"] / r["refs"]["v1"]["uint8_differ_frac"]})
    summ = {k: sum(x[k] for x in rows) for k in ("rule_eq_e02c", "switch_eq_e11_frames", "switch_eq_e11_mp4")}
    summ.update({f"{k}_median": statistics.median(x[k] for x in rows) for k in ("rule_v1", "switch_v1", "switch_rule", "ratio")})
    summ["ratio_range"] = [min(x["ratio"] for x in rows), max(x["ratio"] for x in rows)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summ, "prompts": rows}, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
