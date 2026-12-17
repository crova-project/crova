"""Which checks tell a faulty copy of a model from a healthy one on the same GPU (README.md here).

  python experiments/fault_check/analyze.py --runs runs/llama/f1 --reference-accuracy ACC.json \
      --faults w12 w10 w8 w6 w5 w4 eps=1e-6 head=16:0 rope-scaling-off

Expects for every fault and for `healthy`:
  RUNS/<folder>/accuracy.json          crova accuracy output (rows in benchmark order)
  RUNS/<folder>/forward/nvidia/*.stats.json, RUNS/<folder>/forward/healthy/*.stats.json
where <folder> is the fault with '=' and ':' replaced by '_'.
ACC.json is the reference GPU's accuracy output in the same format and order.

Detection rules (fixed before the run):
  accuracy   exact McNemar on right/wrong, faulty copy against the reference GPU, p < 0.05 on
             either benchmark
  answers    the faulty copy disagrees with the reference GPU on more questions than the healthy
             copy does: exact McNemar on the paired disagreement indicators, p < 0.05, either benchmark
  kl         per-response KL against the reference GPU above the healthy copy's on at least 76 of
             128 responses, and pooled KL at least 1.5 times the healthy copy's
  same_gpu   logits not bit-identical to the healthy copy on the same GPU
"""
from __future__ import annotations

import argparse
import json
import re
from math import comb
from pathlib import Path

from crova import io


def binomial_two_sided(k, n):
    """Exact two-sided binomial test at p = 1/2."""
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def mcnemar(x, y):
    """x, y: paired booleans. Exact McNemar p and the two discordant counts."""
    b = sum(a and not c for a, c in zip(x, y))
    c = sum(c and not a for a, c in zip(x, y))
    return binomial_two_sided(b, b + c), b, c


def folder(fault):
    """Output folder name of a fault ('head=16:0' -> 'head_16_0'; some file systems refuse ':')."""
    return re.sub(r"[=:]", "_", fault)


def rows(path):
    return io.read_json(path)["rows"]


def by_benchmark(target, reference):
    if len(target) != len(reference):
        raise ValueError(f"{len(target)} rows against {len(reference)}")
    for t, r in zip(target, reference):
        if t["answer"] != r["answer"] or t["category"] != r["category"]:
            raise ValueError(f"row order differs at {t['case_id']}")
    result = {}
    for bench in sorted({r["category"] for r in reference}):
        idx = [i for i, r in enumerate(reference) if r["category"] == bench]
        result[bench] = idx
    return result


def forward_stats(folder):
    files = sorted(Path(folder).glob("*.stats.json"))
    if not files:
        raise FileNotFoundError(folder)
    return {f.name: io.read_json(f) for f in files}


def analyze(runs, reference_accuracy, faults):
    reference = rows(reference_accuracy)
    healthy = rows(Path(runs) / "healthy" / "accuracy.json")
    groups = by_benchmark(healthy, reference)
    healthy_nv = forward_stats(Path(runs) / "healthy" / "forward" / "nvidia")
    healthy_kl = sum(s["kl"] for s in healthy_nv.values())
    report = {}
    for fault in ["healthy", *faults]:
        target = rows(Path(runs) / folder(fault) / "accuracy.json")
        by_benchmark(target, reference)
        entry = {"benchmarks": {}}
        acc_hit = ans_hit = False
        for bench, idx in groups.items():
            right_t = [target[i]["correct"] for i in idx]
            right_r = [reference[i]["correct"] for i in idx]
            diff_t = [target[i]["predicted"] != reference[i]["predicted"] for i in idx]
            diff_h = [healthy[i]["predicted"] != reference[i]["predicted"] for i in idx]
            p_acc, wrong_now, right_now = mcnemar(right_r, right_t)
            p_ans, more, fewer = mcnemar(diff_t, diff_h)
            acc_hit |= p_acc < 0.05
            ans_hit |= p_ans < 0.05 and more > fewer
            entry["benchmarks"][bench] = {
                "questions": len(idx), "accuracy": 100 * sum(right_t) / len(idx),
                "reference_accuracy": 100 * sum(right_r) / len(idx),
                "correct_to_wrong": wrong_now, "wrong_to_correct": right_now, "accuracy_p": p_acc,
                "answers_changed": sum(diff_t), "answers_changed_healthy": sum(diff_h), "answers_p": p_ans}
        nv = forward_stats(Path(runs) / folder(fault) / "forward" / "nvidia")
        same = forward_stats(Path(runs) / folder(fault) / "forward" / "healthy")
        if nv.keys() != healthy_nv.keys():
            raise ValueError(f"{fault}: response set differs from healthy")
        above = sum(nv[k]["kl"] > healthy_nv[k]["kl"] for k in nv)
        kl = sum(s["kl"] for s in nv.values())
        positions = sum(s["positions"] for s in nv.values())
        equal = sum(s["equal_bits"] for s in same.values())
        elements = sum(s["positions"] * s["vocab"] for s in same.values())
        entry.update({
            "kl_pooled": kl / positions, "kl_ratio_to_healthy": kl / healthy_kl,
            "responses_kl_above_healthy": above, "responses": len(nv),
            "top1_pct": 100 * sum(s["top1"] for s in nv.values()) / positions,
            "same_gpu_bit_equal_pct": 100 * equal / elements,
            "detected": {"accuracy": acc_hit, "answers": ans_hit,
                         "kl": above >= 76 and kl >= 1.5 * healthy_kl,
                         "same_gpu": equal < elements}})
        report[fault] = entry
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True)
    parser.add_argument("--reference-accuracy", required=True)
    parser.add_argument("--faults", nargs="+", required=True)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    report = analyze(args.runs, args.reference_accuracy, args.faults)
    io.write_json(args.output or Path(args.runs) / "report.json", report)
    print(json.dumps({f: e["detected"] for f, e in report.items()}, indent=1))


if __name__ == "__main__":
    main()
