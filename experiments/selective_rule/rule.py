"""Choose which operators to compute in FP32 without the reference GPU (README.md in this folder).

  python experiments/selective_rule/rule.py singles  --model llama --output runs/llama/u1 [--time]
  python experiments/selective_rule/rule.py select   --model llama --output runs/llama/u1
  python experiments/selective_rule/rule.py evaluate --model llama --output runs/llama/u1
  python experiments/selective_rule/rule.py report   --model llama --output runs/llama/u1

singles   every operator type alone in FP32, plus native and FP32, on all development
          responses, against the reference GPU (`nvidia`) and the simulated second
          execution (`simulated`), with the rounding decomposition against the exact run.
select    the selection rule, reading only `simulated` on the selection responses:
          if FP32 does not bring the target closer to `simulated`, keep BF16; otherwise
          add operator types greedily until the set reaches 90% of FP32's gain or no type
          adds 0.02. Gain J = mean of the relative reductions of logit MSE and KL.
evaluate  the chosen set and fixed baselines against `nvidia` on the evaluation responses.
report    H1 (do single-type effects rank alike against both references?) and H2 (does
          the chosen set keep FP32's gain against the reference GPU?), with 95% bootstrap
          intervals over responses.

Responses: Jais selects on its 200 development responses and is evaluated on 1,200
held-out responses (runs/jais/nvidia-heldout); Llama selects on half A of its
development responses (sorted case IDs at even positions) and is evaluated on half B;
OLMoE selects and is evaluated on all 128 (selection never reads the reference GPU).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from crova import io
from crova.sites import ARCH_SITES, MODEL_SITES
from crova.sweep import setting_dir
from crova.workload import Workload

HERE = Path(__file__).resolve().parent
TYPES = {
    "jais": ["norm1", "q", "k", "v", "rope", "qk", "av", "o", "add1", "norm2", "up", "act", "down", "add2",
             "final_norm", "head"],
    "llama": ["norm1", "q", "k", "v", "rope", "qk", "av", "o", "add1", "norm2", "gate", "up", "act", "mul",
              "down", "add2", "final_norm", "head"],
    "olmoe": ["norm1", "q", "qn", "k", "kn", "v", "rope", "qk", "av", "o", "add1", "norm2", "router",
              "experts", "add2", "final_norm", "head"],
}
# fixed comparison sets: the paper's selective FP32 (everything but the MLP; for OLMoE the whole
# MoE layer, router included, as precision.py's "nomlp"), the output head alone, and the cheap
# set found on Jais (residual adds, post-attention norm, QK product)
def baselines(model):
    return {"all-except-mlp": "off:moe" if model == "olmoe" else "off:mlp", "head": "on:head",
            "jais-cheap": "on:add1+add2+norm2+qk"}
# U2: operators that matter only together, from E14's unit list (fixed before U1 ran)
COMPOUND = {"residual": ("add1", "add2"), "rope+rope_table": ("rope", "rope_table"),
            "softmax+av": ("softmax", "av")}
COMPOUND_LLAMA = {"act+mul": ("act", "mul")}
VARIANTS = {  # name: (compound units offered, stop when FP32 does not help)
    "u1": (False, True), "units": (True, True), "nostop": (False, False), "both": (True, False)}
TARGET, MIN_GAIN = 0.9, 0.02
SEED, RESAMPLES = 20260820, 10000


def set_name(types, model):
    order = TYPES[model]
    return "on:" + "+".join(sorted(types, key=order.index)) if types else "native"


def base_config(model, output, workload_dir=None):
    config = io.load_config(HERE / "configs" / f"{model}.yaml")
    tmp = Path(config.get("scratch", "/tmp/crova-u1")) / model
    config["references"] = {"nvidia": config["references"]["nvidia"], "simulated": str(tmp / "simulated")}
    config["exact"] = str(tmp / "exact")
    config["output"] = str(Path(output) / "development")
    if workload_dir:  # Jais evaluation on held-out responses
        config.update(workload=f"{workload_dir}/workload", responses=f"{workload_dir}/responses",
                      splits=["heldout"], references={"nvidia": f"{workload_dir}/logits"},
                      output=str(Path(output) / "heldout"))
        config.pop("exact")
    return config


def cases(model, part):
    config = io.load_config(HERE / "configs" / f"{model}.yaml")
    ids = sorted(Workload(config["workload"]).ids(config["splits"]))
    if model == "llama" and part in ("selection", "evaluation"):
        return ids[0::2] if part == "selection" else ids[1::2]
    if model == "jais" and part == "evaluation":
        return sorted(Workload("runs/jais/nvidia-heldout/workload").ids("heldout"))
    return ids


# -- running sweeps on the job's GPUs ------------------------------------------------------------
def part(settings, spec):
    """`--part K/N`: every N-th setting starting at K, so one stage can run as N separate jobs."""
    if not spec:
        return settings
    k, n = (int(v) for v in spec.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"--part needs 0 <= K < N, got {spec}")
    return settings[k::n]


def visible_gpus():
    gpus = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
    if not gpus:
        raise RuntimeError("set HIP_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES to the GPUs this stage may use")
    return gpus.split(",")


def sweep(config, settings, ids):
    """Run `crova sweep` for `settings` on `ids`, settings spread over the visible GPUs (one process
    per GPU). Pairs already written are skipped, so an interrupted stage resumes where it stopped."""
    out = Path(config["output"])
    todo = [s for s in dict.fromkeys(settings)
            if not all(io.case_file(out / setting_dir(s) / name, cid, ".stats.json").exists()
                       for name in config["references"] for cid in ids)]
    gpus = visible_gpus()
    groups = [todo[k::len(gpus)] for k in range(len(gpus))]
    procs = []
    for gpu, group in zip(gpus, groups):
        if not group:
            continue
        tag = f"gpu{gpu}-" + hashlib.sha1("|".join(group).encode()).hexdigest()[:10]
        path = out / "jobs" / f"{tag}.json"
        io.write_json(path, {**config, "settings": group, "case_ids": list(ids)})
        log = open(out / "jobs" / f"{tag}.log", "w")
        env = {**os.environ, "HIP_VISIBLE_DEVICES": gpu, "CUDA_VISIBLE_DEVICES": gpu}
        procs.append((subprocess.Popen([sys.executable, "-m", "crova.cli", "sweep", "--config", str(path)],
                                       env=env, stdout=log, stderr=subprocess.STDOUT), log.name, group))
    failed = [(name, group) for proc, name, group in procs if proc.wait() != 0]
    if failed:
        raise RuntimeError(f"sweep failed for {failed}; see the logs named")


# -- pooled gains -------------------------------------------------------------------------------
def _sums(directory, setting, reference, ids):
    folder = Path(directory) / setting_dir(setting) / reference
    rows = [io.read_json(io.case_file(folder, cid, ".stats.json")) for cid in ids]
    return {key: np.array([r[key] for r in rows], dtype=np.float64)
            for key in ("sq_err", "kl", "positions", "seconds") if key in rows[0]}


def gains(directory, setting, reference, ids, index=None):
    """R_mse, R_kl, J of `setting` against native; with `index`, arrays over bootstrap resamples."""
    s, n = _sums(directory, setting, reference, ids), _sums(directory, "native", reference, ids)
    if index is None:
        r = [1 - s[k].sum() / n[k].sum() for k in ("sq_err", "kl")]
    else:
        r = [1 - s[k][index].sum(1) / n[k][index].sum(1) for k in ("sq_err", "kl")]
    return r[0], r[1], (r[0] + r[1]) / 2


# -- stages ------------------------------------------------------------------------------------
def singles(args):
    config = base_config(args.model, args.output)
    settings = ["native", "fp32"] + [f"on:{t}" for t in TYPES[args.model]]
    if args.time:
        config["time"] = True
    sweep(config, part(settings, args.part), cases(args.model, "all"))


def select(args):
    config = base_config(args.model, args.output)
    config["references"] = {"simulated": config["references"]["simulated"]}  # never the reference GPU
    config.pop("exact")
    config["output"] = str(Path(args.output) / "selection")
    ids = cases(args.model, "selection")
    sweep(config, ["native", "fp32"], ids)
    j_fp32 = gains(config["output"], "fp32", "simulated", ids)[2]
    log = {"cases": len(ids), "J_fp32": j_fp32, "rounds": []}
    chosen, current = [], 0.0
    if j_fp32 <= 0:
        log["decision"] = "keep BF16"
    else:
        single_seconds = _single_seconds(args)
        while len(chosen) < len(TYPES[args.model]):
            trial = {t: set_name(chosen + [t], args.model) for t in TYPES[args.model] if t not in chosen}
            sweep(config, list(trial.values()), ids)
            scored = {t: gains(config["output"], s, "simulated", ids)[2] for t, s in trial.items()}
            best = max(scored, key=lambda t: (scored[t], -single_seconds.get(t, 0.0)))
            log["rounds"].append({"set": trial[best], "J": scored[best], "added": best,
                                  "candidates": scored})
            if scored[best] - current < MIN_GAIN:
                log["rounds"][-1]["kept"] = False
                break
            chosen, current = chosen + [best], scored[best]
            if current >= TARGET * j_fp32:
                break
        log["decision"] = set_name(chosen, args.model)
    io.write_json(Path(args.output) / "selection.json", log)
    print(json.dumps({k: v for k, v in log.items() if k != "rounds"}, indent=1))


def site_order(model):
    return list(ARCH_SITES["jais2" if model == "jais" else model]) + list(MODEL_SITES)


def candidates(model, units):
    result = {t: (t,) for t in TYPES[model]}
    if units:
        result.update(COMPOUND)
        if model == "llama":
            result.update(COMPOUND_LLAMA)
    return result


def members_name(members, model):
    order = site_order(model)
    return "on:" + "+".join(sorted(set(members), key=order.index)) if members else "native"


def select2(args):
    """U2 (registrations: U2): the four rule variants on all development responses, against the
    simulated execution with chunk size `--chunk`. Variants share one output folder, so a set
    measured for one variant is not recomputed for another."""
    name = "simulated" if args.chunk == 32 else f"simulated{args.chunk}"
    folder = "simulated" if args.chunk == 32 else f"simulated-c{args.chunk}"
    config = base_config(args.model, args.output)
    config["references"] = {name: str(Path(config["exact"]).parent / folder)}  # never the reference GPU
    config.pop("exact")
    config["output"] = str(Path(args.output) / f"selection-c{args.chunk}")
    ids = cases(args.model, "all")
    sweep(config, ["native", "fp32"], ids)
    j_fp32 = float(gains(config["output"], "fp32", name, ids)[2])
    seconds = _single_seconds(args)
    for variant in args.variants:
        units, stop_if_fp32_hurts = VARIANTS[variant]
        offered = candidates(args.model, units)
        log = {"variant": variant, "chunk": args.chunk, "cases": len(ids), "J_fp32": j_fp32, "rounds": []}
        chosen, current = (), 0.0
        if not (stop_if_fp32_hurts and j_fp32 <= 0):
            while True:
                trial = {}
                for unit, members in offered.items():
                    if set(members) <= set(chosen):
                        continue
                    setting = members_name(chosen + members, args.model)
                    trial.setdefault(setting, unit)
                if not trial:
                    break
                sweep(config, list(trial), ids)
                scored = {setting: float(gains(config["output"], setting, name, ids)[2]) for setting in trial}
                cost = {setting: sum(seconds.get(m, 0.0) for m in offered[trial[setting]])
                        for setting in trial}
                best = max(scored, key=lambda st: (scored[st], -cost[st]))
                accepted = scored[best] - current >= MIN_GAIN
                log["rounds"].append({"set": best, "added": trial[best], "J": scored[best], "kept": accepted,
                                      "candidates": {trial[st]: v for st, v in scored.items()}})
                if not accepted:
                    break
                chosen, current = tuple(chosen) + offered[trial[best]], scored[best]
                if j_fp32 > 0 and current >= TARGET * j_fp32:
                    break
        log["decision"] = members_name(chosen, args.model) if chosen else "keep BF16"
        log["J"] = current
        io.write_json(Path(args.output) / f"selection-{variant}-c{args.chunk}.json", log)
        print(variant, args.chunk, log["decision"], round(current, 4), flush=True)


def _single_seconds(args):
    """Median forward time per type from `singles --time`, for tie-breaking only."""
    out, ids = Path(args.output) / "development", cases(args.model, "all")
    result = {}
    for t in TYPES[args.model]:
        try:
            result[t] = float(np.median(_sums(out, f"on:{t}", "nvidia", ids)["seconds"]))
        except (FileNotFoundError, KeyError):
            pass
    return result


def evaluate(args):
    decision = io.read_json(Path(args.output) / "selection.json")["decision"]
    settings = ["native", "fp32", *baselines(args.model).values()]
    if decision != "keep BF16":
        settings.append(decision)
    heldout = "runs/jais/nvidia-heldout" if args.model == "jais" else None
    config = base_config(args.model, args.output, heldout)
    if heldout is None:
        config["references"] = {"nvidia": config["references"]["nvidia"]}
        config.pop("exact")
        config["output"] = str(Path(args.output) / "evaluation")
    sweep(config, part(settings, args.part), cases(args.model, "evaluation"))


def spearman(x, y):
    """Rank correlation (average ranks for ties)."""
    def ranks(v):
        v = np.asarray(v, dtype=np.float64)
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        for value in np.unique(v):
            r[v == value] = r[v == value].mean()
        return r
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def report(args):
    out = Path(args.output)
    result = {"model": args.model}
    # H1: single types, all development responses, against both references
    dev, ids = out / "development", cases(args.model, "all")
    singles_j = {t: {ref: gains(dev, f"on:{t}", ref, ids)[2] for ref in ("nvidia", "simulated")}
                 for t in TYPES[args.model]}
    rho = spearman([v["simulated"] for v in singles_j.values()], [v["nvidia"] for v in singles_j.values()])
    result["H1"] = {"spearman": rho, "singles": singles_j,
                    "fp32_mse_change_pct": {ref: -100 * gains(dev, "fp32", ref, ids)[0]
                                            for ref in ("nvidia", "simulated")}}
    # H2: the chosen set and baselines against the reference GPU on the evaluation responses
    selection = io.read_json(out / "selection.json")
    decision = selection["decision"]
    ev = out / ("heldout" if args.model == "jais" else "evaluation")
    ev_ids = cases(args.model, "evaluation")
    index = np.random.default_rng(SEED).integers(0, len(ev_ids), size=(RESAMPLES, len(ev_ids)))
    fp32 = gains(ev, "fp32", "nvidia", ev_ids)
    fp32_draws = gains(ev, "fp32", "nvidia", ev_ids, index)
    rows = {}
    for label, setting in {"fp32": "fp32", **baselines(args.model),
                           **({} if decision == "keep BF16" else {"chosen": decision})}.items():
        point = gains(ev, setting, "nvidia", ev_ids)
        draws = gains(ev, setting, "nvidia", ev_ids, index)
        rows[label] = {"setting": setting,
                       "R_mse": point[0], "R_kl": point[1],
                       "share_of_fp32_mse": point[0] / fp32[0], "share_of_fp32_kl": point[1] / fp32[1],
                       "share_mse_ci95": list(np.percentile(draws[0] / fp32_draws[0], [2.5, 97.5])),
                       "share_kl_ci95": list(np.percentile(draws[1] / fp32_draws[1], [2.5, 97.5]))}
    result["H2"] = {"decision": decision, "evaluation_cases": len(ev_ids), "rows": rows}
    io.write_json(out / "report.json", result)
    print(json.dumps(result, indent=1, default=float))


def fresh_config(args):
    """The fresh reference-GPU data for U2: `--fresh DIR` holds eval/{workload,responses,logits}."""
    fresh = Path(args.fresh)
    config = io.load_config(HERE / "configs" / f"{args.model}.yaml")
    config.update(workload=str(fresh / "eval/workload"), responses=str(fresh / "eval/responses"),
                  splits=["evaluation"], references={"nvidia": str(fresh / "eval/logits")},
                  output=str(Path(args.output) / "fresh"), time=True)
    return config, sorted(Workload(fresh / "eval/workload").ids("evaluation"))


def chosen_sets(args):
    """The set each rule variant chose with the chunk-32 simulated execution (the registered one)."""
    result = {}
    for variant in VARIANTS:
        decision = io.read_json(Path(args.output) / f"selection-{variant}-c32.json")["decision"]
        result[variant] = "native" if decision == "keep BF16" else decision
    return result


def evaluate2(args):
    """U2: native, FP32, the fixed comparison sets and every variant's chosen set on the fresh
    responses, against the reference GPU, with forward times (run alone on its GPUs)."""
    config, ids = fresh_config(args)
    settings = ["native", "fp32", *baselines(args.model).values(), *chosen_sets(args).values()]
    sweep(config, part(settings, args.part), ids)


def report2(args):
    config, ids = fresh_config(args)
    out = Path(config["output"])
    index = np.random.default_rng(SEED).integers(0, len(ids), size=(RESAMPLES, len(ids)))
    fp32, fp32_draws = gains(out, "fp32", "nvidia", ids), gains(out, "fp32", "nvidia", ids, index)
    labels = {"fp32": "fp32", **baselines(args.model),
              **{f"rule-{v}": s for v, s in chosen_sets(args).items()}}
    rows = {}
    for label, setting in labels.items():
        point, draws = gains(out, setting, "nvidia", ids), gains(out, setting, "nvidia", ids, index)
        rows[label] = {
            "setting": setting, "R_mse": point[0], "R_kl": point[1],
            "R_mse_ci95": list(np.percentile(draws[0], [2.5, 97.5])),
            "R_kl_ci95": list(np.percentile(draws[1], [2.5, 97.5])),
            "share_of_fp32_mse": point[0] / fp32[0], "share_of_fp32_kl": point[1] / fp32[1],
            "share_mse_ci95": list(np.percentile(draws[0] / fp32_draws[0], [2.5, 97.5])),
            "share_kl_ci95": list(np.percentile(draws[1] / fp32_draws[1], [2.5, 97.5])),
            "median_seconds": float(np.median(_sums(out, setting, "nvidia", ids)["seconds"]))}
    native_seconds = float(np.median(_sums(out, "native", "nvidia", ids)["seconds"]))
    u2 = rows["rule-both"]
    if args.model == "olmoe":  # registered: a set is chosen, R_kl interval above 0, R_mse >= 0
        h2 = u2["setting"] != "native" and u2["R_kl_ci95"][0] > 0 and u2["R_mse"] >= 0
    else:  # registered: >= 0.75 of FP32's R_mse and R_kl, no slower than all-except-MLP
        h2 = (u2["share_of_fp32_mse"] >= 0.75 and u2["share_of_fp32_kl"] >= 0.75
              and u2["median_seconds"] <= rows["all-except-mlp"]["median_seconds"])
    result = {"model": args.model, "evaluation_cases": len(ids), "native_median_seconds": native_seconds,
              "H2": bool(h2), "rows": rows}
    io.write_json(Path(args.output) / "report2.json", result)
    print(json.dumps(result, indent=1, default=float))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["singles", "select", "select2", "evaluate", "report",
                                          "evaluate2", "report2"])
    parser.add_argument("--model", required=True, choices=sorted(TYPES))
    parser.add_argument("--output", required=True)
    parser.add_argument("--time", action="store_true", help="singles: record forward times")
    parser.add_argument("--part", help="singles, evaluate: run only settings K, K+N, ... (K/N)")
    parser.add_argument("--variants", nargs="+", choices=sorted(VARIANTS), default=list(VARIANTS),
                        help="select2: rule variants, run in this order")
    parser.add_argument("--fresh", help="evaluate2, report2: folder with eval/{workload,responses,logits}")
    parser.add_argument("--chunk", type=int, default=32,
                        help="select2: chunk size of the simulated execution")
    args = parser.parse_args(argv)
    {"singles": singles, "select": select, "select2": select2, "evaluate": evaluate, "report": report,
     "evaluate2": evaluate2, "report2": report2}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
