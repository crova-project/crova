"""Compare many operator-level precision settings with one model load.

`forward` measures one setting per run. A sweep loads the BF16 model once with
operator sites (sites.py) and, for each case, computes the logits under every
listed setting and compares them with every reference. References are read once
per case, which matters when they are large.

config keys:
  model, workload, responses, mode, splits, shard/num_shards, matmul_order, device
                as in `forward` (the model always runs with precision: sites)
  settings      list of site settings, e.g. [native, fp32, "on:head", "on:add1+add2"]
  references    {name: logits directory}
  exact         optional logits of an exact run, adds the rounding decomposition
  output        output/<setting>/<reference>/<case>.stats.json; settings already
                finished for a case are skipped
  time          optional: also record the forward time of each setting and case

Pool the statistics afterwards with `summarize_sweep` (or `crova compare` per
directory).
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import io, metrics
from .capture import _cases, mode_of, position_logits
from .models import environment, experts_per_token, load_from_config
from .workload import Workload


def setting_dir(setting):
    """A file-system name for a setting ('on:add1+add2@0-3' -> 'on_add1+add2@0-3')."""
    return setting.replace(":", "_").replace(",", ";")


@torch.no_grad()
def run(config):
    settings = list(dict.fromkeys(config["settings"]))
    if not settings:
        raise ValueError("a sweep needs at least one setting")
    references = {str(k): Path(v) for k, v in config["references"].items()}
    workload = Workload(config["workload"])
    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    model = load_from_config({**config, "precision": "sites", "sites": settings[0]})
    executor = model.site_executor
    k_experts = experts_per_token(model.config, config["model"])
    io.write_json(out / f"environment-{config.get('shard', 0)}.json", environment())
    mode = mode_of(config)
    cases = _cases(config, workload)
    started = time.time()
    for k, cid in enumerate(cases):
        def target(setting, name, cid=cid):
            return io.case_file(out / setting_dir(setting) / name, cid, ".stats.json")
        todo = [s for s in settings if not all(target(s, name).exists() for name in references)]
        if not todo:
            continue
        refs = {name: load_file(str(io.case_file(d, cid, ".safetensors"))) for name, d in references.items()}
        exact = (load_file(str(io.case_file(config["exact"], cid, ".safetensors")))
                 if config.get("exact") else None)
        response = io.read_json(io.case_file(config["responses"], cid, ".json"))["response"]
        prompt = workload.cases[cid]["input_ids"]
        for setting in todo:
            executor.set(setting)
            if config.get("time"):
                torch.cuda.synchronize()
            begin = time.time()
            values = position_logits(model, prompt, response, mode, moe=k_experts > 0)
            seconds = time.time() - begin
            for name, ref in refs.items():
                stats = metrics.case_stats(ref, values, experts_per_token=k_experts, exact=exact)
                if config.get("time"):
                    stats["seconds"] = seconds
                io.write_json(target(setting, name), stats)
        print(f"[sweep] {k + 1}/{len(cases)} settings={len(todo)} positions={len(response)} "
              f"{time.time() - started:.0f}s", flush=True)


def summarize_sweep(output, settings, reference, case_ids):
    """{setting: pooled summary} for one reference, from a sweep's output directory."""
    result = {}
    for setting in settings:
        directory = Path(output) / setting_dir(setting) / reference
        per_case = {cid: io.read_json(io.case_file(directory, cid, ".stats.json")) for cid in case_ids}
        result[setting] = metrics.summarize(per_case)
    return result
