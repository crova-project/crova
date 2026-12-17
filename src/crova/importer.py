"""Import reference outputs produced outside crova into crova's layout.

A reference run made by other code (an earlier capture, another lab's export)
can be used as a crova reference if it has, per case, the logits at every response
position. This writes a workload with those cases, the responses and the logits:

  output/workload/   manifest.json (one split) and cases.jsonl with input_ids
  output/responses/  <case>.json
  output/logits/     <case>.safetensors  logits, response (int32), router_logits if present

config keys:
  output         destination directory
  model          crova model name (recorded in the manifest)
  eos_token_id   the model's end-of-sequence token
  logits         directory of <case>.safetensors files with `logits` and the response as
                 `response` or `response_tokens`; optionally `prompt_ids`, `router_logits`
  prompts        optional JSON file {case_id: prompt token IDs}, for files without prompt_ids
  cases          optional JSON file with a list of case IDs (default: every file); a case ID's
                 '/' is '__' in its file name, as everywhere in crova
  split          split name for these cases (default: development)

Logits are copied unchanged (same dtype and values).
"""
from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from . import io


def run(config):
    source = Path(config["logits"])
    out = Path(config["output"])
    if (out / "workload" / "manifest.json").exists():
        raise FileExistsError(f"{out} already holds an imported reference")
    prompts = io.read_json(config["prompts"]) if config.get("prompts") else {}
    if config.get("cases"):
        case_ids = io.read_json(config["cases"])
    else:
        case_ids = sorted(p.name[:-len(".safetensors")].replace("__", "/")
                          for p in source.glob("*.safetensors"))
    if not case_ids:
        raise ValueError(f"no cases found in {source}")
    (out / "logits").mkdir(parents=True, exist_ok=True)
    rows, positions = [], 0
    for cid in case_ids:
        values = load_file(str(io.case_file(source, cid, ".safetensors")))
        response = values.get("response", values.get("response_tokens"))
        if response is None or "logits" not in values:
            raise ValueError(f"{cid}: needs logits and response (or response_tokens)")
        if "prompt_ids" in values:
            prompt = values["prompt_ids"].tolist()
        elif cid in prompts:
            prompt = list(prompts[cid])
        else:
            raise ValueError(f"{cid}: no prompt_ids in the file and not in `prompts`")
        if values["logits"].shape[0] != response.numel():
            raise ValueError(f"{cid}: {values['logits'].shape[0]} logit rows for "
                             f"{response.numel()} response tokens")
        kept = {"logits": values["logits"].contiguous(), "response": response.to(torch.int32)}
        if "router_logits" in values:
            kept["router_logits"] = values["router_logits"].contiguous()
        save_file(kept, str(io.case_file(out / "logits", cid, ".safetensors")))
        io.write_json(io.case_file(out / "responses", cid, ".json"),
                      {"case_id": cid, "response": response.tolist(),
                       "eos": bool(response.numel()) and int(response[-1]) == config["eos_token_id"]})
        rows.append({"case_id": cid, "input_ids": prompt})
        positions += response.numel()
    io.write_jsonl(out / "workload" / "cases.jsonl", rows)
    io.write_json(out / "workload" / "manifest.json",
                  {"model": config["model"], "eos_token_id": config["eos_token_id"],
                   "splits": {config.get("split", "development"): case_ids},
                   "imported_from": str(source)})
    return {"cases": len(rows), "positions": positions}

