"""Patch-embedding outputs and step latents compared pairwise (experiments/E10; also E07's saved outputs).

  python3 experiments/video_fp32/patch_and_steps.py --patch NAME=DIR ... --runs NAME=RUN_DIR ... --out X.json

--patch: directories from experiments/video_algorithm_choice/patch_embed_conv.py (patch_embed_out.pt, BF16). For every pair: fraction of
elements whose bits differ and relative RMS (rms(a-b)/rms(b)).
--runs: run directories with step_latents/ (--save-full). For every pair: relative RMS per step (rms(a-b)/rms(b)).
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import torch


def rel_rms(a, b):
    a, b = a.double(), b.double()
    return float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--runs", action="append", default=[], metavar="NAME=RUN_DIR")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = {"patch": {}, "runs": {}}
    P = {k: torch.load(Path(d) / "patch_embed_out.pt") for k, _, d in (s.partition("=") for s in a.patch)}
    for x, y in combinations(P, 2):
        res["patch"][f"{x}|{y}"] = {"frac_bits_differ": float((P[x].view(torch.int16) != P[y].view(torch.int16)).double().mean()),
                                    "rel_rms": rel_rms(P[x], P[y])}
    R = {k: Path(d) for k, _, d in (s.partition("=") for s in a.runs)}
    for x, y in combinations(R, 2):
        res["runs"][f"{x}|{y}"] = [rel_rms(torch.load(R[x] / "step_latents" / f"step_{k:03d}.pt"),
                                           torch.load(R[y] / "step_latents" / f"step_{k:03d}.pt")) for k in range(50)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    for k, v in res["patch"].items():
        print("patch", k, "frac %.6f rel_rms %.3e" % (v["frac_bits_differ"], v["rel_rms"]))
    for k, v in res["runs"].items():
        print("runs ", k, "step0 %.3e step9 %.3e step29 %.3e final %.4f" % (v[0], v[9], v[29], v[49]))


if __name__ == "__main__":
    main()
