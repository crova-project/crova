"""Compare two runs step by step: bit-equal fraction, max and mean absolute difference.

Run A is treated as the reference.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    a32, b32 = a.float(), b.float()
    diff = (a32 - b32).abs()
    return {
        "bit_equal_frac": (a.view(torch.int32 if a.dtype == torch.float32 else torch.int16)
                           == b.view(torch.int32 if b.dtype == torch.float32 else torch.int16)).float().mean().item(),
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "rel_rmse": (diff.pow(2).mean().sqrt() / a32.pow(2).mean().sqrt()).item(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--out", type=Path, help="write the full comparison as JSON")
    args = ap.parse_args()

    steps_a = sorted((args.run_a / "step_latents").glob("step_*.pt"))
    steps_b = sorted((args.run_b / "step_latents").glob("step_*.pt"))
    if [p.name for p in steps_a] != [p.name for p in steps_b]:
        raise ValueError("runs have different step files")

    rows = []
    for pa, pb in zip(steps_a, steps_b):
        a, b = torch.load(pa), torch.load(pb)
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"{pa.name}: shape/dtype mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
        rows.append({"step": pa.stem, **stats(a, b)})

    fa, fb = np.load(args.run_a / "frames.npy"), np.load(args.run_b / "frames.npy")
    frame_diff = np.abs(fa.astype(np.float64) - fb.astype(np.float64))
    summary = {
        "steps": rows,
        "frames": {"bit_equal_frac": float((fa == fb).mean()),
                   "max_abs": float(frame_diff.max()), "mean_abs": float(frame_diff.mean())},
    }
    for r in rows:
        print(f"{r['step']}  bit_equal={r['bit_equal_frac']:.6f}  max_abs={r['max_abs']:.3e}  rel_rmse={r['rel_rmse']:.3e}")
    print("frames", summary["frames"])
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
