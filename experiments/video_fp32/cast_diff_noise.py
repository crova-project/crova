"""Noise whose difference from a base noise equals what a BF16 transformer sees between two noises (experiments/E16).

  python3 experiments/video_fp32/cast_diff_noise.py --base noise/A.pt --pert noise/B.pt --out noise/C.pt

C = A + (bf16(B) - bf16(A)), computed in float64 and stored in A's dtype (CPU). An FP32 transformer started from A and C
sees at step 0 the input difference a BF16 transformer sees between A and B (WanPipeline casts latents to the
transformer's dtype). Writes C.pt and C.json (hashes, relative RMS of C - A and of the BF16 cast difference). Refuses to
overwrite.
"""
import argparse
import json
from pathlib import Path

import torch
from perturb_noise import sha


def rel(d, x):
    return float(d.double().pow(2).mean().sqrt() / x.double().pow(2).mean().sqrt())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--pert", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    a, b = torch.load(args.base), torch.load(args.pert)
    d = b.bfloat16().double() - a.bfloat16().double()
    c = (a.double() + d).to(a.dtype)
    torch.save(c, args.out)
    meta = {"script": "experiments/video_fp32/cast_diff_noise.py", "base": str(args.base), "base_sha256": sha(a),
            "pert": str(args.pert), "pert_sha256": sha(b), "sha256": sha(c), "shape": list(c.shape), "dtype": str(c.dtype),
            "rel_rms_bf16_cast_diff": rel(d, a), "rel_rms_out_minus_base": rel(c.double() - a.double(), a),
            "frac_elements_cast_diff": float((d != 0).double().mean()),
            "max_abs_out_minus_base_minus_cast_diff": float((c.double() - a.double() - d).abs().max())}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
