"""Make a perturbed copy of a saved starting noise on the CPU (experiments/E14 matched-start arm).

  python3 experiments/video_fp32/perturb_noise.py --noise noise/X.pt --rel 1e-4 --seed 0 --out noise/Y.pt

out = noise + rel * rms(noise) * N(0, 1) (torch CPU generator, given seed), same dtype; writes Y.pt and Y.json with
both hashes and the realised relative RMS difference. Refuses to overwrite.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", type=Path, required=True)
    ap.add_argument("--rel", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    x = torch.load(args.noise)
    g = torch.Generator().manual_seed(args.seed)
    rms = x.double().pow(2).mean().sqrt()
    y = (x.double() + args.rel * rms * torch.randn(x.shape, generator=g, dtype=torch.float64)).to(x.dtype)
    realised = float((y.double() - x.double()).pow(2).mean().sqrt() / rms)
    torch.save(y, args.out)
    meta = {"script": "experiments/video_fp32/perturb_noise.py", "source": str(args.noise), "source_sha256": sha(x),
            "rel": args.rel, "seed": args.seed, "realised_rel_rms": realised, "sha256": sha(y),
            "shape": list(y.shape), "dtype": str(y.dtype)}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
