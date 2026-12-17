"""Generate a starting-noise tensor on the CPU and save it with its SHA-256.

Both vendors load this file instead of sampling noise from their own GPU
random-number generators (ADR 0006). Give either the video size
(--frames/--height/--width, Wan 2.2 TI2V-5B geometry) or an explicit --shape.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from crova.video.geometry import latent_shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--frames", type=int, help="video frames, 4k+1 (e.g. 49, 81, 121)")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--shape", type=int, nargs="+",
                    help="explicit latent shape instead of --frames, e.g. 1 48 13 30 52")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if (args.frames is None) == (args.shape is None):
        ap.error("give exactly one of --frames or --shape")
    shape = list(args.shape) if args.shape else list(latent_shape(args.frames, args.height, args.width))

    gen = torch.Generator("cpu").manual_seed(args.seed)
    noise = torch.randn(*shape, generator=gen, dtype=torch.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(noise, args.out)
    digest = hashlib.sha256(noise.numpy().tobytes()).hexdigest()
    meta = {"seed": args.seed, "shape": shape, "dtype": "float32",
            "generator": "torch.Generator('cpu')", "torch": torch.__version__,
            "sha256_values": digest}
    if args.frames is not None:
        meta.update(frames=args.frames, height=args.height, width=args.width, model_geometry="Wan2.2-TI2V-5B")
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
