"""Encode a run's frames.npy to mp4 exactly as run_wan_diffusers.py does (diffusers export_to_video).

Gives FastVideo runs (which save frames only) the same video encoding as diffusers runs,
so the scorer sees identically encoded inputs.
"""
import argparse
from pathlib import Path

import numpy as np
from diffusers.utils import export_to_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--out", type=Path, help="default: <run_dir>/video.mp4")
    args = ap.parse_args()

    out = args.out or args.run_dir / "video.mp4"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    frames = np.load(args.run_dir / "frames.npy")
    export_to_video(list(frames), str(out), fps=args.fps)
    print(out)


if __name__ == "__main__":
    main()
