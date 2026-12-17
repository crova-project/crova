"""Encode saved float frames to video.mp4 exactly as a run does (crova.video.outputs.save_outputs; experiments/E12).

Runs in diffusers.sif through bin/crova-video (same export_to_video and imageio/ffmpeg as the campaign runs).

  bin/crova-video --gpu N --log X diffusers experiments/video_algorithm_choice/encode_frames.py --frames F.npy --fps 24 --out DIR

Writes DIR/video.mp4 and DIR/encode_manifest.json (hashes of the frames, their 8-bit truncation and the mp4).
--lossless (experiments/E15): same 8-bit truncation and imageio writer, but libx264 at -qp 0 (lossless in YUV 4:2:0,
the pixel format export_to_video also uses), so only the RGB-to-YUV conversion and chroma subsampling remain.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from diffusers.utils import export_to_video

from crova.video.outputs import to_uint8
from crova.video.provenance import code_provenance


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--fps", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lossless", action="store_true")
    args = ap.parse_args()
    if (args.out / "video.mp4").exists():
        raise SystemExit(f"{args.out}/video.mp4 exists; refusing to overwrite")
    frames = np.load(args.frames)
    if frames.dtype != np.float32:
        raise ValueError(f"expected float32 frames, got {frames.dtype}")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.lossless:
        import imageio
        params = ["-qp", "0"]
        with imageio.get_writer(str(args.out / "video.mp4"), fps=args.fps, codec="libx264", quality=None,
                                pixelformat="yuv420p", macro_block_size=16, output_params=params) as w:
            for f in to_uint8(frames):
                w.append_data(f)
    else:
        export_to_video(list(frames), str(args.out / "video.mp4"), fps=args.fps)
    m = {"script": "experiments/video_algorithm_choice/encode_frames.py", **code_provenance(), "frames_file": str(args.frames),
         "fps": args.fps, "lossless": args.lossless,
         "encoder": {"codec": "libx264", "pixelformat": "yuv420p", "output_params": ["-qp", "0"]} if args.lossless else "export_to_video",
         "frames_sha256": sha(np.ascontiguousarray(frames).tobytes()), "frames_uint8_sha256": sha(np.ascontiguousarray(to_uint8(frames)).tobytes()),
         "mp4_sha256": sha((args.out / "video.mp4").read_bytes())}
    (args.out / "encode_manifest.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m))


if __name__ == "__main__":
    main()
