"""Decode saved Wan final latents and write each as a lossless video, for scoring on one machine (ADR 0025).

Decodes exactly as crova.video.generate.decode_latent (VAE in FP32, WanPipeline's un-normalisation, vae.decode,
VideoProcessor postprocessing; that tool reproduces in-pipeline frames bit for bit under one algorithm choice, E02)
and encodes as experiments/video_algorithm_choice/encode_frames.py --lossless (8-bit truncation as export_to_video, libx264 -qp 0,
yuv420p, experiments/E15). The VAE is loaded once for all latents. The videos are written where --mp4-dir says
(a scratch directory for scoring), as MP4_DIR/NAME/video.mp4 so scorers and selection.py read the seed from the
folder name as for campaign runs; the JSON keeps every hash, so a video can be rebuilt and checked.

  bin/crova-video --gpu N --log X diffusers crova.video.checks.decode_lossless --latents A.pt B.pt ... \
      --names a b ... --mp4-dir /tmp/DIR --fps 24 --out X.json
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import diffusers
import imageio
import numpy as np
import torch
from diffusers import AutoencoderKLWan
from diffusers.video_processor import VideoProcessor

from crova.video.outputs import to_uint8
from crova.video.provenance import code_provenance, kernel_selection, sha256_tensor


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    ap.add_argument("--latents", type=Path, nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True, help="one file name stem per latent")
    ap.add_argument("--mp4-dir", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if len(args.names) != len(args.latents):
        raise ValueError("--names must give one name per latent")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")
    args.mp4_dir.mkdir(parents=True, exist_ok=True)

    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32).to("cuda")
    mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to("cuda", vae.dtype)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to("cuda", vae.dtype)
    processor = VideoProcessor(vae_scale_factor=16)
    results = []
    for path, name in zip(args.latents, args.names):
        lat = torch.load(path)
        latents = lat.to("cuda", vae.dtype) / inv_std + mean
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            video = vae.decode(latents, return_dict=False)[0]
        torch.cuda.synchronize()
        decode_s = time.time() - t0
        frames = processor.postprocess_video(video, output_type="np")[0]
        mp4 = args.mp4_dir / name / "video.mp4"
        mp4.parent.mkdir(parents=True, exist_ok=True)
        if mp4.exists():
            raise SystemExit(f"{mp4} exists; refusing to overwrite")
        with imageio.get_writer(str(mp4), fps=args.fps, codec="libx264", quality=None, pixelformat="yuv420p",
                                macro_block_size=16, output_params=["-qp", "0"]) as w:
            for f in to_uint8(frames):
                w.append_data(f)
        results.append({"name": name, "latent": str(path), "latent_sha256": sha256_tensor(lat), "mp4": str(mp4),
                        "frames_sha256": sha(np.ascontiguousarray(frames).tobytes()),
                        "frames_uint8_sha256": sha(np.ascontiguousarray(to_uint8(frames)).tobytes()),
                        "mp4_sha256": sha(mp4.read_bytes()), "decode_s": decode_s})
        del video, latents
        torch.cuda.empty_cache()
    out = {"script": "crova.video.checks.decode_lossless", **code_provenance(), **kernel_selection(),
           "model": args.model, "fps": args.fps,
           "encoder": {"codec": "libx264", "pixelformat": "yuv420p", "output_params": ["-qp", "0"]},
           "results": results, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
           "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "hip": torch.version.hip,
           "cuda": torch.version.cuda, "diffusers": diffusers.__version__}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("git_commit", "git_dirty", "peak_mem_gb")}))


if __name__ == "__main__":
    main()
