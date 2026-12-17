"""Decode a saved Wan latent with the VAE only, the same way WanPipeline does.

Used to finish runs whose decode failed and to decode one vendor's latent on
another vendor (separating VAE mismatch from denoiser mismatch).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import diffusers
import numpy as np
import torch
from diffusers import AutoencoderKLWan
from diffusers.video_processor import VideoProcessor

from crova.video.provenance import code_provenance, kernel_selection


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    ap.add_argument("--latent", type=Path, required=True, help="final step latent (.pt)")
    ap.add_argument("--out", type=Path, required=True, help="directory to write frames.npy and decode_manifest.json")
    ap.add_argument("--reserve-gb", type=float, default=0.0,
                    help="hold this much GPU memory during the decode (e.g. the other modules' weights)")
    args = ap.parse_args()

    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32).to("cuda")
    latents = torch.load(args.latent).to("cuda", vae.dtype)

    # Same un-normalization as WanPipeline.__call__ before vae.decode.
    mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
    latents = latents / inv_std + mean
    reserve = torch.empty(int(args.reserve_gb * 1e9), dtype=torch.uint8, device="cuda") if args.reserve_gb else None

    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        video = vae.decode(latents, return_dict=False)[0]
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    frames = VideoProcessor(vae_scale_factor=16).postprocess_video(video, output_type="np")[0]
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "frames.npy", frames)
    manifest = {
        "script": "decode_latent.py", **code_provenance(), **kernel_selection(), "model": args.model, "latent": str(args.latent),
        "reserve_gb": args.reserve_gb, "reserved_bytes": 0 if reserve is None else reserve.numel(),
        "frames_sha256": hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest(),
        "decode_s": elapsed, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "hip": torch.version.hip, "cuda": torch.version.cuda, "diffusers": diffusers.__version__,
    }
    (args.out / "decode_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
