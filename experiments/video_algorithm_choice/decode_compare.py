"""Decode a saved Wan latent as crova.video.generate.decode_latent does, and compare in memory (experiments/E18).

  bin/crova-video --gpu N --log X diffusers crova.video.checks.miopen_mode --mode FAST [--env K=V] -- \
    experiments/video_algorithm_choice/decode_compare.py --latent L.pt --ref NAME=frames.npy ... [--ref-mp4 NAME=video.mp4 ...] \
    [--expect-frames-sha NAME=SHA ...] [--reserve-gb G] --out X.json

Same VAE loading, un-normalisation, decode and postprocessing as decode_latent.py, but no frames are saved. For each
--ref: max abs difference, fraction of 8-bit values (export_to_video's truncation) differing, mean abs, equality. The
frames are also encoded as a run does (export_to_video, 24 fps) to a temporary file whose SHA-256 is compared with each
--ref-mp4; the temporary file is removed. --expect-frames-sha compares the float frames' hash (as runs record it in
their manifest) with a run's recorded value. The input latent's hash is recorded. --reserve-gb holds GPU memory during the
decode as decode_latent.py does. Writes X.json only.
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLWan
from diffusers.utils import export_to_video
from diffusers.video_processor import VideoProcessor

from crova.video.outputs import to_uint8
from crova.video.provenance import code_provenance, kernel_selection, sha256_tensor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    ap.add_argument("--latent", type=Path, required=True)
    ap.add_argument("--ref", action="append", default=[], metavar="NAME=FRAMES.npy")
    ap.add_argument("--ref-mp4", action="append", default=[], metavar="NAME=VIDEO.mp4")
    ap.add_argument("--expect-frames-sha", action="append", default=[], metavar="NAME=SHA256")
    ap.add_argument("--reserve-gb", type=float, default=0.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32).to("cuda")
    raw = torch.load(args.latent)
    latent_sha = sha256_tensor(raw)
    latents = raw.to("cuda", vae.dtype)
    mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
    latents = latents / inv_std + mean
    reserve = torch.empty(int(args.reserve_gb * 1e9), dtype=torch.uint8, device="cuda") if args.reserve_gb else None
    with torch.no_grad():
        video = vae.decode(latents, return_dict=False)[0]
    frames = VideoProcessor(vae_scale_factor=16).postprocess_video(video, output_type="np")[0]
    u8 = to_uint8(frames)
    res = {"script": "experiments/video_algorithm_choice/decode_compare.py", **code_provenance(), **kernel_selection(), "latent": str(args.latent),
           "latent_sha256": latent_sha, "reserve_gb": args.reserve_gb, "reserved_bytes": 0 if reserve is None else reserve.numel(),
           "frames_sha256": hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest(), "refs": {}, "mp4": {}, "expected_frames": {}}
    for name, _, want in (r.partition("=") for r in args.expect_frames_sha):
        res["expected_frames"][name] = {"sha256": want, "equal": want == res["frames_sha256"]}
    for name, _, path in (r.partition("=") for r in args.ref):
        ref = np.load(path)
        if ref.shape != frames.shape:
            raise SystemExit(f"{name}: shape {ref.shape} vs {frames.shape}")
        d = np.abs(frames.astype(np.float64) - ref.astype(np.float64))
        res["refs"][name] = {"path": path, "equal": bool((frames == ref).all()), "max_abs": float(d.max()),
                             "mean_abs": float(d.mean()), "uint8_differ_frac": float((u8 != to_uint8(ref)).mean()),
                             "uint8_max_levels": int(np.abs(u8.astype(np.int16) - to_uint8(ref).astype(np.int16)).max())}
    with tempfile.TemporaryDirectory() as tmp:
        mp4 = Path(tmp) / "video.mp4"
        export_to_video(list(frames), str(mp4), fps=24)
        sha = hashlib.sha256(mp4.read_bytes()).hexdigest()
    res["mp4_sha256"] = sha
    for name, _, path in (r.partition("=") for r in args.ref_mp4):
        res["mp4"][name] = {"path": path, "bytes_equal": hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("latent_sha256", "refs", "mp4", "expected_frames")}, indent=2))


if __name__ == "__main__":
    main()
