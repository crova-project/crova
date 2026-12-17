"""Peak GPU memory per phase of a Wan 2.2 TI2V-5B diffusers run (setup check).

Runs the same pipeline as crova.video.generate.wan_diffusers and records, for the
text encoder, the transformer, and the VAE decode, the peak memory allocated and
reserved while that phase runs, plus the resident memory before it starts (weights
and anything left from earlier phases). The hooks only read memory counters, so the
arithmetic is unchanged; the output hashes are written to compare against a plain run.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanPipeline

from crova.video.outputs import to_uint8
from crova.video.provenance import code_provenance, sha256_tensor

GB = 1e9


class PhaseMemory:
    """Peak allocated/reserved memory over every call of each named phase."""

    def __init__(self):
        self.phases = {}

    def start(self, name):
        torch.cuda.synchronize()
        p = self.phases.setdefault(name, {"calls": 0, "resident_before_gb": [], "peak_allocated_gb": 0.0,
                                          "peak_reserved_gb": 0.0})
        p["resident_before_gb"].append(torch.cuda.memory_allocated() / GB)
        torch.cuda.reset_peak_memory_stats()

    def stop(self, name):
        torch.cuda.synchronize()
        p = self.phases[name]
        p["calls"] += 1
        p["peak_allocated_gb"] = max(p["peak_allocated_gb"], torch.cuda.max_memory_allocated() / GB)
        p["peak_reserved_gb"] = max(p["peak_reserved_gb"], torch.cuda.max_memory_reserved() / GB)

    def summary(self):
        out = {}
        for name, p in self.phases.items():
            before = p["resident_before_gb"]
            out[name] = {"calls": p["calls"], "resident_before_gb_min": min(before),
                         "resident_before_gb_max": max(before),
                         "peak_allocated_gb": p["peak_allocated_gb"], "peak_reserved_gb": p["peak_reserved_gb"]}
        return out


def watch_module(module, name, mem):
    module.register_forward_pre_hook(lambda *_: mem.start(name))
    module.register_forward_hook(lambda *_: mem.stop(name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    ap.add_argument("--noise", type=Path, required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative-prompt", default="")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--frames", type=int, default=121)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--out", type=Path, required=True, help="JSON file for the memory report")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose another path")

    noise = torch.load(args.noise)
    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(args.model, vae=vae, torch_dtype=torch.bfloat16).to("cuda")
    torch.cuda.synchronize()
    weights_gb = {name: sum(p.numel() * p.element_size() for p in getattr(pipe, name).parameters()) / GB
                  for name in ("text_encoder", "transformer", "vae")}
    resident_after_load_gb = torch.cuda.memory_allocated() / GB

    mem = PhaseMemory()
    watch_module(pipe.text_encoder, "text_encoder", mem)
    watch_module(pipe.transformer, "transformer", mem)
    decode = pipe.vae.decode

    def watched_decode(*a, **kw):
        mem.start("vae_decode")
        out = decode(*a, **kw)
        mem.stop("vae_decode")
        return out

    pipe.vae.decode = watched_decode

    final = {}

    def keep_last(pipeline, i, t, kwargs):
        final["latent"] = kwargs["latents"].detach().cpu().clone()
        return kwargs

    torch.cuda.reset_peak_memory_stats()
    result = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        height=args.height,
        width=args.width,
        num_frames=args.frames,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        latents=noise.to("cuda"),
        output_type="np",
        callback_on_step_end=keep_last,
        callback_on_step_end_tensor_inputs=["latents"],
    )
    frames = result.frames[0]
    report = {
        "script": "crova.video.checks.memory_phases",
        **code_provenance(),
        "model": args.model, "noise_file": str(args.noise), "noise_sha256": sha256_tensor(noise),
        "prompt": args.prompt, "negative_prompt": args.negative_prompt,
        "height": args.height, "width": args.width, "frames": args.frames,
        "steps": args.steps, "guidance": args.guidance,
        "weights_gb": weights_gb,
        "resident_after_load_gb": resident_after_load_gb,
        "phases": mem.summary(),
        "final_latent_sha256": sha256_tensor(final["latent"]),
        "frames_sha256": hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest(),
        "frames_uint8_sha256": hashlib.sha256(np.ascontiguousarray(to_uint8(frames)).tobytes()).hexdigest(),
        "device": torch.cuda.get_device_name(0),
        "device_total_gb": torch.cuda.get_device_properties(0).total_memory / GB,
        "torch": torch.__version__,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
