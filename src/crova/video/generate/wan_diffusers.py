"""Run Wan 2.2 TI2V-5B (text-to-video) through diffusers from a saved noise file.

Writes the final latent, video.mp4, hashes of every step latent and of the float
and 8-bit frames, and a manifest with versions; --save-full also keeps every step
latent and the float frames (crova.video.outputs). The scheduler's predicted clean latent
(x0 = x_t - sigma_t * v, computed by UniPC itself) is hashed at every step;
--save-predictions keeps it.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import diffusers
import torch
from diffusers import AutoencoderKLWan, WanPipeline

from crova.video.geometry import latent_shape
from crova.video.outputs import save_outputs
from crova.video.provenance import code_provenance, kernel_selection, sha256_tensor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    ap.add_argument("--noise", type=Path, required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative-prompt", default="")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--frames", type=int, default=49, help="4k+1, must match the noise file")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=24, help="playback rate of video.mp4 only; frames are unchanged")
    ap.add_argument("--save-full", action="store_true", help="also keep every step latent and the float frames")
    ap.add_argument("--save-predictions", action="store_true",
                    help="also keep the scheduler's predicted clean latent (x0) at every step")
    ap.add_argument("--offload", choices=["none", "model"], default="none",
                    help="model: keep each whole module on the GPU only while it runs (enable_model_cpu_offload)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    # Fail before loading the model if the size is invalid or the noise does not fit it.
    expected = latent_shape(args.frames, args.height, args.width)
    noise = torch.load(args.noise)
    if tuple(noise.shape) != expected:
        raise ValueError(f"noise shape {tuple(noise.shape)} does not fit {args.frames} frames at "
                         f"{args.height}x{args.width} (needs {expected}); make it with make_noise.py --frames {args.frames}")

    args.out.mkdir(parents=True, exist_ok=False)

    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(args.model, vae=vae, torch_dtype=torch.bfloat16)
    if args.offload == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    # Cross-check the shared geometry against the loaded model's own configuration.
    model_shape = (1, pipe.transformer.config.in_channels,
                   (args.frames - 1) // pipe.vae_scale_factor_temporal + 1,
                   args.height // pipe.vae_scale_factor_spatial, args.width // pipe.vae_scale_factor_spatial)
    if model_shape != expected:
        raise ValueError(f"crova.video.geometry {expected} disagrees with the model {model_shape}")

    timesteps = []
    step_latents = []

    def save_step(pipeline, i, t, kwargs):
        step_latents.append(kwargs["latents"].detach().cpu().clone())
        timesteps.append(float(t))
        return kwargs

    # Record the predicted clean latent UniPC computes once per step (convert_model_output,
    # called only from step()); the wrapper returns the same tensor, so sampling is unchanged.
    x0_preds = []
    x0_sigmas = []
    convert = pipe.scheduler.convert_model_output

    def record_x0(model_output, *a, sample=None, **kw):
        x0 = convert(model_output, *a, sample=sample, **kw)
        x0_preds.append(x0.detach().cpu().clone())
        x0_sigmas.append(float(pipe.scheduler.sigmas[pipe.scheduler.step_index]))
        return x0

    pipe.scheduler.convert_model_output = record_x0

    torch.cuda.synchronize()
    t0 = time.time()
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
        callback_on_step_end=save_step,
        callback_on_step_end_tensor_inputs=["latents"],
    )
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    if len(step_latents) != args.steps:
        raise RuntimeError(f"expected {args.steps} step latents, got {len(step_latents)}")
    outputs = save_outputs(args.out, step_latents, result.frames[0], args.fps, args.save_full,
                           x0_preds=x0_preds, save_predictions=args.save_predictions)
    manifest = {
        "script": "crova.video.generate.wan_diffusers",
        **code_provenance(), **kernel_selection(),
        "model": args.model,
        "noise_file": str(args.noise),
        "noise_sha256": sha256_tensor(noise),
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "height": args.height, "width": args.width, "frames": args.frames,
        "steps": args.steps, "guidance": args.guidance, "offload": args.offload,
        "transformer_dtype": "bfloat16", "vae_dtype": "float32",
        "text_encoder_dtype": str(pipe.text_encoder.dtype),
        "scheduler": type(pipe.scheduler).__name__,
        "timesteps": timesteps,
        "pred_x0_sigmas": x0_sigmas,
        **outputs,
        "elapsed_s": elapsed,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda,
        "diffusers": diffusers.__version__, "python": platform.python_version(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
