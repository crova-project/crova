"""Run Cosmos-Predict2.5-2B (text-to-world) through diffusers from a saved noise file.

Mirrors run_wan_diffusers.py (same outputs through crova.video.outputs: final latent, video.mp4, hashes of every step latent,
of the scheduler's predicted clean latent x0, and of the float and 8-bit frames; --save-full / --save-predictions keep
the tensors). The guardrail follows option (a) of docs/notes/2026-10-19-cosmos-guardrail.md: the pipeline's
CosmosSafetyChecker runs its prompt check before sampling (and stops the run on an unsafe prompt), the pipeline returns
the final latent (output_type="latent"), and the frames come from our own decode, which repeats the pipeline's decode
(un-normalisation, vae.decode, _match_num_frames, VideoProcessor) without the video guardrail (8-bit rounding and face
pixelation by a second network). Setup/inspection script.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import diffusers
import torch
from diffusers import Cosmos2_5_PredictBasePipeline

from crova.video.outputs import save_outputs
from crova.video.provenance import code_provenance, kernel_selection, sha256_tensor

LATENT_CHANNELS = 16
TEMPORAL_STRIDE = 4
SPATIAL_STRIDE = 8


def cosmos_latent_shape(frames: int, height: int, width: int) -> tuple[int, ...]:
    if (frames - 1) % TEMPORAL_STRIDE != 0:
        raise ValueError(f"--frames must be 4k+1, got {frames}")
    if height % (SPATIAL_STRIDE * 2) or width % (SPATIAL_STRIDE * 2):
        raise ValueError(f"--height and --width must be multiples of {SPATIAL_STRIDE * 2}")
    return (1, LATENT_CHANNELS, (frames - 1) // TEMPORAL_STRIDE + 1, height // SPATIAL_STRIDE, width // SPATIAL_STRIDE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nvidia/Cosmos-Predict2.5-2B")
    ap.add_argument("--revision", default="0d37c7498f54cee3c599d438d895a0a4a8608064",
                    help="diffusers/base/post-trained at download time (2026-10-15)")
    ap.add_argument("--noise", type=Path, required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative-prompt", default=None, help="default: the pipeline's DEFAULT_NEGATIVE_PROMPT")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=16, help="playback rate of video.mp4 only")
    ap.add_argument("--save-full", action="store_true")
    ap.add_argument("--save-predictions", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    expected = cosmos_latent_shape(args.frames, args.height, args.width)
    noise = torch.load(args.noise)
    if tuple(noise.shape) != expected:
        raise ValueError(f"noise shape {tuple(noise.shape)} does not fit {args.frames} frames at "
                         f"{args.height}x{args.width} (needs {expected}); make it with make_noise.py --shape")
    args.out.mkdir(parents=True, exist_ok=False)

    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(args.model, revision=args.revision, torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    if type(pipe.safety_checker).__name__ != "CosmosSafetyChecker":
        raise RuntimeError(f"expected the pipeline's CosmosSafetyChecker, got {type(pipe.safety_checker).__name__}")
    model_shape = (1, pipe.transformer.config.in_channels - 1,
                   (args.frames - 1) // pipe.vae_scale_factor_temporal + 1,
                   args.height // pipe.vae_scale_factor_spatial, args.width // pipe.vae_scale_factor_spatial)
    if model_shape != expected:
        raise ValueError(f"geometry {expected} disagrees with the model {model_shape}")

    timesteps, step_latents = [], []

    def save_step(pipeline, i, t, kwargs):
        step_latents.append(kwargs["latents"].detach().cpu().clone())
        timesteps.append(float(t))
        return kwargs

    x0_preds, x0_sigmas = [], []
    convert = pipe.scheduler.convert_model_output

    def record_x0(model_output, *a, sample=None, **kw):
        x0 = convert(model_output, *a, sample=sample, **kw)
        x0_preds.append(x0.detach().cpu().clone())
        x0_sigmas.append(float(pipe.scheduler.sigmas[pipe.scheduler.step_index]))
        return x0

    pipe.scheduler.convert_model_output = record_x0

    torch.cuda.synchronize()
    t0 = time.time()
    latents = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        height=args.height, width=args.width, num_frames=args.frames,
        num_inference_steps=args.steps, guidance_scale=args.guidance,
        latents=noise.to("cuda"),
        output_type="latent",
        callback_on_step_end=save_step, callback_on_step_end_tensor_inputs=["latents"],
    ).frames
    torch.cuda.synchronize()
    sample_s = time.time() - t0

    # Our decode: the pipeline's decode block without the video guardrail.
    t1 = time.time()
    with torch.no_grad():
        mean = pipe.latents_mean.to(latents.device, latents.dtype)
        std = pipe.latents_std.to(latents.device, latents.dtype)
        video = pipe.vae.decode((latents / std + mean).to(pipe.vae.dtype), return_dict=False)[0]
        video = pipe._match_num_frames(video, args.frames)
        frames = pipe.video_processor.postprocess_video(video, output_type="np")[0]
    torch.cuda.synchronize()
    decode_s = time.time() - t1

    if len(step_latents) != args.steps:
        raise RuntimeError(f"expected {args.steps} step latents, got {len(step_latents)}")
    if not torch.equal(step_latents[-1], latents.detach().cpu()):
        raise RuntimeError("the returned latent is not the last step latent")
    outputs = save_outputs(args.out, step_latents, frames.astype("float32"), args.fps, args.save_full,
                           x0_preds=x0_preds, save_predictions=args.save_predictions)
    manifest = {
        "script": "crova.video.generate.cosmos_diffusers",
        **code_provenance(), **kernel_selection(),
        "model": args.model, "revision": args.revision,
        "noise_file": str(args.noise), "noise_sha256": sha256_tensor(noise),
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt, "negative_prompt_default": args.negative_prompt is None,
        "height": args.height, "width": args.width, "frames": args.frames,
        "steps": args.steps, "guidance": args.guidance,
        "dtypes": {k: str(getattr(pipe, k).dtype) for k in ("transformer", "vae", "text_encoder")},
        "guardrail": "prompt check in pipeline; video check skipped (output_type=latent, own decode)",
        "scheduler": type(pipe.scheduler).__name__,
        "timesteps": timesteps, "pred_x0_sigmas": x0_sigmas,
        **outputs,
        "sample_s": sample_s, "decode_s": decode_s,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda,
        "diffusers": diffusers.__version__, "python": platform.python_version(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("git_commit", "git_dirty", "sample_s", "decode_s", "peak_mem_gb")}))


if __name__ == "__main__":
    main()
