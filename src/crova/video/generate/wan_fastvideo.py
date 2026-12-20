"""Run Wan 2.2 TI2V-5B (text-to-video) through FastVideo from a saved noise file.

Mirrors run_wan_diffusers.py: writes the same outputs through crova.video.outputs (final
latent, video.mp4, hashes of every step latent and of the float and 8-bit frames;
--save-full also keeps every step latent and the float frames) and a manifest. All sampling
settings are passed explicitly so FastVideo's preset defaults (resolution,
steps, negative prompt) do not apply silently. The scheduler's predicted clean latent (x0) is
hashed at every step inside FastVideo's worker (crova.video.fastvideo_hooks); --save-predictions keeps it.
Setup/inspection script.
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import torch

from crova.video.fastvideo_hooks import cap_memory, collect_memory, collect_x0, install_x0
from crova.video.geometry import latent_shape
from crova.video.outputs import save_outputs
from crova.video.provenance import code_provenance, kernel_selection, sha256_tensor


def diffusers_matched_sigmas(model: str, steps: int, shift: float):
    """Sigmas that make FastVideo's scheduler reproduce diffusers' schedule exactly.

    FastVideo re-applies the flow shift to custom sigmas, so pass the inverse-shifted
    diffusers sigmas, then verify sigmas and integer timesteps match bit for bit.
    """
    import numpy as np
    from diffusers import UniPCMultistepScheduler
    from fastvideo.models.schedulers.scheduling_flow_unipc_multistep import FlowUniPCMultistepScheduler

    ref = UniPCMultistepScheduler.from_pretrained(model, subfolder="scheduler")
    ref.set_timesteps(steps)
    target = ref.sigmas[:-1].double().numpy()
    inv = target / (shift - (shift - 1) * target)

    check = FlowUniPCMultistepScheduler(shift=shift)
    check.set_timesteps(sigmas=np.array(inv))
    if not (torch.equal(check.sigmas.float(), ref.sigmas.float())
            and torch.equal(check.timesteps.cpu(), ref.timesteps.cpu().to(torch.int64))):
        raise RuntimeError("could not reproduce diffusers' schedule exactly in FastVideo's scheduler")
    # FastVideo's API requires a list; its FlowUniPC scheduler needs
    # patches/fastvideo-0001-custom-sigmas-list.diff to accept one.
    return inv.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    ap.add_argument("--noise", type=Path, required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative-prompt", default="")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--frames", type=int, default=49)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--text-encoder-precision", choices=["fp32", "bf16"], required=True)
    ap.add_argument("--vae-decode-precision", choices=["fp32", "bf16"], required=True)
    ap.add_argument("--text-encoder-cpu-offload", action="store_true",
                    help="keep the text encoder's weights on the CPU (FastVideo's text_encoder_cpu_offload), for "
                         "GPUs too small to hold it next to the transformer")
    ap.add_argument("--worker-memory-gib", type=float,
                    help="cap the worker's PyTorch memory, cache included, so that this process can still convert the "
                         "frames on the same GPU; default: no cap")
    ap.add_argument("--schedule", choices=["shipped", "diffusers"], required=True,
                    help="shipped: FastVideo's Wan-official UniPC schedule; diffusers: force diffusers' sigmas exactly")
    ap.add_argument("--flow-shift", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=24, help="playback rate of video.mp4 only; frames are unchanged")
    ap.add_argument("--save-full", action="store_true", help="also keep every step latent and the float frames")
    ap.add_argument("--save-predictions", action="store_true",
                    help="also keep the scheduler's predicted clean latent (x0) at every step")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    # Fail before loading the model if the size is invalid or the noise does not fit it.
    expected = latent_shape(args.frames, args.height, args.width)
    if tuple(torch.load(args.noise).shape) != expected:
        raise ValueError(f"noise does not fit {args.frames} frames at {args.height}x{args.width} (needs {expected}); "
                         f"make it with make_noise.py --frames {args.frames}")

    if os.environ.get("FASTVIDEO_ATTENTION_BACKEND") != "TORCH_SDPA":
        raise SystemExit("set FASTVIDEO_ATTENTION_BACKEND=TORCH_SDPA explicitly (FastVideo otherwise picks silently)")

    import fastvideo
    from fastvideo import VideoGenerator

    args.out.mkdir(parents=True, exist_ok=False)
    generator = VideoGenerator.from_pretrained(
        args.model,
        num_gpus=1,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=args.text_encoder_cpu_offload,
        pin_cpu_memory=False,
        text_encoder_precisions=(args.text_encoder_precision, ),
        vae_decode_precision=args.vae_decode_precision,
    )

    generator.executor.collective_rpc(install_x0)
    if args.worker_memory_gib is not None:
        generator.executor.collective_rpc(cap_memory, args=(args.worker_memory_gib, ))

    sigmas = None
    if args.schedule == "diffusers":
        sigmas = diffusers_matched_sigmas(args.model, args.steps, args.flow_shift)

    noise = torch.load(args.noise)
    t0 = time.time()
    result = generator.generate_video(
        args.prompt,
        negative_prompt=args.negative_prompt,
        height=args.height,
        width=args.width,
        num_frames=args.frames,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        latents=noise.clone(),
        sigmas=sigmas,
        return_trajectory_latents=True,
        return_frames=True,
        save_video=False,
    )
    elapsed = time.time() - t0
    worker_memory = generator.executor.collective_rpc(collect_memory)[0]
    recorded = generator.executor.collective_rpc(collect_x0)
    if len(recorded) != 1:
        raise RuntimeError(f"expected one worker's x0 record, got {len(recorded)}")
    x0_preds, x0_sigmas = recorded[0]["x0"], recorded[0]["sigmas"]

    traj = result["trajectory"]  # [B, steps, C, T, H, W]
    if traj is None or traj.shape[1] != args.steps:
        raise RuntimeError(f"unexpected trajectory: {None if traj is None else tuple(traj.shape)}")
    step_latents = [traj[:, i].cpu().contiguous().clone() for i in range(traj.shape[1])]

    samples = result["samples"]  # [B, C, T, H, W] in [0, 1]
    frames = samples[0].permute(1, 2, 3, 0).float().cpu().numpy()
    outputs = save_outputs(args.out, step_latents, frames, args.fps, args.save_full,
                           x0_preds=x0_preds, save_predictions=args.save_predictions)

    manifest = {
        "script": "crova.video.generate.wan_fastvideo",
        **code_provenance(), **kernel_selection(),
        "model": args.model,
        "noise_file": str(args.noise),
        "noise_sha256": sha256_tensor(noise),
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "height": args.height, "width": args.width, "frames": args.frames,
        "steps": args.steps, "guidance": args.guidance,
        "dit_precision": "bf16",
        "text_encoder_precision": args.text_encoder_precision,
        "vae_decode_precision": args.vae_decode_precision,
        "text_encoder_cpu_offload": args.text_encoder_cpu_offload,
        "worker_memory_cap_gib": args.worker_memory_gib,
        "attention_backend": os.environ["FASTVIDEO_ATTENTION_BACKEND"],
        "schedule": args.schedule, "flow_shift": args.flow_shift,
        "custom_sigmas": None if sigmas is None else [float(x) for x in sigmas],
        "trajectory_dtype": str(traj.dtype),
        "timesteps": [float(t) for t in result["trajectory_timesteps"].flatten()],
        "pred_x0_sigmas": x0_sigmas,
        "samples_shape": list(samples.shape), "samples_dtype": str(samples.dtype),
        **outputs,
        "elapsed_s": elapsed,
        **worker_memory,  # the worker holds the models; this process only converts the frames
        "torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda,
        "fastvideo": getattr(fastvideo, "__version__", "unknown"),
        "fastvideo_commit": (Path(fastvideo.__file__).parents[1] / ".upstream_commit").read_text().strip(),
        "python": platform.python_version(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    generator.shutdown()


if __name__ == "__main__":
    main()
