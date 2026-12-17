"""What a generation run writes to disk, shared by the diffusers and FastVideo scripts.

Every run writes the final latent, video.mp4, and hashes of every step latent, of the
float decoder frames, and of the 8-bit frames handed to the video encoder. A full run
(--save-full) also keeps every step latent and the float frames; a light run keeps
only their hashes, so bit equality stays checkable for every run at a fraction of
the disk. When the script records the scheduler's predicted clean latent (x0) at
every step, its hashes are written too, and --save-predictions keeps the tensors.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch
from diffusers.utils import export_to_video

from crova.video.provenance import sha256_tensor


def to_uint8(frames: np.ndarray) -> np.ndarray:
    """The 8-bit frames diffusers' export_to_video encodes (it truncates frame * 255)."""
    return (frames * 255).astype(np.uint8)


def save_outputs(out: Path, step_latents: list[torch.Tensor], frames: np.ndarray, fps: int,
                 full: bool, x0_preds: list[torch.Tensor] | None = None,
                 save_predictions: bool = False) -> dict:
    """Write a run's outputs and return the manifest fields describing them.

    step_latents: the latent after every denoising step, on the CPU.
    frames: float decoder output, T x H x W x C in [0, 1].
    x0_preds: the scheduler's predicted clean latent at every step, on the CPU, or None.
    """
    if save_predictions and x0_preds is None:
        raise ValueError("save_predictions needs x0_preds")
    if x0_preds is not None and len(x0_preds) != len(step_latents):
        raise ValueError(f"{len(x0_preds)} x0 predictions for {len(step_latents)} steps")
    if frames.dtype != np.float32:
        raise ValueError(f"expected float32 frames, got {frames.dtype}")
    step_hashes = [sha256_tensor(t) for t in step_latents]
    torch.save(step_latents[-1].contiguous().clone(), out / "final_latent.pt")
    if full:
        steps_dir = out / "step_latents"
        steps_dir.mkdir()
        for i, t in enumerate(step_latents):
            torch.save(t.contiguous().clone(), steps_dir / f"step_{i:03d}.pt")
        np.save(out / "frames.npy", frames)
    if save_predictions:
        pred_dir = out / "pred_x0"
        pred_dir.mkdir()
        for i, t in enumerate(x0_preds):
            torch.save(t.contiguous().clone(), pred_dir / f"step_{i:03d}.pt")
    export_to_video(list(frames), str(out / "video.mp4"), fps=fps)
    fields = {
        "saved": "full" if full else "light",
        "fps": fps,
        "step_latent_sha256": step_hashes,
        "final_latent_sha256": step_hashes[-1],
        "frames_sha256": hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest(),
        "frames_uint8_sha256": hashlib.sha256(np.ascontiguousarray(to_uint8(frames)).tobytes()).hexdigest(),
    }
    if x0_preds is not None:
        fields["pred_x0_sha256"] = [sha256_tensor(t) for t in x0_preds]
        fields["pred_x0_dtype"] = str(x0_preds[0].dtype)
        fields["pred_x0_saved"] = save_predictions
    return fields
