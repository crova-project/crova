"""Wan 2.2 TI2V-5B patch embedding (Conv3d, kernel = stride = (1, 2, 2)) on a saved noise latent (E03).

Runs the transformer's patch embedding on the GPU exactly as at denoising step 0 (BF16 input and weights),
and compares it with an exact reference: the same non-overlapping convolution as a float64 matrix product on
the CPU, rounded to BF16. Run once per MIOpen find mode (crova.video.checks.miopen_mode) and compare the hashes.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from diffusers import WanTransformer3DModel
from huggingface_hub import snapshot_download

from crova.video.provenance import code_provenance, kernel_selection


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8 if t.dtype != torch.bfloat16 else torch.int16)
                          .cpu().numpy().tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    ap.add_argument("--noise", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    # A loose model class with subfolder= queries the hub even offline; load from the cached snapshot instead.
    local = snapshot_download(args.model, local_files_only=True)
    tr = WanTransformer3DModel.from_pretrained(local, subfolder="transformer", torch_dtype=torch.bfloat16)
    conv = tr.patch_embedding.to("cuda")
    x = torch.load(args.noise).to(torch.bfloat16)  # pipeline: latents.to(transformer_dtype)
    outs, times = [], []
    with torch.no_grad():
        for _ in range(args.repeats):
            torch.cuda.synchronize(); t0 = time.time()
            y = conv(x.to("cuda"))
            torch.cuda.synchronize(); times.append(time.time() - t0)
            outs.append(y.cpu())

        # Exact reference: kernel == stride, so each output is a dot product over one (1, 2, 2) patch.
        w = conv.weight.detach().cpu().double()           # [O, C, 1, 2, 2]
        b = conv.bias.detach().cpu().double()
        B, C, T, H, W = x.shape
        p = x.double().reshape(B, C, T, H // 2, 2, W // 2, 2).permute(0, 2, 3, 5, 1, 4, 6)  # B T h w C 2 2
        ref = (p.reshape(B, T, H // 2, W // 2, C * 4) @ w.reshape(w.shape[0], -1).T + b)
        ref = ref.permute(0, 4, 1, 2, 3).contiguous()     # B O T h w
    ref_bf16 = ref.to(torch.bfloat16)
    y = outs[0]
    err = (y.double() - ref).abs()
    result = {
        "script": "experiments/video_algorithm_choice/patch_embed_conv.py", **code_provenance(), **kernel_selection(),
        "noise": str(args.noise), "input_shape": list(x.shape), "output_shape": list(y.shape),
        "repeats_identical": all(torch.equal(o.view(torch.int16), y.view(torch.int16)) for o in outs),
        "output_sha256": sha(y), "reference_bf16_sha256": sha(ref_bf16),
        "equal_to_rounded_reference_frac": (y.view(torch.int16) == ref_bf16.view(torch.int16)).float().mean().item(),
        "max_abs_err_vs_fp64": err.max().item(), "mean_abs_err_vs_fp64": err.mean().item(),
        "rounded_reference_mean_abs_err_vs_fp64": (ref_bf16.double() - ref).abs().mean().item(),
        "conv_s": times, "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(y, args.out / "patch_embed_out.pt")
    (args.out / "manifest.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
