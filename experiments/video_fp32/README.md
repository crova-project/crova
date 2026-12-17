# FP32 in the denoiser and the scorer

Does computing the patch embedding, the denoiser or the scorer in FP32 shrink the difference,
or does the denoising loop amplify any small difference regardless? `perturb_noise.py` and
`cast_diff_noise.py` make starting noises with a controlled difference; `patch_and_steps.py`,
`e14_summary.py` and `e16_summary.py` compare step latents; `score_fp32.py` runs VideoReward with
the whole reward model in FP32, and `e17_scores.py`, `e19_paired.py` and `e19_control.py` compare
it with the BF16 scorer.

Run every script from the repository root; GPU scripts go through `bin/crova-video` (README,
"Video models"), host scripts with `src/` on `PYTHONPATH` or crova installed.
