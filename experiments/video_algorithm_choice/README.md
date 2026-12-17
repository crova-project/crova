# Convolution algorithm choice on AMD

MIOpen chooses convolution algorithms either by timing them (and caching the winner in a
per-user database) or by a fixed rule. With timing, the VAE decoder's frames depend on which
algorithms an earlier run on the node happened to cache. These scripts measure that effect:
where it enters (`patch_embed_conv.py`, `decode_compare.py`), how large it is against the spread
between seeds (`crova.video.analyze.divergence`, `crova.video.analyze.lpips_videos`), and whether it changes
scores and the selection of the best video in a group (`scorer_mode.py`, `selection_groups.py`,
`e12_scores.py`, `e15_scores.py`, `e18_summary.py`, `e26_vbench.py`). `encode_frames.py` re-encodes
saved frames exactly as a run does.

Wrappers in `crova.video.checks` (`miopen_mode`, `cudnn_mode`) run any target under another
selection mode for these comparisons; regular runs never use them.

Run every script from the repository root; GPU scripts go through `bin/crova-video` (README,
"Video models"), host scripts with `src/` on `PYTHONPATH` or crova installed.
