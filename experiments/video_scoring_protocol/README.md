# Scoring protocol

Scores used for a downstream decision are computed on one machine from losslessly encoded
videos decoded from each vendor's final latent (`crova.video.checks.decode_lossless`), so the
scorer's own kernels are held fixed. `e25_paired.py` checks the preconditions and compares GRPO
advantage sign flips under this protocol.

Run every script from the repository root; GPU scripts go through `bin/crova-video` (README,
"Video models"), host scripts with `src/` on `PYTHONPATH` or crova installed.
