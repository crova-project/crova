# Predicted clean latents and the learning signal

The scheduler's predicted clean latent (x0) at every step is the quantity a reward model or an
RL trainer reads mid-trajectory. `configs/wan5b-x0-amd.yaml` keeps it for every run;
`e22_x0_calibration.py` compares x0 distances under the algorithm-selection pair with distances
between seeds, per step and pooling scale; `e23_logprob.py` computes one-step velocity errors and
Flow-GRPO importance ratios (the SDE step as in verl's port) under the same pair.

Run every script from the repository root; GPU scripts go through `bin/crova-video` (README,
"Video models"), host scripts with `src/` on `PYTHONPATH` or crova installed.
