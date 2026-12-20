# Two stacks and the bridge between them

Wan 2.2 TI2V-5B runs through two stacks: `diffusers` (the reference stack) and FastVideo (an
accelerated stack). FastVideo differs from `diffusers` in its timesteps and in the precision of
the text encoder and the VAE decoder, so a difference between the two stacks mixes these choices
with kernel differences. The bridge conditions separate them:

| condition | stack | timesteps | text encoder | VAE decode |
|---|---|---|---|---|
| `diffusers-bf16` | diffusers | diffusers | BF16 | FP32 |
| `fastvideo-controlled` | FastVideo | diffusers' | BF16 | FP32 |
| `fastvideo-shipped` | FastVideo | FastVideo's own | FP32 | BF16 |

`configs/wan5b-bridge-v1.yaml` ran before convolution algorithms were chosen by rule on AMD;
`wan5b-bridge-v2.yaml` is the same campaign under the rule and is the AMD side used elsewhere.
`configs/wan5b-fastvideo-offload.yaml` checks that keeping the text encoder on the CPU leaves FastVideo's output
unchanged, and `wan5b-fastvideo-offload-cap.yaml` the same with the worker's memory capped for a 40 GB GPU.
48 VBench prompts x 4 seeds; seed 1001 keeps every step latent and the float frames.

Run every script from the repository root; GPU scripts go through `bin/crova-video` (README,
"Video models"), host scripts with `src/` on `PYTHONPATH` or crova installed.
