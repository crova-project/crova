# NVIDIA reference against AMD

The NVIDIA (A100) side of the comparison. `configs/nvidia-wan5b-ref.yaml` is the reference
campaign at `wan5b-bridge-v2`'s settings with PyTorch defaults; `nvidia-wan5b-pilot.yaml` is its
pilot; `nvidia-wan5b-cudnn.yaml` and `nvidia-wan5b-tf32.yaml` vary cuDNN algorithm selection and
TF32. `nvidia-wan5b-fastvideo-offload.yaml` is the reference for the two FastVideo conditions and
`nvidia-wan5b-fastvideo-repeat.yaml` its repeat check. `crova.video.analyze.crossvendor` computes the reproducibility, distance and selection
families between two sets of runs; `e30_outcome.py` adds the generation and outcome families
(VideoReward and VBench). Runs made on one cluster are checked on the other with
`crova.video.analyze.verify_runs` after copying.

Run every script from the repository root; GPU scripts go through `bin/crova-video` (README,
"Video models"), host scripts with `src/` on `PYTHONPATH` or crova installed.
