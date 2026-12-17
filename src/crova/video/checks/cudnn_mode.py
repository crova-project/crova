"""Run a repository script under a chosen cuDNN algorithm selection (NVIDIA counterpart of miopen_mode.py).

PyTorch's default (ADR 0022) leaves torch.backends.cudnn.benchmark off, so cuDNN picks convolution algorithms by
heuristics. --mode benchmark turns it on before the target script runs: cuDNN then times the candidate algorithms
for each new shape and keeps the fastest for the process. The difference between the two runs of the same
noise is NVIDIA's algorithm-selection difference (ADR 0022 consequences, 2026-10-20). The target script records
the setting in its manifest (crova.video.provenance.kernel_selection: cudnn_benchmark, cudnn_version). Because timing
can pick differently in another process, benchmark runs are repeated before their difference is reported.
Never use it for reference runs (the reference is heuristic selection, PyTorch's default).

  bin/crova-video-cuda --gpu 0 --log X diffusers crova.video.checks.cudnn_mode --mode benchmark \
      -- crova.video.generate.wan_diffusers ARGS...
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["heuristic", "benchmark"], required=True)
ap.add_argument("--tf32", choices=["default", "off"], default="default",
                help="off: torch.backends.cudnn.allow_tf32 and cuda.matmul.allow_tf32 False (E27); default leaves PyTorch's")
ap.add_argument("script")
ap.add_argument("args", nargs=argparse.REMAINDER)
a = ap.parse_args()

import torch  # noqa: E402

if not torch.version.cuda:
    raise RuntimeError("cudnn_mode.py is for NVIDIA runs (bin/crova-video-cuda); on AMD use miopen_mode.py")
if torch.backends.cudnn.benchmark:
    raise RuntimeError("cudnn.benchmark is already on before the wrapper set it; the heuristic run would be wrong")
torch.backends.cudnn.benchmark = a.mode == "benchmark"
if a.tf32 == "off":
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

args = a.args[1:] if a.args[:1] == ["--"] else a.args
from crova.video.target import run_target  # noqa: E402

run_target(a.script, args)
