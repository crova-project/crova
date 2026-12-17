#!/usr/bin/env bash
# Build the CUDA images with Singularity on an NVIDIA node, in dependency order:
#
#   containers/build-cuda.sh CUDA_TAG [--force] base diffusers fastvideo
#
# CUDA_TAG is the PyTorch wheel index the node's driver supports (cu126 on driver 570). Same as
# CUDA_TAG=CUDA_TAG tools/build.sh ... (gpu-pool's image builder; settings in containers/run.conf): images land as
# containers/<name>-cuda.sif with .sha256 (recorded by bin/crova-video-cuda) and the package list
# containers/<name>-cuda.frozen.txt (commit it); temporary files in /dev/shm. Nothing is written to /scratch or
# $HOME. Needs third_party/ for fastvideo (containers/fetch_third_party.sh). An existing image is replaced only with
# --force.
set -euo pipefail
[[ $# -ge 2 ]] || { sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[[ "$1" =~ ^cu[0-9]+$ ]] || { echo "error: CUDA_TAG must look like cu126, got '$1'" >&2; exit 1; }
# RUN_VENDOR: these are NVIDIA images, also when built on a login node without a GPU.
CUDA_TAG="$1" RUN_VENDOR=nvidia exec "$(cd "$(dirname "$0")/.." && pwd)/tools/build.sh" "${@:2}"
