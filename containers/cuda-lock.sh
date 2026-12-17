#!/usr/bin/env bash
# Derive a CUDA lock file from an AMD lock file, changing only what is ROCm-specific:
#
#   containers/cuda-lock.sh CUDA_TAG IN.lock.txt OUT.txt
#
#   - "+rocmX.Y" local versions become "+CUDA_TAG" (e.g. torch==2.12.0+cu128), so the
#     CUDA build is pinned explicitly and PyPI's default build cannot be picked instead;
#   - triton-rocm==V becomes triton==V;
#   - amdsmi (AMD-only) and editable "-e" lines (installed separately) are removed.
# Any other line is copied unchanged. Prints the lines it changed.
set -euo pipefail
[[ $# -eq 3 ]] || { sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[[ "$1" =~ ^cu[0-9]+$ ]] || { echo "error: CUDA_TAG must look like cu128, got '$1'" >&2; exit 1; }
sed -E -e "s/\+rocm[0-9.]+$/+$1/" -e 's/^triton-rocm==/triton==/' -e '/^amdsmi==/d' -e '/^-e /d' "$2" > "$3"
diff "$2" "$3" || true
