#!/usr/bin/env bash
# Build one or more AMD images on the GPU node, in dependency order:
#
#   containers/build.sh [--force] base diffusers fastvideo scorer
#
# Same as tools/build.sh (gpu-pool's image builder; settings in containers/run.conf). Every image except base is
# built from base.sif, so rebuilding base means rebuilding the others too. Needs third_party/
# (containers/fetch_third_party.sh). An existing image is replaced only with --force.
set -euo pipefail
[[ $# -ge 1 ]] || { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
exec "$(cd "$(dirname "$0")/.." && pwd)/tools/build.sh" "$@"
