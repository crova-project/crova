#!/usr/bin/env bash
# Fetch LPIPS (ADR 0010's perceptual measure) at a pinned commit, with the torchvision AlexNet backbone weights it
# loads, into third_party/ (experiments/E08). Separate from fetch_third_party.sh so that script stays as it was.
# Run on a machine with network access (cluster: export https_proxy first).
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
LP=3767a70e437c4020decf5888a83f438d2726a10f   # richzhang/PerceptualSimilarity tag v0.1.4 (pip lpips 0.1.4)
dest=third_party/PerceptualSimilarity
if [[ -f $dest/.upstream_commit && "$(cat $dest/.upstream_commit)" == "$LP" ]]; then
  echo "PerceptualSimilarity: already at $LP"
else
  [[ -e $dest ]] && { echo "error: $dest exists at another commit; move it away first" >&2; exit 1; }
  mkdir -p "$dest"
  curl -sSfL --max-time 600 ${https_proxy:+-x "$https_proxy"} -o "$dest.tar.gz" "https://codeload.github.com/richzhang/PerceptualSimilarity/tar.gz/$LP"
  tar -xzf "$dest.tar.gz" -C "$dest" --strip-components=1 && rm "$dest.tar.gz"
  echo "$LP" > "$dest/.upstream_commit"; echo "PerceptualSimilarity: fetched $LP"
fi
# torchvision's AlexNet ImageNet weights; the file name carries the first 8 hex digits of its SHA-256.
w=third_party/torch_hub/checkpoints/alexnet-owt-7be5be79.pth
if [[ ! -f $w ]]; then
  mkdir -p "$(dirname $w)"
  curl -sSfL --max-time 600 ${https_proxy:+-x "$https_proxy"} -o "$w.part" https://download.pytorch.org/models/alexnet-owt-7be5be79.pth
  mv "$w.part" "$w"
fi
sha256sum "$w" | grep -q '^7be5be79' || { echo "error: $w SHA-256 does not start with 7be5be79" >&2; exit 1; }
sha256sum "$w" "$dest/lpips/weights/v0.1/alex.pth"
