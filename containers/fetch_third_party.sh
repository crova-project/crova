#!/usr/bin/env bash
# Fetch third-party sources at their pinned commits into third_party/ and apply
# our patches. Tarballs (not git clones) because large clones fail through the
# cluster proxy. Planned replacement: git submodules (ADR 0011).
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
mkdir -p third_party

at_commit() { [[ -f "third_party/$1/.upstream_commit" && "$(cat "third_party/$1/.upstream_commit")" == "$2" ]]; }

fetch() {  # name github-owner/repo commit
  local dest="third_party/$1"
  [[ -e "$dest" ]] && { echo "error: $dest exists at another commit; move it away first" >&2; exit 1; }
  mkdir -p "$dest"
  curl -sSfL --max-time 600 -o "$dest.tar.gz" "https://codeload.github.com/$2/tar.gz/$3"
  tar -xzf "$dest.tar.gz" -C "$dest" --strip-components=1
  rm "$dest.tar.gz"
  echo "$3" > "$dest/.upstream_commit"
  echo "$1: fetched $3"
}

FV=9edc8adf5f6f8e76072297af86d5b05324b54630
if at_commit FastVideo "$FV"; then
  echo "FastVideo: already at $FV"
else
  fetch FastVideo hao-ai-lab/FastVideo "$FV"
  patch -d third_party/FastVideo -p1 < patches/fastvideo-0001-custom-sigmas-list.diff
fi

VA=219ab9db64c045e5181a2202d11f686439351292
if at_commit VideoAlign "$VA"; then
  echo "VideoAlign: already at $VA"
else
  fetch VideoAlign KwaiVGI/VideoAlign "$VA"
fi
