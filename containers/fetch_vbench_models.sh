#!/usr/bin/env bash
# Download the weights VBench 0.1.5 needs for the seven prompt-independent quality dimensions (ADR 0019) into one
# cache, so runs use VBench's local mode and never download. URLs are VBench's own (vbench/utils.py, 0.1.5;
# aesthetic_quality.py), except CLIP: the cluster proxy refuses VBench's openaipublic.azureedge.net, so CLIP comes from
# the same files at OpenAI's storage origin behind that CDN (openaipublic.blob.core.windows.net), checked against the
# SHA-256 in the path (as the clip package does). The proxy also refuses dl.dropboxusercontent.com (RAFT, no published
# checksum; 2026-10-20); the script reports every failed download and exits 1. Writes CACHE/SHA256SUMS. Usage: containers/fetch_vbench_models.sh CACHE_DIR
set -euo pipefail
c=${1:?usage: $0 CACHE_DIR}
mkdir -p "$c"/{clip_model,amt_model,raft_model,dino_model,pyiqa_model,aesthetic_model/emb_reader}
failed=()
get() {  # url file: download unless present; a failure is reported at the end, never hidden
  [[ -f $2 ]] && return 0
  if wget -q --timeout=60 --tries=2 -O "$2.part" "$1"; then mv "$2.part" "$2"; else rm -f "$2.part"; failed+=("$1"); fi
}
for x in 40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt \
         b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt; do
  f=$c/clip_model/$(basename "$x")
  get "https://openaipublic.blob.core.windows.net/clip/models/$x" "$f"
  if [[ -f $f && $(sha256sum "$f" | cut -d' ' -f1) != "${x%%/*}" ]]; then mv "$f" "$f.bad"; failed+=("$x (SHA-256 mismatch, kept as .bad)"); fi
done
get https://huggingface.co/lalala125/AMT/resolve/main/amt-s.pth "$c/amt_model/amt-s.pth"
if [[ ! -f $c/raft_model/models/raft-things.pth ]]; then
  get https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip "$c/raft_model/models.zip"
  [[ -f $c/raft_model/models.zip ]] && unzip -q -o -d "$c/raft_model/" "$c/raft_model/models.zip"
fi
DINO_COMMIT=7c446df5b9f45747937fb0d72314eb9f7b66930a  # facebookresearch/dino main, 2023-04-27 (git clone fails through the proxy)
if [[ ! -f $c/dino_model/facebookresearch_dino_main/hubconf.py ]]; then
  get https://github.com/facebookresearch/dino/archive/$DINO_COMMIT.zip "$c/dino_model/dino-$DINO_COMMIT.zip"
  if [[ -f $c/dino_model/dino-$DINO_COMMIT.zip ]]; then
    rm -rf "$c/dino_model/facebookresearch_dino_main" "$c/dino_model/dino-$DINO_COMMIT"
    unzip -q -d "$c/dino_model/" "$c/dino_model/dino-$DINO_COMMIT.zip"
    mv "$c/dino_model/dino-$DINO_COMMIT" "$c/dino_model/facebookresearch_dino_main"
  fi
fi
get https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth "$c/dino_model/dino_vitbase16_pretrain.pth"
get https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights/musiq_spaq_ckpt-358bb6af.pth "$c/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth"
get "https://github.com/LAION-AI/aesthetic-predictor/blob/main/sa_0_4_vit_l_14_linear.pth?raw=true" "$c/aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth"
# DINO's hubconf ignores the path VBench passes and loads from torch.hub's checkpoint folder: point it at the cached file
# (vbench_quality.py sets TORCH_HOME=$c/torch).
mkdir -p "$c/torch/hub/checkpoints"
[[ -f $c/dino_model/dino_vitbase16_pretrain.pth ]] && ln -sf "$c/dino_model/dino_vitbase16_pretrain.pth" "$c/torch/hub/checkpoints/dino_vitbase16_pretrain.pth"
( cd "$c" && find . -type f \( -name "*.pt" -o -name "*.pth" \) -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
  [[ -f dino_model/dino-$DINO_COMMIT.zip ]] && sha256sum dino_model/dino-$DINO_COMMIT.zip >> SHA256SUMS; true )
cat "$c/SHA256SUMS"
if (( ${#failed[@]} )); then
  printf 'not downloaded (the dimensions needing them cannot run):\n'; printf '  %s\n' "${failed[@]}"; exit 1
fi
