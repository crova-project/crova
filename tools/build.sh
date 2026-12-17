#!/bin/bash
# build.sh: build the project's Apptainer/Singularity images the same way in every project.
#
#   tools/build.sh [--force] --image NAME [--image NAME2 ...]   build containers/NAME.def into containers/NAME.sif,
#                                                                in the order given
#   tools/build.sh [--force] NAME...      (older form, still works)
#   tools/build.sh --print NAME...        show each recipe, image and build command; build nothing
#
# For each NAME (the same name tools/run.sh takes):
#   - recipe IMAGE_DIR/NAME<suffix>.def, image IMAGE_DIR/NAME<suffix>.sif (suffix: IMAGE_SUFFIX_AMD or
#     IMAGE_SUFFIX_NVIDIA, as run.sh; vendor detected the same way, RUN_VENDOR overrides);
#   - refuses to replace an existing image unless --force (past runs name images by their SHA-256);
#   - builds with --fakeroot into NAME.sif.partial and renames it only when the build succeeds, so a failed build
#     never leaves a broken image; the old image stays until then;
#   - temporary files in RAM (/dev/shm) when it has BUILD_MIN_TMP_GB free (--fakeroot cannot use NFS for them), else
#     node-local /tmp, else it stops; removed afterwards. Download cache: IMAGE_DIR/.build-cache;
#   - the recipe gets its own empty /tmp in that scratch space (BUILD_PRIVATE_TMP=1, the default), so an image never
#     depends on, or picks up, files lying in the node's /tmp;
#   - writes NAME.sif.sha256 (what run.sh records), NAME.sif.build.txt (date, node, runtime, recipe and its SHA-256,
#     build arguments, git commit and dirty flag), and, if the image holds FROZEN_PATH, the installed package list as
#     NAME<suffix>.frozen.txt next to the recipe (commit it);
#   - the whole build output goes to LOG_DIR/build_NAME_<UTC time>.log as well.
# Project settings: containers/run.conf (the file run.sh reads). Besides IMAGE_DIR, LOG_DIR, the suffixes and
# RUNTIME / RUNTIME_AMD / RUNTIME_NVIDIA, build.sh reads BUILD_MIN_TMP_GB (40), FROZEN_PATH (/opt/locks/frozen.txt; empty =
# none) and BUILD_PRIVATE_TMP (1: the recipe gets its own empty /tmp, a folder in the build's scratch space removed
# afterwards; 0: it sees the node's /tmp, which a --fakeroot build otherwise shows it; BUILD_EMPTY_TMP is the older
# name), and calls a
# function pre_build (with NAME, VENDOR, REPO set) that may set DEF (the recipe), SIF (the image), FROZEN_PATH and
# add to BUILD_ARGS (e.g. --build-arg CUDA_TAG=cu126).
set -euo pipefail
force=0 print=0 names=()
while (( $# )); do
  case $1 in
    --force) force=1; shift ;;
    --print) print=1; shift ;;
    --image) names+=("${2:?--image needs a name}"); shift 2 ;;
    -h|--help) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 0 ;;
    -*) echo "error: unknown option $1" >&2; exit 2 ;;
    *) names+=("$1"); shift ;;
  esac
done
die() { echo "error: $*" >&2; exit 1; }
(( ${#names[@]} )) || { awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 2; }

REPO=$(git rev-parse --show-toplevel 2>/dev/null) || die "not inside a git checkout"
if [[ -n ${RUN_VENDOR:-} ]]; then VENDOR=$RUN_VENDOR
elif [[ -e /dev/kfd ]]; then VENDOR=amd
elif nvidia-smi -L > /dev/null 2>&1; then VENDOR=nvidia
else die "no AMD (/dev/kfd) or NVIDIA (nvidia-smi) GPU on $(hostname -s); set RUN_VENDOR to override"; fi
IMAGE_DIR=containers LOG_DIR=logs IMAGE_SUFFIX_AMD="" IMAGE_SUFFIX_NVIDIA="" RUNTIME=auto RUNTIME_AMD="" RUNTIME_NVIDIA=""
BUILD_MIN_TMP_GB=40 BUILD_PRIVATE_TMP=1 BUILD_EMPTY_TMP=""
pre_build() { :; }
conf="$REPO/containers/run.conf"
IMAGE=""  # run.conf may refer to IMAGE (run.sh sets it); build.sh uses NAME
[[ -f $conf ]] && { source "$conf" || true; }  # a final false test in run.conf is not an error
[[ -n $BUILD_EMPTY_TMP ]] && BUILD_PRIVATE_TMP=$BUILD_EMPTY_TMP   # older name (v2.2.0)
[[ $BUILD_PRIVATE_TMP == [01] ]] || die "BUILD_PRIVATE_TMP must be 0 or 1, got '$BUILD_PRIVATE_TMP'"
[[ $IMAGE_DIR == /* ]] || IMAGE_DIR="$REPO/$IMAGE_DIR"
[[ $LOG_DIR == /* ]] || LOG_DIR="$REPO/$LOG_DIR"
if [[ $VENDOR == nvidia ]]; then suffix=$IMAGE_SUFFIX_NVIDIA; [[ -n $RUNTIME_NVIDIA ]] && RUNTIME=$RUNTIME_NVIDIA
else suffix=$IMAGE_SUFFIX_AMD; [[ -n $RUNTIME_AMD ]] && RUNTIME=$RUNTIME_AMD; fi
if [[ $RUNTIME == auto ]]; then
  if command -v apptainer > /dev/null; then RUNTIME=apptainer
  elif command -v singularity > /dev/null; then RUNTIME=singularity
  else die "neither apptainer nor singularity found"; fi
fi
command -v "$RUNTIME" > /dev/null || die "runtime '$RUNTIME' (run.conf) not found on $(hostname -s)"
free_gb() { df --output=avail -BG "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
commit=$(git -C "$REPO" rev-parse HEAD)
dirty=0; [[ -n $(git -C "$REPO" status --porcelain --untracked-files=no) ]] && dirty=1
(( print )) || mkdir -p "$LOG_DIR" "$IMAGE_DIR/.build-cache"
cache_var=$(echo "$RUNTIME" | tr a-z A-Z)_CACHEDIR tmp_var=$(echo "$RUNTIME" | tr a-z A-Z)_TMPDIR

for NAME in "${names[@]}"; do
  [[ $NAME =~ ^[A-Za-z0-9._+-]+$ ]] || die "image name '$NAME' must be letters, digits, . _ + -"
  DEF="$IMAGE_DIR/$NAME$suffix.def" SIF="$IMAGE_DIR/$NAME$suffix.sif" FROZEN_PATH=/opt/locks/frozen.txt BUILD_ARGS=()
  pre_build
  [[ $DEF == /* ]] || DEF="$REPO/$DEF"
  [[ $SIF == /* ]] || SIF="$REPO/$SIF"
  [[ -f $DEF ]] || die "$DEF not found"
  if (( print )); then
    printf '%s: %s -> %s; package list %s\n  ' "$NAME" "${DEF#"$REPO"/}" "${SIF#"$REPO"/}" "${FROZEN_PATH:-none}"
    printf '%q ' "$RUNTIME" build --fakeroot --force $( (( BUILD_PRIVATE_TMP )) && echo --bind PRIVATE_TMP:/tmp) "${BUILD_ARGS[@]}" "${SIF#"$REPO"/}.partial" "${DEF#"$REPO"/}"; echo
    continue
  fi
  [[ ! -e $SIF || $force == 1 ]] || die "$SIF exists; --force replaces it (past runs record its SHA-256 in their logs)"
  tmp_base=""
  for d in /dev/shm /tmp; do
    if [[ -d $d ]] && (( $(free_gb "$d") >= BUILD_MIN_TMP_GB )); then tmp_base=$d; break; fi
  done
  [[ -n $tmp_base ]] || die "neither /dev/shm nor /tmp has ${BUILD_MIN_TMP_GB} GB free for the build"
  build_tmp=$(mktemp -d "$tmp_base/build-$NAME.XXXXXX")
  log="$LOG_DIR/build_${NAME}_$(date -u +%Y%m%dT%H%M%S).log"
  partial="$SIF.partial"
  tmp_bind=()
  if (( BUILD_PRIVATE_TMP )); then mkdir -p "$build_tmp/private-tmp"; tmp_bind=(--bind "$build_tmp/private-tmp:/tmp"); fi
  cmd=("$RUNTIME" build --fakeroot --force "${tmp_bind[@]}" "${BUILD_ARGS[@]}" "$partial" "$DEF")
  echo "# $(date -Is) host=$(hostname -s) vendor=$VENDOR commit=$commit dirty=$dirty tmp=$build_tmp" > "$log"
  printf '# %q ' "${cmd[@]}" >> "$log"; echo >> "$log"
  echo "building $NAME: $(basename "$DEF") -> $(basename "$SIF") (log $log)"
  set +e
  ( cd "$(dirname "$DEF")" && env "$cache_var=$IMAGE_DIR/.build-cache" "$tmp_var=$build_tmp" TMPDIR="$build_tmp" \
      "${cmd[@]}" ) 2>&1 | tee -a "$log"
  code=${PIPESTATUS[0]}
  set -e
  rm -rf "$build_tmp"
  if (( code != 0 )); then rm -f "$partial"; die "build of $NAME failed (exit $code); see $log"; fi
  mv -f "$partial" "$SIF"
  (cd "$(dirname "$SIF")" && sha256sum "$(basename "$SIF")") > "$SIF.sha256"
  { echo "date=$(date -Is) host=$(hostname -s) vendor=$VENDOR runtime=$RUNTIME $("$RUNTIME" --version 2>/dev/null | head -1 | tr ' ' '_')"
    echo "recipe=${DEF#"$REPO"/} recipe_sha256=$(sha256sum "$DEF" | cut -d' ' -f1)"
    echo "build_args=${BUILD_ARGS[*]:-none}"
    echo "commit=$commit dirty=$dirty log=${log#"$REPO"/}"; } > "$SIF.build.txt"
  frozen_out="$(dirname "$DEF")/$(basename "${SIF%.sif}").frozen.txt"
  if [[ -n $FROZEN_PATH ]]; then
    if "$RUNTIME" exec --cleanenv "$SIF" test -f "$FROZEN_PATH" 2>/dev/null; then
      "$RUNTIME" exec --cleanenv "$SIF" cat "$FROZEN_PATH" > "$frozen_out"
      echo "package list: ${frozen_out#"$REPO"/} (commit it)"
    else
      echo "note: $FROZEN_PATH not in the image; no package list written"
    fi
  fi
  echo "built $SIF  sha256 $(cut -d' ' -f1 "$SIF.sha256")"
done
