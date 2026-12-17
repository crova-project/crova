#!/bin/bash
# run.sh: run one command inside one of the project's Apptainer/Singularity images, on one GPU, the same way on AMD
# and NVIDIA nodes, with a log that is never overwritten and the run's provenance in it.
#
#   tools/run.sh --gpu N --log NAME --image IMAGE -- COMMAND [ARGS...]
#   tools/run.sh --gpu N --log NAME IMAGE COMMAND [ARGS...]      (older form, still works)
#   tools/run.sh --print ...        print the container command instead of running it (no log written)
#   tools/run.sh --clean ...        refuse to run with uncommitted changes (e.g. for reference runs)
#
# Run from anywhere inside the project: its git root is the project. A copy without .git (code shipped as files)
# also works: the project is the folder above tools/, and the commit and dirty flag come from RUN_GIT_COMMIT and
# RUN_GIT_DIRTY (recorded as "unknown" when unset). IMAGE names IMAGE_DIR/IMAGE<suffix>.sif;
# the suffix is IMAGE_SUFFIX_AMD or IMAGE_SUFFIX_NVIDIA from the project's settings. What it does:
#   - vendor: AMD if /dev/kfd exists, NVIDIA if nvidia-smi works (RUN_VENDOR=amd|nvidia overrides);
#   - GPU: AMD: N is the node's GPU index, passed as HIP_VISIBLE_DEVICES=N. NVIDIA: N indexes the allocation's
#     CUDA_VISIBLE_DEVICES; that entry is resolved to its UUID with nvidia-smi and passed as CUDA_VISIBLE_DEVICES.
#     On NVIDIA it refuses a broken GPU before starting: every nvidia-smi call has a time limit (RUN_SMI_TIMEOUT,
#     30 s), and a GPU whose temperature, compute mode or performance state reads as an error (ERR!, Unknown Error,
#     GPU is lost) is refused, naming the node and the GPU;
#   - clean environment (--cleanenv): only the variables below and the project's ENV list reach the command;
#     HF_HUB_OFFLINE=1 unless the project sets ENV itself;
#   - runs right here, on this node: no srun. If $SLURM_JOB_ID is set (inside an allocation or an sbatch job), the
#     log records it; nothing else depends on it;
#   - private HOME and /tmp per run (PRIVATE_TMP_AMD / PRIVATE_TMP_NVIDIA=1): a folder under LOG_DIR, removed after;
#   - log LOG_DIR/NAME_<UTC time>.log (e.g. logs/fox_20261209T171530Z.log, so a NAME used again never overwrites
#     or blocks an earlier run; its path is printed when the run starts); first line: date, host, vendor, gpu, device, image, image SHA-256,
#     git commit, dirty flag, Slurm job; on NVIDIA a line with the GPU's name, UUID and driver version (nvidia-smi);
#     then the full command. The image's SHA-256 is read from
#     IMAGE.sif.sha256, computed and written once if missing or older than the image;
#   - the commit and dirty flag also reach the command as ${GIT_ENV_PREFIX}_GIT_COMMIT / _GIT_DIRTY.
# Project settings: containers/run.conf (bash, committed), sourced with REPO, IMAGE and VENDOR set. It may set
#   IMAGE_DIR (containers) LOG_DIR (logs) IMAGE_SUFFIX_AMD ("") IMAGE_SUFFIX_NVIDIA ("") RUNTIME (auto: apptainer,
#   else singularity) RUNTIME_AMD / RUNTIME_NVIDIA (pin the runtime per vendor; they override RUNTIME)
#   ROCM (0: never --rocm) PRIVATE_TMP_AMD (0) PRIVATE_TMP_NVIDIA (1) GIT_ENV_PREFIX (RUN) ENV=(K=V ...)
#   BINDS=(SRC[:DST] ...)
#   EXTRA_FLAGS=(...) CONTAINER_PWD (REPO: the folder the command starts in, inside the container) and a function
#   pre_run that may change any of these and add to CLEANUP (paths removed after the run).
set -euo pipefail

gpu="" log="" print=0 clean=0 IMAGE=""
while (( $# )); do
  case $1 in
    --gpu) gpu=${2:-}; shift 2 ;;
    --log) log=${2:-}; shift 2 ;;
    --print) print=1; shift ;;
    --clean) clean=1; shift ;;
    --image) IMAGE=${2:-}; shift 2 ;;
    --) shift; break ;;
    -h|--help) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 0 ;;
    *) break ;;
  esac
done
die() { echo "error: $*" >&2; exit 1; }
smi() {  # nvidia-smi with a time limit; a hang or a failure stops the run with the reason (a faulty or missing GPU)
  local out rc
  out=$(timeout "${RUN_SMI_TIMEOUT:-30}" nvidia-smi "$@" 2>&1); rc=$?
  (( rc == 124 )) && die "nvidia-smi did not answer within ${RUN_SMI_TIMEOUT:-30} s on $(hostname -s); a GPU there may be faulty; avoid this node (sbatch --exclude=$(hostname -s))"
  (( rc != 0 )) && die "nvidia-smi failed (exit $rc) on $(hostname -s): $(tr '\n' ' ' <<< "$out" | cut -c1-200); this job may see no working GPU; avoid this node (sbatch --exclude=$(hostname -s))"
  printf '%s\n' "$out"
}
if [[ -z $IMAGE && $# -ge 1 ]]; then IMAGE=$1; shift; [[ ${1:-} == -- ]] && shift; fi
[[ $# -ge 1 && -n $gpu && -n $log && -n $IMAGE ]] || { awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 2; }
[[ $gpu =~ ^[0-9]+$ ]] || die "--gpu must be one GPU index"
[[ $log =~ ^[A-Za-z0-9._+-]+$ ]] || die "--log NAME must be letters, digits, . _ + -"

if REPO=$(git rev-parse --show-toplevel 2>/dev/null); then has_git=1
else has_git=0; REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd); fi
if [[ -n ${RUN_VENDOR:-} ]]; then VENDOR=$RUN_VENDOR
elif [[ -e /dev/kfd ]]; then VENDOR=amd
elif command -v nvidia-smi > /dev/null && smi -L > /dev/null; then VENDOR=nvidia
else die "no AMD (/dev/kfd) or NVIDIA (nvidia-smi) GPU on $(hostname -s); set RUN_VENDOR to override"; fi

IMAGE_DIR=containers LOG_DIR=logs IMAGE_SUFFIX_AMD="" IMAGE_SUFFIX_NVIDIA="" RUNTIME=auto RUNTIME_AMD="" RUNTIME_NVIDIA="" ROCM=0
PRIVATE_TMP_AMD=0 PRIVATE_TMP_NVIDIA=1 GIT_ENV_PREFIX=RUN
ENV=(HF_HUB_OFFLINE=1) BINDS=() EXTRA_FLAGS=() CLEANUP=() CONTAINER_PWD=""
pre_run() { :; }
conf="$REPO/containers/run.conf"
[[ -f $conf ]] && { source "$conf" || true; }  # a final false test in run.conf is not an error
[[ $IMAGE_DIR == /* ]] || IMAGE_DIR="$REPO/$IMAGE_DIR"
[[ $LOG_DIR == /* ]] || LOG_DIR="$REPO/$LOG_DIR"

if [[ $VENDOR == amd ]]; then suffix=$IMAGE_SUFFIX_AMD private=$PRIVATE_TMP_AMD; [[ -n $RUNTIME_AMD ]] && RUNTIME=$RUNTIME_AMD
else suffix=$IMAGE_SUFFIX_NVIDIA private=$PRIVATE_TMP_NVIDIA; [[ -n $RUNTIME_NVIDIA ]] && RUNTIME=$RUNTIME_NVIDIA; fi
sif="$IMAGE_DIR/$IMAGE$suffix.sif"
[[ -f $sif ]] || die "$sif not found"
if [[ $RUNTIME == auto ]]; then
  if command -v apptainer > /dev/null; then RUNTIME=apptainer
  elif command -v singularity > /dev/null; then RUNTIME=singularity
  else die "neither apptainer nor singularity found"; fi
fi
command -v "$RUNTIME" > /dev/null || die "runtime '$RUNTIME' (run.conf) not found on $(hostname -s)"

# GPU
if [[ $VENDOR == amd ]]; then
  device=$gpu; gpu_env=(HIP_VISIBLE_DEVICES=$gpu)
else
  [[ -n ${CUDA_VISIBLE_DEVICES:-} ]] || die "CUDA_VISIBLE_DEVICES is not set; export this allocation's GPUs"
  IFS=, read -r -a visible <<< "$CUDA_VISIBLE_DEVICES"
  (( gpu < ${#visible[@]} )) || die "--gpu $gpu but the allocation has ${#visible[@]} GPU(s): $CUDA_VISIBLE_DEVICES"
  entry=${visible[$gpu]}
  device=$(smi --query-gpu=index,uuid --format=csv,noheader | tr -d ' ' \
    | awk -F, -v e="$entry" '$1 == e || $2 == e {print $2}')
  [[ $device == GPU-* ]] || die "no GPU with index or UUID '$entry' in nvidia-smi"
  gpu_env=(CUDA_VISIBLE_DEVICES=$device)
  health=$(smi --query-gpu=uuid,temperature.gpu,compute_mode,pstate --format=csv,noheader | awk -F', ' -v d="$device" '$1 == d')
  [[ -n $health ]] || die "nvidia-smi on $(hostname -s) returned nothing for GPU $device"
  if grep -qiE 'ERR!|Unknown Error|GPU is lost|Not Supported.*Not Supported' <<< "$health"; then
    die "GPU $device on $(hostname -s) (index $entry of CUDA_VISIBLE_DEVICES) looks faulty: $health; avoid this node (sbatch --exclude=$(hostname -s))"
  fi
  gpu_info=$(smi --query-gpu=uuid,name,driver_version --format=csv,noheader 2>/dev/null \
    | awk -F', ' -v d="$device" '$1 == d {gsub(/ /, "_", $2); print "gpu_name=" $2 " gpu_uuid=" $1 " driver=" $3}')
fi

job=${SLURM_JOB_ID:-}

# Provenance
if (( has_git )); then
  commit=$(git -C "$REPO" rev-parse HEAD)
  dirty=0; [[ -n $(git -C "$REPO" status --porcelain --untracked-files=no) ]] && dirty=1
else
  commit=${RUN_GIT_COMMIT:-unknown} dirty=${RUN_GIT_DIRTY:-unknown}
  echo "note: no .git in $REPO; commit=$commit dirty=$dirty (from RUN_GIT_COMMIT / RUN_GIT_DIRTY)" >&2
fi
if (( clean )) && [[ $dirty != 0 ]]; then die "--clean: uncommitted changes (dirty=$dirty); commit them first"; fi
[[ $dirty == 1 ]] && echo "warning: uncommitted changes; the run records ${GIT_ENV_PREFIX}_GIT_DIRTY=1" >&2
if [[ ! -f $sif.sha256 || $sif -nt $sif.sha256 ]]; then
  (( print )) || { echo "computing the SHA-256 of $sif (once; cached in $sif.sha256)" >&2
                   (cd "$(dirname "$sif")" && sha256sum "$(basename "$sif")") > "$sif.sha256.tmp.$$" && mv -f "$sif.sha256.tmp.$$" "$sif.sha256"; }
fi
image_sha256=$( [[ -f $sif.sha256 ]] && cut -d' ' -f1 "$sif.sha256" || echo unknown)

mkdir -p "$LOG_DIR"
logfile="$LOG_DIR/${log}_$(date -u +%Y%m%dT%H%M%SZ).log"
(( print )) || [[ ! -e $logfile ]] || die "$logfile exists (same NAME started twice within one second); retry"
cleanup() { local p; for p in "${CLEANUP[@]}"; do rm -rf "$p"; done; }
trap cleanup EXIT
home_flags=()
if (( private )) && (( ! print )); then
  run_tmp=$(mktemp -d "$LOG_DIR/.run-tmp.XXXXXX"); CLEANUP+=("$run_tmp")
  home_flags=(--no-mount tmp,cwd --home "$run_tmp" --bind "$run_tmp:/tmp")
elif (( private )); then
  home_flags=(--no-mount tmp,cwd --home LOG_DIR/.run-tmp.X --bind LOG_DIR/.run-tmp.X:/tmp)
fi
pre_run
flags=(--cleanenv)
[[ $VENDOR == nvidia ]] && flags=(--nv --cleanenv)
(( ROCM )) && [[ $VENDOR == amd ]] && flags+=(--rocm)
flags+=("${home_flags[@]}" "${EXTRA_FLAGS[@]}")
for b in "${BINDS[@]}"; do flags+=(--bind "$b"); done
envs=()
for e in "${gpu_env[@]}" "${ENV[@]}" "${GIT_ENV_PREFIX}_GIT_COMMIT=$commit" "${GIT_ENV_PREFIX}_GIT_DIRTY=$dirty"; do
  envs+=(--env "$e")
done
cmd=("$RUNTIME" exec "${flags[@]}" "${envs[@]}" --pwd "${CONTAINER_PWD:-$REPO}" "$sif" "$@")

if (( print )); then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
echo "log: ${logfile#"$REPO"/}" >&2
{ echo "# $(date -Is) host=$(hostname -s) vendor=$VENDOR gpu=$gpu device=$device image=$IMAGE image_sha256=$image_sha256 commit=$commit dirty=$dirty job=${job:-none}"
  [[ -n ${gpu_info:-} ]] && echo "# $gpu_info"
  printf '# %q ' "${cmd[@]}"; echo; } > "$logfile"
set +e
"${cmd[@]}" 2>&1 | tee -a "$logfile"
code=${PIPESTATUS[0]}
exit "$code"
