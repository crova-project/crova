#!/bin/bash
# pool.sh: a file-based GPU job queue for an allocated node (Slurm or not). A runner owns a set of GPUs and keeps
# taking jobs from a plain text file until told to stop, so GPUs stay busy after you log out. Plain bash, no daemon,
# no database; several runners on several nodes can share one queue on a shared filesystem.
#
# Run every command from the project root (the folder that holds .pool/). --pool NAME picks a queue (default
# "main"); older positional forms (pool.sh status POOL, submit -g N -a AFTER NAME 'CMD') still work.
#
#   pool.sh start --gpus 0,1,2,3 [--pool P] [--whole] [--slots N] [--node NODE] [--force]
#         start a runner that owns these GPUs, detached (setsid); log in .pool/runners/POOL_HOST_gLIST.log; with
#         --node, over ssh on that node. Refuses GPUs held by a live runner, or busy in rocm-smi / nvidia-smi
#         (--force skips both checks), and waits until the runner has registered.
#         The runner is SHARED by default: it runs jobs side by side and gives each exactly its --gpus count of the
#         free GPUs (never a GPU in use); a finished job's GPUs go back to the free set. With --whole it runs one
#         job at a time and gives that job ALL its GPUs, whatever the job asked for. --slots N: a shared runner
#         runs at most N jobs at once (GPU and CPU-only jobs alike; --gpus 0 jobs otherwise all start at once).
#   pool.sh submit --name NAME --gpus N [--after COND] [--exclusive] [--pool P] -- 'COMMAND'
#         add a job. --gpus N is HOW MANY GPUs THE JOB GETS (default 1), so a job that spreads over GPUs must ask
#         for all it needs. The job sees its GPUs in $CUDA_VISIBLE_DEVICES = $HIP_VISIBLE_DEVICES (never write GPU
#         numbers in COMMAND), the count in $POOL_GPUS and its name in $POOL_JOB. --after: see AFTER below.
#         --exclusive: the job starts only when nothing else runs on its runner, and nothing else starts there
#         until it ends (while it waits, the runner starts no new job). It only governs this runner: other
#         runners, pools and processes on the node are not affected, so a job needing a quiet node still checks.
#   pool.sh status [--pool P]            one line per job: queued / waiting / blocked / RUNNING / ORPHANED /
#                                        done exit N (ORPHANED = claimed, no exit, heartbeat stopped)
#   pool.sh watch SECONDS [--pool P]     return at the first event: a failure, a stalled log, all done, timeout
#   pool.sh runners [--pool P]           live runners (node, pool, GPUs, shared/whole, pid, since); dead ones flagged
#   pool.sh requeue [--dead|--force] NAME [--pool P]   run a finished or failed job again; --dead also frees a job
#                                        whose runner died (allocation ended: no heartbeat for $HB_STALE s);
#                                        --force skips every check. Every run of a job has its own log
#   pool.sh remove NAME [--pool P]       drop a job that has not started
#   pool.sh log NAME [--pool P]          print the path of the job's log (e.g. tail -f "$(pool.sh log NAME)")
#   pool.sh stop [--pool P]              runners take no new job and exit when their running jobs end (unstop: undo)
#   pool.sh run GPU_LIST [POOL] [--whole] the runner loop itself (start uses it); by hand, detached on the node:
#       ssh NODE "cd /path/to/project && setsid -f bash tools/pool.sh run 0,1 main \
#                 >> .pool/runners/main_NODE_g0-1.log 2>&1 < /dev/null"
#     (Don't start runners under srun: Slurm kills a step's processes when the step ends. A runner started over ssh
#     is not part of your Slurm job on every cluster, so stop runners before the allocation ends.)
#
# Queue file .pool/POOL.txt, one job per line, in priority order (blank lines and # comments skipped):
#   NAME  GPUS  AFTER  COMMAND...
#   GPUS    how many GPUs it gets (--gpus). A runner takes the first ready job that fits its free GPUs: a shared
#           runner gives it exactly GPUS of them, a --whole runner all of its own (CUDA_VISIBLE_DEVICES =
#           HIP_VISIBLE_DEVICES = the list, POOL_GPUS = its length, POOL_JOB = NAME)
#   AFTER   "-", or comma-separated conditions that must all hold:
#             ok:NAME    job NAME finished with exit 0  (if it failed, this job is "blocked" until requeued)
#             done:NAME  job NAME finished, any exit code
#             a path or glob (relative to the project root) that exists
# Records: .pool/POOL.claims/NAME/{runner,alive,exit} (alive = heartbeat, touched every 30 s while the job
# runs), .pool/POOL.ok/NAME on success, .pool/POOL.events (one line per
# start/end), job output in $LOG_DIR/NAME_<UTC time>.log (its path in .pool/POOL.claims/NAME/log; pool.sh log NAME
# prints it). A claim is an atomic mkdir, safe across nodes on NFS.
# Runners: .pool/runners/POOL__HOST__PID.runner (host pid pool GPUs since; heartbeat every 30 s, removed on exit).
#
# Optional project settings in .pool/config.sh (sourced by every command):
#   SETUP="source env.sh"    run in the job's shell before COMMAND (its output goes to the job log)
#   LOG_DIR=.pool/logs       where the jobs' logs (NAME_<UTC time>.log) go
#   STALL=2400               seconds of log silence that `watch` reports as a stall
#   HB_STALE=180             seconds without a heartbeat after which a claimed job counts as orphaned
# Stop runners with `pool.sh stop`, not kill: a killed runner leaves its job orphaned.
set -o pipefail
POOL_DIR=${POOL_DIR:-.pool}
SETUP="" LOG_DIR="$POOL_DIR/logs" STALL=2400 HB_STALE=180
[[ -f $POOL_DIR/config.sh ]] && source "$POOL_DIR/config.sh"
HB_EVERY=${HB_EVERY:-30}; (( HB_STALE < 3 * HB_EVERY )) && HB_STALE=$(( 3 * HB_EVERY ))  # never call a live job orphaned
mode=${1:-}; shift || true
POOL_OPT="" args=()   # --pool NAME works with every command (the older positional POOL too)
while (( $# )); do
  case $1 in
    --pool) POOL_OPT=${2:?--pool needs a name}; shift 2 ;;
    --pool=*) POOL_OPT=${1#--pool=}; shift ;;
    --) args+=("$@"); break ;;
    *) args+=("$1"); shift ;;
  esac
done
set -- "${args[@]}"
now() { date -u +%F_%T; }
jobs_of() { grep -v -E '^\s*(#|$)' "$POOL_DIR/$1.txt" 2>/dev/null; }
exit_of() { cat "$POOL_DIR/$1.claims/$2/exit" 2>/dev/null; }
# deps POOL AFTER -> 0 ready, 1 waiting, 2 blocked (an ok: dependency failed)
deps() {
  local pool=$1 c code state=0; [[ $2 == - ]] && return 0
  for c in ${2//,/ }; do
    case $c in
      ok:*)   code=$(exit_of "$pool" "${c#ok:}")
              if [[ -z $code ]]; then state=$(( state > 1 ? state : 1 ))
              elif [[ $code != 0 ]]; then state=2; fi ;;
      done:*) [[ -n $(exit_of "$pool" "${c#done:}") ]] || state=$(( state > 1 ? state : 1 )) ;;
      *)      compgen -G "$c" > /dev/null || state=$(( state > 1 ? state : 1 )) ;;
    esac
  done
  return $state
}
hb_age() {  # seconds since the claim's heartbeat; empty if it never had one
  [[ -f $1/alive ]] && echo $(( $(date +%s) - $(stat -c %Y "$1/alive") ))
}
runner_records() {  # [POOL] -> "file host pid pool gpus since age mode" per runner record
  local f
  for f in "$POOL_DIR"/runners/*.runner; do
    [[ -f $f ]] || continue
    read -r h p q g s m < "$f"
    [[ -z ${1:-} || $q == "$1" ]] || continue
    echo "$f $h $p $q $g $s $(( $(date +%s) - $(stat -c %Y "$f") )) ${m:-whole}"
  done
}
busy_gpus() {  # GPU_LIST -> prints those this node's rocm-smi / nvidia-smi shows in use (>5% use or memory)
  local want=",$1,"
  if command -v rocm-smi > /dev/null; then
    rocm-smi --showuse --showmemuse 2>/dev/null | grep -E 'GPU use \(%\)|VRAM%' \
      | sed -nE 's/^GPU\[([0-9]+)\].*: *([0-9]+)[^0-9]*$/\1 \2/p'
  elif command -v nvidia-smi > /dev/null; then
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
      | awk -F', *' '{print $1, $2; if ($4 > 0) print $1, int(100 * $3 / $4)}'
  fi | awk -v want="$want" '$2 > 5 && index(want, "," $1 ",") {print $1}' | sort -un | paste -sd, -
}
job_log() {  # POOL NAME -> path of the job's latest log (recorded at its start; older pool.sh: LOG_DIR/NAME.log)
  local c="$POOL_DIR/$1.claims/$2"
  if [[ -f $c/log ]]; then cat "$c/log"; elif [[ -f $LOG_DIR/$2.log ]]; then echo "$LOG_DIR/$2.log"; fi
}
state_of() {  # POOL NAME AFTER -> prints the job's state
  local c="$POOL_DIR/$1.claims/$2" age
  if [[ -f $c/exit ]]; then echo "done exit $(cat "$c/exit")"
  elif [[ -d $c ]]; then age=$(hb_age "$c")
    if [[ -n $age ]] && (( age > HB_STALE )); then echo "ORPHANED (no heartbeat for ${age}s; was $(cat "$c/runner" 2>/dev/null)) -> requeue --dead"
    else echo "RUNNING $(cat "$c/runner" 2>/dev/null)"; fi
  else deps "$1" "$3"; case $? in 0) echo queued;; 1) echo "waiting for $3";; 2) echo "blocked: a dependency in $3 failed";; esac
  fi
}

case $mode in
submit)
  pool=${POOL_OPT:-main} gpus=1 after=- name="" exclusive=""
  while (( $# )); do
    case $1 in
      -g|--gpus) gpus=${2:-}; shift 2 ;;
      -a|--after) after=${2:-}; shift 2 ;;
      -p) pool=${2:-}; shift 2 ;;
      --name) name=${2:-}; shift 2 ;;
      --exclusive) exclusive="!"; shift ;;
      --) shift; break ;;
      -*) echo "error: unknown option $1 (see pool.sh with no arguments)"; exit 2 ;;
      *) break ;;
    esac
  done
  [[ -n $name ]] || { name=${1:-}; shift || true; }
  [[ ${1:-} == -- ]] && shift
  cmd="$*"
  [[ $name =~ ^[A-Za-z0-9._+-]+$ ]] || { echo "error: NAME must be letters, digits, . _ + -"; exit 2; }
  [[ $gpus =~ ^[0-9]+$ ]] || { echo "error: --gpus (-g) must be a number: how many GPUs the job gets"; exit 2; }
  [[ -n $cmd ]] || { echo "error: no COMMAND"; exit 2; }
  [[ $cmd == *$'\n'* ]] && { echo "error: COMMAND must be one line (put longer work in a script)"; exit 2; }
  mkdir -p "$POOL_DIR"; touch "$POOL_DIR/$pool.txt"
  if jobs_of "$pool" | awk '{print $1}' | grep -qxF "$name"; then echo "error: $name is already in pool $pool"; exit 1; fi
  printf '%s %s %s %s\n' "$name" "$gpus$exclusive" "$after" "$cmd" >> "$POOL_DIR/$pool.txt"
  echo "$(now) submit $name" >> "$POOL_DIR/$pool.events"; echo "submitted $name to pool $pool (gets $gpus GPU(s)${exclusive:+; exclusive: runs alone on its runner})"; exit 0 ;;
status)
  pool=${POOL_OPT:-${1:-main}}
  jobs_of "$pool" | while read -r name need after cmd; do
    [[ $need == *! ]] && need="${need%!},excl"
    printf "%-32s gpus>=%-2s %s\n" "$name" "$need" "$(state_of "$pool" "$name" "$after")"
  done
  [[ -e $POOL_DIR/$pool.stop ]] && echo "(stop file present: runners exit after their current job)"
  exit 0 ;;
watch)
  timeout=${1:?watch needs SECONDS}; pool=${POOL_OPT:-${2:-main}}; seen="$POOL_DIR/$pool.seen"; touch "$seen"; start=$(date +%s)
  while true; do
    total=0 settled=0 blocked=0
    while read -r name need after cmd; do
      total=$((total + 1)); c="$POOL_DIR/$pool.claims/$name"
      if [[ -f $c/exit ]]; then
        settled=$((settled + 1)); code=$(cat "$c/exit")
        if [[ $code != 0 ]] && ! grep -qxF "$name" "$seen"; then
          lf=$(job_log "$pool" "$name")
          echo "$name" >> "$seen"; echo "FAILED $name (exit $code) at $(now); last lines of ${lf:-its log}:"
          [[ -n $lf ]] && tail -5 "$lf" 2>/dev/null | cut -c1-240; exit 0
        fi
      elif [[ -d $c ]]; then
        age=$(hb_age "$c")
        if [[ -n $age ]] && (( age > HB_STALE )) && ! grep -qxF "orphan:$name" "$seen"; then
          echo "orphan:$name" >> "$seen"; echo "ORPHANED $name: no heartbeat for ${age}s at $(now) (runner or allocation gone)"; exit 0
        fi
        lf=$(job_log "$pool" "$name")
        if [[ -n $lf && -f $lf ]]; then
          age=$(( $(date +%s) - $(stat -c %Y "$lf") ))
          (( age > STALL )) && { echo "STALL $name: log silent for ${age}s at $(now)"; exit 0; }
        fi
      else
        deps "$pool" "$after"; [[ $? == 2 ]] && { settled=$((settled + 1)); blocked=$((blocked + 1)); }
      fi
    done < <(jobs_of "$pool")
    if (( total > 0 && settled == total )); then echo "DONE all $total jobs ($blocked blocked) at $(now)"; exit 0; fi
    (( $(date +%s) - start >= timeout )) && { echo "TIMEOUT ($settled/$total settled) at $(now)"; exit 0; }
    sleep 15
  done ;;
requeue)
  mode_q=normal; case ${1:-} in --dead) mode_q=dead; shift;; --force) mode_q=force; shift;; esac
  name=$1; pool=${POOL_OPT:-${2:-main}}; c="$POOL_DIR/$pool.claims/$name"
  [[ -d $c ]] || { echo "$name has not run; nothing to requeue"; exit 1; }
  if [[ ! -f $c/exit && $mode_q != force ]]; then
    age=$(hb_age "$c")
    if [[ $mode_q == normal ]]; then
      echo "$name has no exit file (running, or its runner died). If its allocation ended: requeue --dead $name"; exit 1
    elif [[ -z $age ]]; then
      echo "$name has no heartbeat record (claimed by an older pool.sh); check it is not running, then requeue --force $name"; exit 1
    elif (( age <= HB_STALE )); then
      echo "$name still has a fresh heartbeat (${age}s ago); it is running, not requeued"; exit 1
    fi
  fi
  # each run has its own time-stamped log, so nothing to move; a log from an older pool.sh (NAME.log) is kept aside
  [[ -f $LOG_DIR/$name.log ]] && mv "$LOG_DIR/$name.log" "$LOG_DIR/${name}_$(date -u +%Y%m%dT%H%M%SZ)-old.log"
  rm -rf "$c" "$POOL_DIR/$pool.ok/$name"
  [[ -f $POOL_DIR/$pool.seen ]] && { grep -vxF -e "$name" -e "orphan:$name" "$POOL_DIR/$pool.seen" > "$POOL_DIR/$pool.seen.tmp"; mv "$POOL_DIR/$pool.seen.tmp" "$POOL_DIR/$pool.seen"; }
  echo "$(now) requeue $name ($mode_q)" >> "$POOL_DIR/$pool.events"; echo "requeued $name"; exit 0 ;;
remove)
  name=$1; pool=${POOL_OPT:-${2:-main}}
  [[ -d $POOL_DIR/$pool.claims/$name ]] && { echo "$name has started; requeue or leave it"; exit 1; }
  awk -v n="$name" '$1 != n' "$POOL_DIR/$pool.txt" > "$POOL_DIR/$pool.txt.tmp" && mv "$POOL_DIR/$pool.txt.tmp" "$POOL_DIR/$pool.txt"
  echo "$(now) remove $name" >> "$POOL_DIR/$pool.events"; echo "removed $name"; exit 0 ;;
start)
  gpus="" pool=${POOL_OPT:-main} node="" force=0 share=--share slots=""
  while (( $# )); do
    case $1 in
      --node) node=${2:?--node needs a host}; shift 2 ;;
      --force) force=1; shift ;;
      --share) share=--share; shift ;;
      --whole) share=--whole; shift ;;
      --gpus) gpus=${2:-}; shift 2 ;;
      --slots) slots="--slots ${2:?--slots needs a number}"; [[ ${2} =~ ^[0-9]+$ ]] || { echo "error: --slots must be a number"; exit 2; }; shift 2 ;;
      *) if [[ -z $gpus ]]; then gpus=$1; else pool=$1; fi; shift ;;
    esac
  done
  [[ $gpus =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "error: GPU_LIST must be like 0 or 0,1,2,3"; exit 2; }
  self=$(readlink -f "$0")
  if [[ -n $node && $node != "$(hostname)" && $node != "$(hostname -s)" ]]; then
    exec ssh -o BatchMode=yes "$node" "cd $(printf %q "$PWD") && bash $(printf %q "$self") start $gpus $pool $( (( force )) && echo --force) $share $slots"
  fi
  host=$(hostname -s)
  if (( ! force )); then
    while read -r f h p q g s age m; do
      [[ $h == "$host" ]] && (( age <= HB_STALE )) || continue
      for x in ${gpus//,/ }; do
        [[ ,$g, == *,$x,* ]] && { echo "error: GPU $x is held by runner pid $p (pool $q, GPUs $g, since $s); --force to start anyway"; exit 1; }
      done
    done < <(runner_records)
    busy=$(busy_gpus "$gpus")
    [[ -z $busy ]] || { echo "error: GPU(s) $busy busy on $host (rocm-smi / nvidia-smi); --force to start anyway"; exit 1; }
  fi
  [[ -e $POOL_DIR/$pool.stop ]] && echo "note: stop file present for pool $pool; the runner would exit at once. Run: pool.sh unstop $pool" && exit 1
  mkdir -p "$POOL_DIR/runners"; log="$POOL_DIR/runners/${pool}_${host}_g${gpus//,/-}.log"
  setsid -f bash "$self" run "$gpus" "$pool" $share $slots >> "$log" 2>&1 < /dev/null
  for _ in $(seq 1 20); do
    while read -r f h p q g s age m; do
      if [[ $h == "$host" && $q == "$pool" && $g == "$gpus" ]] && (( age <= 5 )); then
        echo "runner started on $host GPUs $gpus pool $pool pid $p (log $log)"; exit 0
      fi
    done < <(runner_records "$pool")
    sleep 0.5
  done
  echo "error: no runner registered within 10 s; see $log"; tail -5 "$log" 2>/dev/null; exit 1 ;;
runners)
  pool=${POOL_OPT:-${1:-}} n=0
  while read -r f h p q g s age m; do
    n=$((n + 1))
    if (( age <= HB_STALE )); then printf "%-20s pool %-10s GPUs %-16s %-7s pid %-8s since %s\n" "$h" "$q" "$g" "$m" "$p" "$s"
    else printf "%-20s pool %-10s GPUs %-16s pid %-8s DEAD? no heartbeat for %ss (record %s)\n" "$h" "$q" "$g" "$p" "$age" "$f"; fi
  done < <(runner_records "$pool")
  (( n )) || echo "no runners${pool:+ in pool $pool}"
  exit 0 ;;
log)
  name=${1:?log needs a job NAME}; pool=${POOL_OPT:-${2:-main}}
  lf=$(job_log "$pool" "$name"); [[ -n $lf ]] || { echo "error: $name has no log yet (not started?)" >&2; exit 1; }
  echo "$lf"; exit 0 ;;
stop)   pool=${POOL_OPT:-${1:-main}}; touch "$POOL_DIR/$pool.stop"; echo "stop requested for pool $pool"; exit 0 ;;
unstop) pool=${POOL_OPT:-${1:-main}}; rm -f "$POOL_DIR/$pool.stop"; echo "stop file removed for pool $pool"; exit 0 ;;
run) ;;
*) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 2 ;;
esac

# run: the runner loop, on the compute node
gpus=${1:?GPU_LIST, e.g. 0,1}; pool=${POOL_OPT:-${2:-main}}; share=1 slots=0; shift; (( $# )) && [[ $1 != --* ]] && shift
while (( $# )); do
  case $1 in
    --whole) share=0; shift ;;
    --share) share=1; shift ;;
    --slots) slots=${2:?--slots needs a number}; shift 2 ;;
    *) shift ;;
  esac
done
[[ $slots =~ ^[0-9]+$ ]] || { echo "error: --slots must be a number"; exit 2; }
size=$(( $(echo "$gpus" | tr -cd ',' | wc -c) + 1 ))
mkdir -p "$POOL_DIR/$pool.claims" "$POOL_DIR/$pool.ok" "$POOL_DIR/runners" "$LOG_DIR"; touch "$POOL_DIR/$pool.txt"
ev() { echo "$(now) $*" | tee -a "$POOL_DIR/$pool.events"; }
mode=whole; (( share )) && mode=shared; (( share && slots )) && mode="shared,slots=$slots"
ev "runner start $(hostname) GPUs $gpus ($mode) pid $$"
rec="$POOL_DIR/runners/${pool}__$(hostname -s)__$$.runner"
echo "$(hostname -s) $$ $pool $gpus $(now) $mode" > "$rec"
( while kill -0 $$ 2>/dev/null && [[ -f $rec ]]; do touch "$rec"; sleep "$HB_EVERY"; done ) &
rhb=$!
trap 'kill $rhb 2>/dev/null; rm -f "$rec"' EXIT
run_job() {  # NAME GPU_LIST COUNT COMMAND: run one claimed job to its end, with a heartbeat, its log and exit record
  local name=$1 g=$2 n=$3 cmd=$4 me=$BASHPID c="$POOL_DIR/$pool.claims/$1" code hb lf
  lf="$LOG_DIR/${name}_$(date -u +%Y%m%dT%H%M%SZ).log"; echo "$lf" > "$c/log"
  echo "$(hostname) GPUs ${g:-none} since $(now)" > "$c/runner"
  ev "start $name on $(hostname) GPUs ${g:-none}"
  touch "$c/alive"
  ( while kill -0 "$me" 2>/dev/null && [[ ! -f $c/exit ]]; do touch "$c/alive" 2>/dev/null; sleep "$HB_EVERY"; done ) &
  hb=$!
  ( export CUDA_VISIBLE_DEVICES=$g HIP_VISIBLE_DEVICES=$g POOL_GPUS=$n POOL_JOB=$name
    [[ -n $SETUP ]] && eval "$SETUP"
    eval "$cmd" ) > "$lf" 2>&1 < /dev/null
  code=$?
  kill $hb 2>/dev/null; wait $hb 2>/dev/null
  [[ $code == 0 ]] && touch "$POOL_DIR/$pool.ok/$name"
  echo "$code" > "$c/exit"
  ev "end $name exit $code"
}
claim_next() {  # FREE_COUNT RUNNING_COUNT -> sets claimed, need, cmd, excl for the first queued job that may start now
  local name after rest n x
  claimed="" need="" cmd="" excl=0
  while read -r name n after rest; do
    [[ -d $POOL_DIR/$pool.claims/$name ]] && continue
    x=0; [[ $n == *! ]] && { x=1; n=${n%!}; }
    [[ $n =~ ^[0-9]+$ ]] && (( n <= size )) || continue
    deps "$pool" "$after" || continue
    if (( x )); then
      # exclusive: only on an empty runner; while it waits, nothing else starts, so it is not passed over forever
      (( $2 == 0 )) || return 1
    else
      (( n <= $1 )) || continue
    fi
    if mkdir "$POOL_DIR/$pool.claims/$name" 2>/dev/null; then claimed=$name need=$n cmd=$rest excl=$x; return 0; fi
  done < <(jobs_of "$pool")
  return 1
}
if (( ! share )); then
  # whole: one job at a time, and it gets all of this runner's GPUs
  while [[ ! -e $POOL_DIR/$pool.stop ]]; do
    if ! claim_next "$size" 0; then sleep 20; continue; fi
    run_job "$claimed" "$gpus" "$size" "$cmd"
  done
else
  # shared: jobs side by side, each given exactly the number of GPUs it asked for (-g), never a GPU in use; a finished
  # job's GPUs return to the free set. The first queued job that fits the free GPUs starts, so smaller jobs may start
  # before a larger one that is still waiting for enough GPUs.
  IFS=, read -r -a free <<< "$gpus"
  declare -A running=()   # pid -> "NAME EXCLUSIVE GPU_LIST"
  while true; do
    live=" $(jobs -pr | tr '\n' ' ') "
    for pid in "${!running[@]}"; do
      read -r jn jx jg <<< "${running[$pid]}"
      if [[ -f $POOL_DIR/$pool.claims/$jn/exit || $live != *" $pid "* ]]; then
        wait "$pid" 2>/dev/null
        [[ -n $jg ]] && IFS=, read -r -a back <<< "$jg" && free+=("${back[@]}")
        unset "running[$pid]"
      fi
    done
    mapfile -t free < <(printf '%s\n' "${free[@]}" | sed '/^$/d' | sort -n)
    if [[ -e $POOL_DIR/$pool.stop ]]; then
      (( ${#running[@]} )) || break
      sleep 2; continue
    fi
    excl_running=0
    for v in "${running[@]}"; do read -r _ jx _ <<< "$v"; (( jx )) && excl_running=1; done
    if (( ! excl_running )) && (( slots == 0 || ${#running[@]} < slots )) && claim_next "${#free[@]}" "${#running[@]}"; then
      jg=$(IFS=,; echo "${free[*]:0:$need}")
      free=("${free[@]:$need}")
      run_job "$claimed" "$jg" "$need" "$cmd" &
      running[$!]="$claimed $excl $jg"
      continue
    fi
    if (( ${#running[@]} )); then sleep 3; else sleep 20; fi
  done
fi
ev "runner stop $(hostname) GPUs $gpus (stop file)"
