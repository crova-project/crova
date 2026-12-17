#!/bin/bash
# pool.sh: a file-based GPU job queue for an allocated node (Slurm or not). Runners, one per GPU group, keep taking
# jobs from a plain text file until told to stop, so GPUs stay busy after you log out. Plain bash, no daemon,
# no database; several runners on several nodes can share one queue on a shared filesystem.
# Adapted from Akhmed Sakip's tools/sft_rho/pool_runner.sh (copus-megatron).
#
# Run every command from the project root (the folder that holds .pool/). POOL defaults to "main".
#   pool.sh submit [-p POOL] [-g GPUS] [-a AFTER] NAME 'COMMAND'   add a job (GPUS default 1, AFTER default -)
#   pool.sh status [POOL]                one line per job: queued / waiting / blocked / RUNNING / ORPHANED /
#                                        done exit N (ORPHANED = claimed, no exit, heartbeat stopped)
#   pool.sh watch SECONDS [POOL]         return at the first event: a failure, a stalled log, all done, timeout
#   pool.sh requeue [--dead|--force] NAME [POOL]   run a finished or failed job again; --dead also frees a job
#                                        whose runner died (allocation ended: no heartbeat for $HB_STALE s);
#                                        --force skips every check. The old log is kept as NAME.<time>.log
#   pool.sh remove NAME [POOL]           drop a job that has not started
#   pool.sh stop [POOL]                  runners exit after their current job (pool.sh unstop POOL to undo)
#   pool.sh run GPU_LIST [POOL]          the runner loop; start it detached on the compute node:
#       ssh NODE "cd /path/to/project && setsid -f bash tools/pool.sh run 0,1 main \
#                 >> .pool/runners/main_NODE_g0-1.log 2>&1 < /dev/null"
#     (ssh into a node where you hold a Slurm job lands inside that job. Don't start runners under srun: Slurm
#     kills a step's processes when the step ends.) One runner per GPU group; the number of runners is the limit
#     on parallel jobs.
#
# Queue file .pool/POOL.txt, one job per line, in priority order (blank lines and # comments skipped):
#   NAME  GPUS  AFTER  COMMAND...
#   GPUS    smallest GPU group that may run it; a runner takes the first job with GPUS <= its group size and gives
#           it all its GPUs (CUDA_VISIBLE_DEVICES = HIP_VISIBLE_DEVICES = the list, POOL_GPUS = count, POOL_JOB)
#   AFTER   "-", or comma-separated conditions that must all hold:
#             ok:NAME    job NAME finished with exit 0  (if it failed, this job is "blocked" until requeued)
#             done:NAME  job NAME finished, any exit code
#             a path or glob (relative to the project root) that exists
# Records: .pool/POOL.claims/NAME/{runner,alive,exit} (alive = heartbeat, touched every 30 s while the job
# runs), .pool/POOL.ok/NAME on success, .pool/POOL.events (one line per
# start/end), job output in $LOG_DIR/NAME.log. A claim is an atomic mkdir, safe across nodes on NFS.
#
# Optional project settings in .pool/config.sh (sourced by every command):
#   SETUP="source env.sh"    run in the job's shell before COMMAND (its output goes to the job log)
#   LOG_DIR=.pool/logs       where NAME.log goes
#   STALL=2400               seconds of log silence that `watch` reports as a stall
#   HB_STALE=180             seconds without a heartbeat after which a claimed job counts as orphaned
# Stop runners with `pool.sh stop`, not kill: a killed runner leaves its job orphaned.
set -o pipefail
POOL_DIR=${POOL_DIR:-.pool}
SETUP="" LOG_DIR="$POOL_DIR/logs" STALL=2400 HB_STALE=180
[[ -f $POOL_DIR/config.sh ]] && source "$POOL_DIR/config.sh"
HB_EVERY=${HB_EVERY:-30}; (( HB_STALE < 3 * HB_EVERY )) && HB_STALE=$(( 3 * HB_EVERY ))  # never call a live job orphaned
mode=${1:-}; shift || true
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
  pool=main gpus=1 after=-
  while getopts "p:g:a:" o; do case $o in p) pool=$OPTARG;; g) gpus=$OPTARG;; a) after=$OPTARG;; *) exit 2;; esac; done
  shift $((OPTIND - 1)); name=${1:-}; shift || true; cmd="$*"
  [[ $name =~ ^[A-Za-z0-9._+-]+$ ]] || { echo "error: NAME must be letters, digits, . _ + -"; exit 2; }
  [[ $gpus =~ ^[0-9]+$ ]] || { echo "error: -g must be a number"; exit 2; }
  [[ -n $cmd ]] || { echo "error: no COMMAND"; exit 2; }
  [[ $cmd == *$'\n'* ]] && { echo "error: COMMAND must be one line (put longer work in a script)"; exit 2; }
  mkdir -p "$POOL_DIR"; touch "$POOL_DIR/$pool.txt"
  if jobs_of "$pool" | awk '{print $1}' | grep -qxF "$name"; then echo "error: $name is already in pool $pool"; exit 1; fi
  printf '%s %s %s %s\n' "$name" "$gpus" "$after" "$cmd" >> "$POOL_DIR/$pool.txt"
  echo "$(now) submit $name" >> "$POOL_DIR/$pool.events"; echo "submitted $name to pool $pool"; exit 0 ;;
status)
  pool=${1:-main}
  jobs_of "$pool" | while read -r name need after cmd; do
    printf "%-32s gpus>=%-2s %s\n" "$name" "$need" "$(state_of "$pool" "$name" "$after")"
  done
  [[ -e $POOL_DIR/$pool.stop ]] && echo "(stop file present: runners exit after their current job)"
  exit 0 ;;
watch)
  timeout=$1; pool=${2:-main}; seen="$POOL_DIR/$pool.seen"; touch "$seen"; start=$(date +%s)
  while true; do
    total=0 settled=0 blocked=0
    while read -r name need after cmd; do
      total=$((total + 1)); c="$POOL_DIR/$pool.claims/$name"
      if [[ -f $c/exit ]]; then
        settled=$((settled + 1)); code=$(cat "$c/exit")
        if [[ $code != 0 ]] && ! grep -qxF "$name" "$seen"; then
          echo "$name" >> "$seen"; echo "FAILED $name (exit $code) at $(now); last lines of $LOG_DIR/$name.log:"
          tail -5 "$LOG_DIR/$name.log" 2>/dev/null | cut -c1-240; exit 0
        fi
      elif [[ -d $c ]]; then
        age=$(hb_age "$c")
        if [[ -n $age ]] && (( age > HB_STALE )) && ! grep -qxF "orphan:$name" "$seen"; then
          echo "orphan:$name" >> "$seen"; echo "ORPHANED $name: no heartbeat for ${age}s at $(now) (runner or allocation gone)"; exit 0
        fi
        if [[ -f $LOG_DIR/$name.log ]]; then
          age=$(( $(date +%s) - $(stat -c %Y "$LOG_DIR/$name.log") ))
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
  name=$1; pool=${2:-main}; c="$POOL_DIR/$pool.claims/$name"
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
  [[ -f $LOG_DIR/$name.log ]] && mv "$LOG_DIR/$name.log" "$LOG_DIR/$name.$(date -u +%Y%m%dT%H%M%S).log"
  rm -rf "$c" "$POOL_DIR/$pool.ok/$name"
  [[ -f $POOL_DIR/$pool.seen ]] && { grep -vxF -e "$name" -e "orphan:$name" "$POOL_DIR/$pool.seen" > "$POOL_DIR/$pool.seen.tmp"; mv "$POOL_DIR/$pool.seen.tmp" "$POOL_DIR/$pool.seen"; }
  echo "$(now) requeue $name ($mode_q)" >> "$POOL_DIR/$pool.events"; echo "requeued $name"; exit 0 ;;
remove)
  name=$1; pool=${2:-main}
  [[ -d $POOL_DIR/$pool.claims/$name ]] && { echo "$name has started; requeue or leave it"; exit 1; }
  awk -v n="$name" '$1 != n' "$POOL_DIR/$pool.txt" > "$POOL_DIR/$pool.txt.tmp" && mv "$POOL_DIR/$pool.txt.tmp" "$POOL_DIR/$pool.txt"
  echo "$(now) remove $name" >> "$POOL_DIR/$pool.events"; echo "removed $name"; exit 0 ;;
stop)   pool=${1:-main}; touch "$POOL_DIR/$pool.stop"; echo "stop requested for pool $pool"; exit 0 ;;
unstop) pool=${1:-main}; rm -f "$POOL_DIR/$pool.stop"; echo "stop file removed for pool $pool"; exit 0 ;;
run) ;;
*) sed -n '2,41p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac

# run: the runner loop, on the compute node
gpus=${1:?GPU_LIST, e.g. 0,1}; pool=${2:-main}
size=$(( $(echo "$gpus" | tr -cd ',' | wc -c) + 1 ))
mkdir -p "$POOL_DIR/$pool.claims" "$POOL_DIR/$pool.ok" "$POOL_DIR/runners" "$LOG_DIR"; touch "$POOL_DIR/$pool.txt"
ev() { echo "$(now) $*" | tee -a "$POOL_DIR/$pool.events"; }
ev "runner start $(hostname) GPUs $gpus pid $$"
while [[ ! -e $POOL_DIR/$pool.stop ]]; do
  claimed="" cmd=""
  while read -r name need after rest; do
    [[ -d $POOL_DIR/$pool.claims/$name ]] && continue
    [[ $need =~ ^[0-9]+$ ]] && (( need <= size )) || continue
    deps "$pool" "$after" || continue
    if mkdir "$POOL_DIR/$pool.claims/$name" 2>/dev/null; then claimed=$name; cmd=$rest; break; fi
  done < <(jobs_of "$pool")
  if [[ -z $claimed ]]; then sleep 20; continue; fi
  echo "$(hostname) GPUs $gpus since $(now)" > "$POOL_DIR/$pool.claims/$claimed/runner"
  ev "start $claimed on $(hostname) GPUs $gpus"
  hbf="$POOL_DIR/$pool.claims/$claimed/alive"; touch "$hbf"
  ( while kill -0 $$ 2>/dev/null && [[ ! -f ${hbf%/alive}/exit ]]; do touch "$hbf" 2>/dev/null; sleep $HB_EVERY; done ) &
  hb=$!
  ( export CUDA_VISIBLE_DEVICES=$gpus HIP_VISIBLE_DEVICES=$gpus POOL_GPUS=$size POOL_JOB=$claimed
    [[ -n $SETUP ]] && eval "$SETUP"
    eval "$cmd" ) > "$LOG_DIR/$claimed.log" 2>&1 < /dev/null
  code=$?
  kill $hb 2>/dev/null; wait $hb 2>/dev/null
  [[ $code == 0 ]] && touch "$POOL_DIR/$pool.ok/$claimed"
  echo "$code" > "$POOL_DIR/$pool.claims/$claimed/exit"
  ev "end $claimed exit $code"
done
ev "runner stop $(hostname) GPUs $gpus (stop file)"
