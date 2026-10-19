#!/usr/bin/env bash
# Scheduler for run_slides_mid2_snapshots.sh: keeps at most MAX_GPUS workers on
# free GPUs and, every INTERVAL seconds (5 min), checks every GPU of the pool.
#
#   - a GPU of one of my workers on which a process of another user appears
#     gets $DIST/vacate/<uuid>: the worker finishes the run in progress and
#     exits, and the GPU is not used again by this scheduler
#   - while unclaimed jobs remain, a free GPU of the pool (no compute process,
#     < 1 GiB used, not vacated) gets a new worker (ANY_MODEL=1), up to MAX_GPUS
#   - claims of dead workers are released (`release`), so the run is redone
#   - it stops once every job has a `done`
#
# Other users' processes and files are only listed, never touched.
#
# Usage: run_slides_mid2_sched.sh POOL_FILE      POOL lines: host uuid (in order of preference)
set -uo pipefail

self_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
dist="$main_repo/outputs/slides_mid2/dist"
runner="$self_dir/run_slides_mid2_snapshots.sh"
pool=$1
max_gpus=${MAX_GPUS:-10}
interval=${INTERVAL:-300}
me=$(id -un)
mkdir -p "$dist/vacate" "$dist/workers"

stamp() { date '+%m-%d %H:%M:%S'; }
log() { echo "$(stamp) $*" | tee -a "$dist/sched.log"; }
remote() { timeout 30 ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$1" "$2" 2>/dev/null; }

# host -> lines "uuid used_mib" and "app uuid pid user"
host_state() {
    remote "$1" 'nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | tr -d " " | tr , " ";
        nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | tr -d " " |
        while IFS=, read -r u p; do echo "app $u $p $(ps -o user= -p "$p" 2>/dev/null || echo ?)"; done'
}

worker_alive() {   # workers/<uuid> holds "host pid"
    local h pid; read -r h pid < "$1"
    remote "$h" "kill -0 $pid"
}

jobs_total() { wc -l < "$dist/jobs.txt"; }
jobs_done() { ls "$dist"/claims/*/done 2>/dev/null | wc -l; }
jobs_unclaimed() {
    local n=0 tag m c target
    while IFS='|' read -r tag m c target; do
        [[ -d "$dist/claims/${tag}__$(basename "$target" .npz)" ]] || n=$((n + 1))
    done < "$dist/jobs.txt"
    echo $n
}

launch() {   # host uuid
    local h=$1 uuid=$2 pid
    pid=$(remote "$h" "cd $self_dir && ANY_MODEL=1 nohup $runner worker $uuid \
        >> $dist/worker_${h}_$uuid.log 2>&1 < /dev/null & echo \$!")
    [[ "$pid" =~ ^[0-9]+$ ]] || { log "LAUNCH_FAILED $h $uuid"; return 1; }
    echo "$h $pid" > "$dist/workers/$uuid"
    log "LAUNCH $h $uuid pid=$pid"
}

while true; do
    [[ -e "$dist/STOP" ]] && { log "STOP file"; break; }
    "$runner" release | while read -r line; do log "$line"; done
    declare -A state=()
    for h in $(awk '{print $1}' "$pool" | sort -u); do state[$h]=$(host_state "$h"); done
    active=0
    for f in "$dist"/workers/*; do
        [[ -e "$f" ]] || continue
        uuid=$(basename "$f"); read -r h pid < "$f"
        if ! worker_alive "$f"; then
            log "WORKER_EXITED $h $uuid ($(tail -1 "$dist/worker_${h}_$uuid.log" 2>/dev/null))"
            mkdir -p "$dist/workers_done"; mv "$f" "$dist/workers_done/$uuid.$(date +%s)"
            continue
        fi
        active=$((active + 1))
        others=$(grep "^app $uuid " <<< "${state[$h]}" | awk -v me="$me" '$4 != me')
        if [[ -n "$others" && ! -e "$dist/vacate/$uuid" ]]; then
            echo "$(stamp) $others" > "$dist/vacate/$uuid"
            log "OTHER_USER on $h $uuid: $(tr '\n' ';' <<< "$others") -> vacate after the current run"
        fi
    done
    done_n=$(jobs_done); total=$(jobs_total); unclaimed=$(jobs_unclaimed)
    log "status done=$done_n/$total unclaimed=$unclaimed workers=$active"
    (( done_n >= total )) && { log "ALL_DONE"; break; }
    while read -r h uuid; do
        (( active >= max_gpus || unclaimed <= 0 )) && break
        [[ -z "$h" || "$h" == \#* ]] && continue
        [[ -e "$dist/workers/$uuid" || -e "$dist/vacate/$uuid" ]] && continue
        used=$(awk -v u="$uuid" '$1 == u {print $2}' <<< "${state[$h]}")
        [[ "$used" =~ ^[0-9]+$ ]] && (( used < 1024 )) || continue
        grep -q "^app $uuid " <<< "${state[$h]}" && continue
        launch "$h" "$uuid" && { active=$((active + 1)); unclaimed=$((unclaimed - 1)); }
    done < "$pool"
    unset state
    sleep "$interval"
done
