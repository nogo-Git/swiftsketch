#!/usr/bin/env bash
# Scheduler for run_teacher_v2_dist.sh (teacher data with the v2 tables, n = 16; a copy
# of run_main_v2_sched.sh without the evaluation step): every $INTERVAL s (default 300)
# it scans every GPU of every host in $HOSTS and
#
#   1. logs each GPU: model, memory, compute processes and their owners
#      ($DIST/scan.log; one line per GPU per scan);
#   2. on a GPU where my worker runs and someone else's process appears, writes
#      $DIST/vacate/<uuid>: the worker finishes the job in progress, claims
#      nothing more and exits; its remaining jobs stay in the queue for the
#      other workers. Nobody else's process is ever touched;
#   3. releases claims whose worker is gone (no `done`, pid not alive) to
#      $DIST/stale/, so the job is taken again (resume after a stop);
#   4. starts a worker on a GPU of the pool ($POOL: "host uuid" per line, the
#      GPUs that passed the reproducibility host check, fastest first) that was
#      free on two scans in a row - no compute process of anyone, < 1 GiB used -
#      while fewer than $MAX_GPUS GPUs are in use and unclaimed jobs remain.
#
# One line per event goes to stdout ($DIST/sched.events), with SAM3_ALL_DONE,
# T16_600_DONE and ALL_DONE when those points are reached. $DIST/STOP stops workers
# and this loop.
#
# Usage: CODE_COMMIT=... setsid nohup ControlSketch/run_teacher_v2_sched.sh >> $DIST/sched.events 2>&1 < /dev/null &
set -uo pipefail

CODE_COMMIT=${CODE_COMMIT:?set CODE_COMMIT}
main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
cs="$main_repo/ControlSketch"
review_base="${TEACHER_V2_BASE:-$main_repo/outputs/teacher_v2}"
dist="$review_base/dist"
pool="${POOL:-$cs/output_v2_logs/dist/gpu_pool_20261026_v2.txt}"
hosts=(${HOSTS:-npalgpu01 npalgpu02 npalgpu03 npalgpu07 npalgpu08 npalgpu09})
max_gpus=${MAX_GPUS:-10}
interval=${INTERVAL:-300}
mkdir -p "$dist"/{claims,vacate,drain,stale,marks}
declare -A streak

stamp() { date '+%m-%d %H:%M:%S'; }
event() { echo "$(stamp) $*"; }

# One line per GPU: "host uuid used_MiB model|users" (users: owners of the compute
# processes, "-" if none), then "MINE host uuid pid" for each of my workers.
scan_host() {
    timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=10 "$1" '
        nvidia-smi --query-gpu=uuid,memory.used,name --format=csv,noheader,nounits 2>/dev/null \
          | grep "^GPU-" > /tmp/.teacherv2_gpus.$$
        nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null \
          | while IFS=", " read -r u p; do echo "$u $(ps -o user= -p "$p" 2>/dev/null || echo ?)"; done > /tmp/.teacherv2_apps.$$
        while IFS=", " read -r u m name; do
            users=$(awk -v u="$u" "\$1==u{print \$2}" /tmp/.teacherv2_apps.$$ | sort | uniq -c | awk "{printf \"%s%sx%s\", s, \$2, \$1; s=\",\"}")
            echo "GPU $(hostname) $u $m ${name// /_}|${users:--}"
        done < /tmp/.teacherv2_gpus.$$
        rm -f /tmp/.teacherv2_gpus.$$ /tmp/.teacherv2_apps.$$
        pgrep -u "$USER" -f "run_teacher_v2_dist[.]sh worker GPU-" | while read -r p; do
            u=$(tr "\0" " " < /proc/$p/cmdline | grep -o "GPU-[0-9a-f]\{8\}-[0-9a-f-]*"); echo "MINE $(hostname) $u $p"
        done
        ' < /dev/null 2>/dev/null
}

unclaimed() {
    cut -d'|' -f2,8 "$dist/jobs.txt" | while IFS='|' read -r tag t; do
        [[ -d "$dist/claims/${tag}__$(basename "$t" .npz)" ]] || echo x
    done | wc -l
}
done_count() { ls -d "$dist"/claims/"$1"__*/done 2>/dev/null | wc -l; }

while true; do
    scan=""
    for h in "${hosts[@]}"; do
        out=$(scan_host "$h") || { event "SCAN_FAILED $h"; continue; }
        scan+="$out"$'\n'
    done
    ts=$(stamp)
    echo "$scan" | awk -v ts="$ts" '$1=="GPU"{print ts, $2, $3, $4"MiB", $5}' >> "$dist/scan.log"
    mine=$(echo "$scan" | awk '$1=="MINE"{print $2, $3, $4}')
    evals=$(echo "$scan" | awk '$1=="EVAL"{print $2, $3, $4}')
    in_use=$( { echo "$mine"; echo "$evals"; } | awk 'NF{print $2}' | sort -u)
    n_in_use=$(echo "$in_use" | grep -c .)

    # 2. someone else on a GPU I use
    while read -r h u used info; do
        [[ -z "$u" ]] && continue
        echo "$in_use" | grep -qx "$u" || continue
        others=$(echo "${info#*|}" | tr ',' '\n' | grep -v "^${USER}x[0-9]*$\|^-$" | paste -sd,)
        if [[ -n "$others" && ! -e "$dist/vacate/$u" ]]; then
            touch "$dist/vacate/$u"
            event "OTHER_USER_ON_MY_GPU $h $u $others -> vacate after the current run"
        fi
    done < <(echo "$scan" | awk '$1=="GPU"{print $2, $3, $4, $5}')

    # 3. claims without `done` whose worker is gone
    for claim in "$dist"/claims/*/; do
        claim=${claim%/}
        [[ -e "$claim/done" || ! -s "$claim/info" ]] && continue
        ch=$(sed -n 's/^host=//p' "$claim/info"); cp_=$(sed -n 's/^pid=//p' "$claim/info")
        echo "$scan" | grep -q "^GPU $ch " || continue          # host not scanned: unknown
        if ! echo "$mine" | awk -v h="$ch" -v p="$cp_" '$1==h && $3==p{f=1} END{exit !f}'; then
            mv "$claim" "$dist/stale/$(basename "$claim").$(date +%s)"
            event "RELEASED stale claim $(basename "$claim") (worker $ch:$cp_ gone)"
        fi
    done

    # free-streak of every pool GPU without a worker or evaluation of mine
    while read -r h u; do
        [[ -z "$u" || "$h" == \#* ]] && continue
        row=$(echo "$scan" | awk -v u="$u" '$1=="GPU" && $3==u')
        used=$(echo "$row" | awk '{print $4}'); users=$(echo "$row" | awk '{print $5}'); users=${users#*|}
        if [[ -n "$row" && "$used" =~ ^[0-9]+$ ]] && (( used < 1024 )) && [[ "$users" == "-" ]] \
                && ! echo "$in_use" | grep -qx "$u"; then
            streak[$u]=$(( ${streak[$u]:-0} + 1 ))
        else
            streak[$u]=0
        fi
        # a vacated GPU may be used again once it has been free twice
        (( ${streak[$u]} >= 2 )) && [[ -e "$dist/vacate/$u" ]] && rm -f "$dist/vacate/$u" "$dist/drain/$u"
    done < "$pool"
    free_gpus=$(while read -r h u; do
                    [[ -n "$u" && "$h" != \#* ]] && (( ${streak[$u]:-0} >= 2 )) \
                        && [[ ! -e "$dist/vacate/$u" ]] && echo "$h $u"
                done < "$pool")

    stop=0; [[ -e "$dist/STOP" ]] && stop=1

    # 4. new workers
    left=$(unclaimed)
    if (( ! stop && left > 0 )); then
        while read -r h u; do
            [[ -z "$u" ]] && continue
            (( n_in_use >= max_gpus )) && break
            timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "cd $cs && CODE_COMMIT=$CODE_COMMIT setsid nohup ./run_teacher_v2_dist.sh worker $u \
                >> $dist/worker_${h}_$u.log 2>&1 < /dev/null &" < /dev/null
            event "WORKER_START $h $u (in use $((n_in_use + 1))/$max_gpus, unclaimed $left)"
            streak[$u]=0; n_in_use=$((n_in_use + 1))
        done <<< "$free_gpus"
    fi

    n_done=$(ls -d "$dist"/claims/*/done 2>/dev/null | wc -l)
    echo "$ts in_use=$n_in_use done=$n_done unclaimed=$left workers=$(echo "$mine" | awk 'NF{print $2}' | sort -u | grep -c .) evals=$(echo "$evals" | awk 'NF{print $2}' | sort -u | grep -c .)" \
        >> "$dist/sched.log"
    n_sam3=$(ls -d "$dist"/claims/sam3__*/done 2>/dev/null | wc -l)
    n_t16=$(ls -d "$dist"/claims/T16_s0__*/done 2>/dev/null | wc -l)
    n_jobs=$(wc -l < "$dist/jobs.txt")
    mark() { [[ -e "$dist/marks/$1" ]] || { touch "$dist/marks/$1"; event "$1 (sam3 $n_sam3, T16 $n_t16)"; }; }
    (( n_sam3 >= n_jobs / 2 )) && mark SAM3_ALL_DONE
    (( n_t16 >= 600 )) && mark T16_600_DONE
    (( n_done >= n_jobs )) && { mark ALL_DONE; exit 0; }
    (( stop )) && [[ -z "$mine" ]] && { event "STOP file, nothing running; scheduler exits"; exit 0; }
    sleep "$interval"
done
