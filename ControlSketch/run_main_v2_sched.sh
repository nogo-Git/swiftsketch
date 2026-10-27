#!/usr/bin/env bash
# Scheduler for run_main_v2_dist.sh (the main table with the v2 tables and + geometry;
# a copy of run_review_sched.sh with the conditions, the paths and the pool changed):
# every $INTERVAL s (default 300) it scans every
# GPU of every host in $HOSTS and
#
#   1. logs each GPU: model, memory, compute processes and their owners
#      ($DIST/scan.log; one line per GPU per scan);
#   2. on a GPU where my worker runs and someone else's process appears, writes
#      $DIST/vacate/<uuid>: the worker finishes the run in progress, claims
#      nothing more and exits; its remaining jobs stay in the queue for the
#      other workers. Nobody else's process is ever touched;
#   3. releases claims whose worker is gone (no `done`, pid not alive) to
#      $DIST/stale/, so the run is taken again (resume after a stop);
#   4. starts a worker on a GPU of the pool ($POOL: "host uuid" per line, the
#      GPUs that passed the reproducibility host check, fastest first) that was
#      free on two scans in a row - no compute process of anyone, < 1 GiB used -
#      while fewer than $MAX_GPUS GPUs are in use and unclaimed jobs remain;
#   5. once all $runs_per_cond runs of a condition are done, evaluates it
#      (tools/run_main_v2_eval.sh) on a pool GPU that is free the same way; the
#      evaluation counts towards $MAX_GPUS, and if all are taken, one worker
#      is asked (drain/<uuid>) to stop after its current run to make room.
#
# One line per event goes to stdout ($DIST/sched.events). $DIST/STOP stops
# workers and this loop (after the evaluations already started).
#
# Usage: CODE_COMMIT=... setsid nohup ControlSketch/run_main_v2_sched.sh >> $DIST/sched.events 2>&1 < /dev/null &
set -uo pipefail

CODE_COMMIT=${CODE_COMMIT:?set CODE_COMMIT}
main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
cs="$main_repo/ControlSketch"
review_base="${MAIN_V2_BASE:-$main_repo/outputs/main_v2}"
dist="$review_base/dist"
pool="${POOL:-$cs/output_v2_logs/dist/gpu_pool_20261026_v2.txt}"
hosts=(${HOSTS:-npalgpu01 npalgpu02 npalgpu03 npalgpu07 npalgpu08 npalgpu09})
max_gpus=${MAX_GPUS:-10}
interval=${INTERVAL:-300}
conds=(V2_n16_s0 V2_n16_s1 V2_n16_s2 V2_n24_s0 V2_n24_s1 V2_n24_s2 V2_n32_s0 V2_n32_s1 V2_n32_s2 KMgeoV2_n16_s0)
runs_per_cond=50
mkdir -p "$dist"/{claims,vacate,drain,stale,eval}
declare -A streak

stamp() { date '+%m-%d %H:%M:%S'; }
event() { echo "$(stamp) $*"; }

# One line per GPU: "host uuid used_MiB model|users" (users: owners of the compute
# processes, "-" if none), then "MINE host uuid pid" for each of my workers.
scan_host() {
    timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=10 "$1" '
        nvidia-smi --query-gpu=uuid,memory.used,name --format=csv,noheader,nounits 2>/dev/null \
          | grep "^GPU-" > /tmp/.mainv2_gpus.$$
        nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null \
          | while IFS=", " read -r u p; do echo "$u $(ps -o user= -p "$p" 2>/dev/null || echo ?)"; done > /tmp/.mainv2_apps.$$
        while IFS=", " read -r u m name; do
            users=$(awk -v u="$u" "\$1==u{print \$2}" /tmp/.mainv2_apps.$$ | sort | uniq -c | awk "{printf \"%s%sx%s\", s, \$2, \$1; s=\",\"}")
            echo "GPU $(hostname) $u $m ${name// /_}|${users:--}"
        done < /tmp/.mainv2_gpus.$$
        rm -f /tmp/.mainv2_gpus.$$ /tmp/.mainv2_apps.$$
        pgrep -u "$USER" -f "run_main_v2_dist[.]sh worker GPU-" | while read -r p; do
            u=$(tr "\0" " " < /proc/$p/cmdline | grep -o "GPU-[0-9a-f]\{8\}-[0-9a-f-]*"); echo "MINE $(hostname) $u $p"
        done
        pgrep -u "$USER" -f "run_main_v2_eval[.]sh [A-Za-z0-9_]* GPU-" | while read -r p; do
            u=$(tr "\0" " " < /proc/$p/cmdline | grep -o "GPU-[0-9a-f]\{8\}-[0-9a-f-]*"); echo "EVAL $(hostname) $u $p"
        done' < /dev/null 2>/dev/null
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

    # 5. evaluation of finished conditions
    for c in "${conds[@]}"; do
        [[ -e "$dist/eval/$c.done" || -e "$dist/eval/$c.started" ]] && continue
        (( $(done_count "$c") >= runs_per_cond )) || continue
        (( stop )) && continue
        pick=$(echo "$free_gpus" | head -1)
        if [[ -n "$pick" ]] && (( n_in_use < max_gpus )); then
            read -r h u <<< "$pick"
            timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "cd $main_repo && setsid nohup tools/run_main_v2_eval.sh $c $u \
                >> $dist/eval/$c.log 2>&1 < /dev/null &" < /dev/null
            echo "$h $u $(stamp)" > "$dist/eval/$c.started"
            event "EVAL_START $c on $h $u"
            free_gpus=$(echo "$free_gpus" | grep -v "$u"); n_in_use=$((n_in_use + 1))
        elif [[ -z "$(ls "$dist"/drain 2>/dev/null)" ]] && [[ -n "$mine" ]]; then
            read -r h u p <<< "$(echo "$mine" | head -1)"
            touch "$dist/drain/$u" "$dist/vacate/$u"
            event "DRAIN $h $u: stop after the current run, to make room for the evaluation of $c"
        fi
        break   # one evaluation at a time
    done

    # 4. new workers
    left=$(unclaimed)
    if (( ! stop && left > 0 )); then
        while read -r h u; do
            [[ -z "$u" ]] && continue
            (( n_in_use >= max_gpus )) && break
            # leave a drained GPU's slot for the evaluation
            [[ -n "$(ls "$dist"/drain 2>/dev/null)" ]] && (( n_in_use >= max_gpus - 1 )) && break
            timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "cd $cs && CODE_COMMIT=$CODE_COMMIT setsid nohup ./run_main_v2_dist.sh worker $u \
                >> $dist/worker_${h}_$u.log 2>&1 < /dev/null &" < /dev/null
            event "WORKER_START $h $u (in use $((n_in_use + 1))/$max_gpus, unclaimed $left)"
            streak[$u]=0; n_in_use=$((n_in_use + 1))
        done <<< "$free_gpus"
    fi

    n_done=$(ls -d "$dist"/claims/*/done 2>/dev/null | wc -l)
    echo "$ts in_use=$n_in_use done=$n_done unclaimed=$left workers=$(echo "$mine" | awk 'NF{print $2}' | sort -u | grep -c .) evals=$(echo "$evals" | awk 'NF{print $2}' | sort -u | grep -c .)" \
        >> "$dist/sched.log"
    all_eval=1; for c in "${conds[@]}"; do [[ -e "$dist/eval/$c.done" ]] || all_eval=0; done
    (( all_eval )) && { event "ALL CONDITIONS RUN AND EVALUATED"; exit 0; }
    (( stop )) && [[ -z "$mine" && -z "$evals" ]] && { event "STOP file, nothing running; scheduler exits"; exit 0; }
    sleep "$interval"
done
