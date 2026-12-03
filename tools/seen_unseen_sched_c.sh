#!/usr/bin/env bash
# Scheduler of tools/seen_unseen_v2_dist.sh (Seen / Unseen large evaluation), a copy of
# tools/run_opt_compare_sched.sh with these changes: the dist directory is $SUL_BASE/dist, the
# worker is tools/seen_unseen_v2_dist.sh, no start condition, the pool is the GPUs that passed the
# one-image check (hostcheck_pass_20261026_v3.txt), and the limit counts every GPU on which any
# process of mine runs (other schedulers, evaluations), so that at most $MAX_GPUS (10) are mine
# in all; starting workers is serialised with flock on outputs/seen_unseen_large/gpu.lock.
#
# Version b (12/3): starts tools/seen_unseen_v2_dist_b.sh (see there: infra, partial, reserve,
# unseen); counts the workers of both versions; never starts a worker on a GPU of dist/reserve/
# (lent to the Unseen generation by tools/seen_unseen_gen_sched_b.sh, which removes the file when
# the 800 images and their SAM3 are done); moves the attempts of failures that took more than
# RUN_TIMEOUT + INFRA_MARGIN s (the worker log's FAILED line, also of version-a workers) to dist/infra/,
# where they do not count as attempts.
#
# Version c (12/3): starts tools/seen_unseen_v2_dist_c.sh. Slots on a 48 GB GPU (A6000, RTX6000Ada of the
# pool) from the file $dist/slots48: "test" -> the next worker started on a 48 GB GPU gets SLOTS=2 and the
# file becomes "1" (the trial of 2 runs at once; decided by hand afterwards); "2" -> every new worker on a
# 48 GB GPU gets SLOTS=2; missing or "1" -> 1. Running workers are never stopped for a new version.
#
# Usage: SUL_BASE=... MAX_GPUS=10 setsid nohup tools/seen_unseen_sched_c.sh >> $SUL_BASE/dist/sched.events 2>&1 < /dev/null &
set -uo pipefail

base="${SUL_BASE:?set SUL_BASE}"
main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
cs="$main_repo/ControlSketch"
review_base="$base"
dist="$review_base/dist"
lock="$main_repo/outputs/seen_unseen_large/gpu.lock"
pool="${POOL:-$cs/output_v2_logs/dist/hostcheck_pass_20261026_v3.txt}"
hosts=(${HOSTS:-npalgpu01 npalgpu02 npalgpu03 npalgpu07 npalgpu08 npalgpu09})
max_gpus=${MAX_GPUS:-10}
interval=${INTERVAL:-300}
mkdir -p "$dist"/{claims,vacate,drain,stale,marks,reserve,infra}
declare -A streak

stamp() { date '+%m-%d %H:%M:%S'; }
event() { echo "$(stamp) $*"; }

# One line per GPU: "host uuid used_MiB model|users" (users: owners of the compute
# processes, "-" if none), then "MINE host uuid pid" for each of my workers.
scan_host() {
    timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=10 "$1" '
        nvidia-smi --query-gpu=uuid,memory.used,name --format=csv,noheader,nounits 2>/dev/null \
          | grep "^GPU-" > /tmp/.sul_gpus.$$
        nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null \
          | while IFS=", " read -r u p; do echo "$u $(ps -o user= -p "$p" 2>/dev/null || echo ?)"; done > /tmp/.sul_apps.$$
        while IFS=", " read -r u m name; do
            users=$(awk -v u="$u" "\$1==u{print \$2}" /tmp/.sul_apps.$$ | sort | uniq -c | awk "{printf \"%s%sx%s\", s, \$2, \$1; s=\",\"}")
            echo "GPU $(hostname) $u $m ${name// /_}|${users:--}"
        done < /tmp/.sul_gpus.$$
        rm -f /tmp/.sul_gpus.$$ /tmp/.sul_apps.$$
        pgrep -u "$USER" -f "seen_unseen_v2_dist(_b|_c)?[.]sh worker GPU-" | while read -r p; do
            u=$(tr "\0" " " < /proc/$p/cmdline | grep -o "GPU-[0-9a-f]\{8\}-[0-9a-f-]*"); echo "MINE $(hostname) $u $p"
        done
        ' < /dev/null 2>/dev/null
}

unclaimed() {   # jobs without a claim that still have an attempt left
    cut -d'|' -f2,8 "$dist/jobs.txt" | while IFS='|' read -r tag t; do
        k="${tag}__$(basename "$t" .npz)"
        [[ -d "$dist/claims/$k" ]] && continue
        (( $(ls -d "$dist/attempts/$k".* 2>/dev/null | wc -l) >= 2 )) && continue
        echo x
    done | wc -l
}
given_up() {   # jobs that failed twice and have no claim
    cut -d'|' -f2,8 "$dist/jobs.txt" | while IFS='|' read -r tag t; do
        k="${tag}__$(basename "$t" .npz)"
        [[ ! -d "$dist/claims/$k" ]] && (( $(ls -d "$dist/attempts/$k".* 2>/dev/null | wc -l) >= 2 )) && echo "$k"
    done
}
# failures of a run that hung on the disks (longer than the timeout could allow): not an attempt
reclass_infra() {
    local limit=$(( ${RUN_TIMEOUT:-5400} + ${INFRA_MARGIN:-600} )) key hf sf d t e a ae
    grep -h '^FAILED ' "$dist"/worker_*.log 2>/dev/null | grep -v ' -> ' \
        | while read -r _ key hf _ sf d t; do
            (( ${sf#seconds=} > limit )) || continue
            e=$(date -d "$(date +%Y)-$d $t" +%s 2>/dev/null) || continue
            for a in "$dist/attempts/$key".*."${hf#host=}"; do
                [[ -d "$a" ]] || continue
                ae=$(basename "$a"); ae=${ae#"$key".}; ae=${ae%%.*}
                (( ae - e <= 5 && e - ae <= 5 )) || continue
                mv "$a" "$dist/infra/" && event "INFRA $key ${hf#host=} ${sf} (hung on the disks): not counted as an attempt"
            done
        done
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
    # every GPU with a process of mine (any scheduler / evaluation), for the limit of $max_gpus
    # (the GPUs lent to the Unseen generation, dist/reserve/, count as mine too)
    all_mine=$( { echo "$in_use"; echo "$scan" | awk -v me="$USER" '$1=="GPU" && $5 ~ ("[|,]" me "x"){print $3}'; ls "$dist/reserve"; } | awk NF | sort -u)
    n_in_use=$(echo "$all_mine" | grep -c .)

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
    while read -r h u _; do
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
    free_gpus=$(while read -r h u _; do
                    [[ -n "$u" && "$h" != \#* ]] && (( ${streak[$u]:-0} >= 2 )) \
                        && [[ ! -e "$dist/vacate/$u" && ! -e "$dist/reserve/$u" ]] && echo "$h $u"
                done < "$pool")

    stop=0; [[ -e "$dist/STOP" ]] && stop=1

    reclass_infra

    # 4. new workers
    left=$(unclaimed)
    if (( ! stop && left > 0 )) && exec 9>>"$lock" && flock -w 60 9; then
        while read -r h u _; do
            [[ -z "$u" ]] && continue
            (( n_in_use >= max_gpus )) && break
            slots=1
            if [[ "$(awk -v u="$u" '$2==u{print $3}' "$pool")" =~ ^(A6000|RTX6000Ada)$ ]]; then
                case "$(cat "$dist/slots48" 2>/dev/null)" in
                    test) slots=2; echo 1 > "$dist/slots48"; event "TWO_SLOT_TEST $h $u" ;;
                    2)    slots=2 ;;
                esac
            fi
            timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "cd $cs && SUL_BASE=$base REQUIRE_SAM3=${REQUIRE_SAM3:-0} SLOTS=$slots setsid nohup $main_repo/tools/seen_unseen_v2_dist_c.sh worker $u \
                >> $dist/worker_${h}_$u.log 2>&1 < /dev/null &" < /dev/null
            event "WORKER_START $h $u slots=$slots (in use $((n_in_use + 1))/$max_gpus, unclaimed $left)"
            streak[$u]=0; n_in_use=$((n_in_use + 1))
        done <<< "$free_gpus"
        flock -u 9
    fi

    n_done=$(ls -d "$dist"/claims/*/done 2>/dev/null | wc -l)
    echo "$ts in_use=$n_in_use done=$n_done unclaimed=$left workers=$(echo "$mine" | awk 'NF{print $2}' | sort -u | grep -c .) evals=$(echo "$evals" | awk 'NF{print $2}' | sort -u | grep -c .)" \
        >> "$dist/sched.log"
    n_jobs=$(wc -l < "$dist/jobs.txt")
    given_up > "$dist/given_up.txt"
    n_gave=$(wc -l < "$dist/given_up.txt")
    mark() { [[ -e "$dist/marks/$1" ]] || { touch "$dist/marks/$1"; event "$1 (done $n_done, given up $n_gave)"; }; }
    (( n_done + n_gave >= n_jobs )) && [[ -z "$mine" ]] && { mark ALL_DONE; exit 0; }
    (( stop )) && [[ -z "$mine" ]] && { event "STOP file, nothing running; scheduler exits"; exit 0; }
    sleep "$interval"
done
