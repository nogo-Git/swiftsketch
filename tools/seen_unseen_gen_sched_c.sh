#!/usr/bin/env bash
# Unseen images (tools/seen_unseen_make_unseen.py, per class) and their SAM 3
# (tools/seen_unseen_sam3.py, per class once its 100 images are made) on free GPUs, after the
# Seen V2 runs: a copy of outputs/confirm_data_sched/scheduler.sh with these changes:
#   GPUs      only the GPUs that passed the one-image check (hostcheck_pass_20261026_v3.txt)
#   priority  the V2 scheduler (tools/seen_unseen_sched.sh) starts a worker on a GPU free on 2 scans
#             in a row; this one waits for 3 scans in a row, so a GPU that the V2 runs can use goes
#             to them first
#   limit     every GPU with a process of mine counts (V2, evaluation, this): at most MAX_TOTAL (10)
#   jobs      gen.<class> (until 100 kept) then sam3.<class> (until 100 json); a class that fails
#             3 times is given up and reported
# Every 5 min: another user on a GPU of a worker of mine -> SHARED in events (the worker yields
# before its next image by itself). A worker that is gone leaves a claim: removed and counted as a fail.
# Version b (12/3, the user's request: two GPUs for the Unseen images now):
#   reserve   the GPUs of $RESERVE (uuids) get outputs/seen_unseen_large/v2_seen/dist/reserve/<uuid>
#             (and vacate/<uuid> for version-a V2 workers): the V2 worker there ends after the run in
#             progress and the V2 scheduler (tools/seen_unseen_sched_b.sh) does not start another;
#             this scheduler starts on a reserved GPU free on 1 scan
#   others    only if a reserved GPU is taken by another user: a pool GPU of >= 24 GB (no A4000),
#             free on $STREAK scans as before; at most MAX_WORKERS (2) workers
#   end       when the 800 images and their SAM3 are done (nothing given up): the reserve files are
#             removed (the GPUs go back to the V2 runs) and the V2 (T) and ControlSketch (KM) jobs of
#             the Unseen images are added to the V2 queue (tools/seen_unseen_v2_dist_b.sh merge_unseen)
# Version c (12/3 22:00, the user's request: the SAM3 of the 7 classes left also on A4000):
#   sam3 jobs may start on any GPU of the pool, A4000 too, free on $STREAK_SAM3 (1) scan (the V2
#   scheduler waits for 2, so the short SAM3 jobs go first); a SAM3 job that ends with a CUDA out of
#   memory on an A4000 is not counted as a fail and writes $here/sam3_no_a4000, after which SAM3
#   jobs use only GPUs of >= 24 GB. gen jobs as in version b.
# Restart: run again (the npz / rejected.txt / sam3 json say where to go on). Stop: $here/STOP.
# Usage: ssh npalgpu01 "cd ~/sketch/swiftsketch && (RESERVE='GPU-... GPU-...' setsid nohup tools/seen_unseen_gen_sched_b.sh >> outputs/seen_unseen_large/unseen_sched/scheduler.log 2>&1 < /dev/null &)"
set -uo pipefail

repo=$HOME/sketch/swiftsketch
here=$repo/outputs/seen_unseen_large/unseen_sched
out=$repo/outputs/seen_unseen_large/unseen_data
sam3_out=$repo/outputs/seen_unseen_large/v2_unseen/sam3
py=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
pool=$repo/ControlSketch/output_v2_logs/dist/hostcheck_pass_20261026_v3.txt
PER_CLASS=100
MAX_TOTAL=${MAX_TOTAL:-10}
MAX_WORKERS=${MAX_WORKERS:-2}
RESERVE=(${RESERVE:-})
v2_dist=$repo/outputs/seen_unseen_large/v2_seen/dist
reserved() { [[ " ${RESERVE[*]} " == *" $1 "* ]]; }
INTERVAL=${INTERVAL:-300}
STREAK=${STREAK:-3}
STREAK_SAM3=${STREAK_SAM3:-1}
model_of() { awk -v u="$1" '$2==u{print $3}' "$pool"; }
CLASSES=(airplane bicycle flower guitar horse house rabbit teapot)
ssh_opts=(-n -o BatchMode=yes -o ConnectTimeout=10)
mkdir -p "$here/logs" "$here/state" "$here/fails" "$here/lists" "$here/claims" "$out/claims"
declare -A streak

now() { date '+%m-%d %H:%M:%S'; }
event() { echo "$(now) $*" | tee -a "$here/events.txt"; }
on() { timeout 60 ssh "${ssh_opts[@]}" "$1" "$2"; }
alive() { [[ "$(on "$1" "ps -o user= -p $2" 2>/dev/null | tr -d ' ')" == "$(id -un)" ]]; }
n_gen() { ls "$out/$1"/"$1"_*.npz 2>/dev/null | wc -l; }
n_sam3() { ls "$sam3_out/$1"/*.json 2>/dev/null | wc -l; }
failed_out() { [[ -f "$here/fails/$1" ]] && (( $(wc -l < "$here/fails/$1") >= 3 )); }

mkdir -p "$v2_dist/reserve" "$v2_dist/vacate"
for u in "${RESERVE[@]}"; do touch "$v2_dist/reserve/$u" "$v2_dist/vacate/$u"; done
event "SCHEDULER(c) reserve=${RESERVE[*]:-none} start pid=$$ host=$(hostname) max_total=$MAX_TOTAL max_workers=$MAX_WORKERS streak=$STREAK interval=${INTERVAL}s"
while true; do
    [[ -e "$here/STOP" ]] && { event "STOP file, exiting (running workers finish their image and continue)"; break; }
    # GPUs of the pool: used MiB and the owners of their processes; GPUs with a process of mine anywhere
    declare -A used=() owners=()
    mine_gpus=""
    for host in $(awk '!/^#/{print $1}' "$pool" | sort -u); do
        rows=$(on "$host" 'nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits 2>/dev/null; echo ===;
                           nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null |
                           while IFS=", " read -r u p; do echo "$u $(ps -o user= -p "$p" 2>/dev/null || echo "?")"; done') || continue
        while IFS=', ' read -r u m; do [[ "$u" == GPU-* ]] && used[$u]=$m; done < <(sed '/^===$/q' <<< "$rows")
        while read -r u o; do
            [[ "$u" == GPU-* ]] || continue
            owners[$u]="${owners[$u]:-} $o"
            [[ "$o" == "$(id -un)" ]] && mine_gpus+="$u"$'\n'
        done < <(sed '1,/^===$/d' <<< "$rows")
    done
    mine=$(grep -c . <<< "$(sort -u <<< "$mine_gpus")")

    # workers of mine: alive, ended, or with other users on their GPU
    workers=0
    for f in "$here"/state/*.run; do
        [[ -e "$f" ]] || continue
        read -r host pid uuid job < "$f"
        key=$(basename "$f" .run)
        if alive "$host" "$pid"; then
            workers=$((workers + 1))
            others=$(tr ' ' '\n' <<< "${owners[$uuid]:-}" | grep -v "^$(id -un)$" | grep . | sort -u | paste -sd,)
            [[ -n "$others" ]] && event "SHARED $key $job pid=$pid other_users=$others (the worker yields before its next image)"
            continue
        fi
        last=$(grep -E '^(YIELD|FAIL|NOTHING_LEFT|SAM3 )|Traceback|Error' "$here/logs/$key.log" | tail -1)
        event "WORKER_END $key $job pid=$pid: $last"
        cls=${job#*.}
        case $job in
            gen.*)  [[ "$last" =~ ^FAIL\ ([a-z]+): ]] && echo "$(now) $key $last" >> "$here/fails/gen.${BASH_REMATCH[1]}"
                    rm -rf "$out/claims/$cls" 2>/dev/null ;;   # the worker removes its own claim; a crash leaves it
            sam3.*) if [[ "$(model_of "$uuid")" == A4000 ]] && grep -aq 'OutOfMemoryError\|CUDA out of memory' "$here/logs/$key.log"; then
                        touch "$here/sam3_no_a4000"; event "SAM3_OOM_ON_A4000 $key: SAM3 from now on only on GPUs of >= 24 GB (not counted as a fail)"
                    else
                        (( $(n_sam3 "$cls") >= PER_CLASS )) || [[ "$last" == YIELD* ]] || echo "$(now) $key $last" >> "$here/fails/sam3.$cls"
                    fi
                    rm -rf "$here/claims/$job" ;;
        esac
        rm -f "$f"
    done

    # jobs left
    todo=(); n_gen_done=0; n_sam3_done=0; gave_up=()
    for cls in "${CLASSES[@]}"; do
        if (( $(n_gen "$cls") < PER_CLASS )); then
            if failed_out "gen.$cls"; then gave_up+=("gen.$cls")
            elif [[ ! -d "$out/claims/$cls" ]]; then todo+=("gen.$cls"); fi
            continue
        fi
        n_gen_done=$((n_gen_done + 1))
        if (( $(n_sam3 "$cls") < PER_CLASS )); then
            if failed_out "sam3.$cls"; then gave_up+=("sam3.$cls")
            elif [[ ! -d "$here/claims/sam3.$cls" ]]; then todo+=("sam3.$cls"); fi
        else
            n_sam3_done=$((n_sam3_done + 1))
        fi
    done

    # free streak of the pool GPUs; start workers on GPUs free on $STREAK scans
    while read -r host uuid _; do
        [[ -z "$uuid" || "$host" == \#* ]] && continue
        m=${used[$uuid]:-x}
        if [[ "$m" =~ ^[0-9]+$ ]] && (( m < 1024 )) && [[ -z "${owners[$uuid]:-}" ]]; then
            streak[$uuid]=$(( ${streak[$uuid]:-0} + 1 ))
        else
            streak[$uuid]=0
        fi
    done < "$pool"
    while read -r host uuid model; do
        [[ -z "$uuid" || "$host" == \#* ]] && continue
        (( ${#todo[@]} > 0 && workers < MAX_WORKERS )) || break
        busy=0; for f in "$here"/state/*.run; do [[ -e "$f" ]] && grep -q " $uuid " "$f" && busy=1; done
        (( busy )) && continue
        if reserved "$uuid"; then
            (( ${streak[$uuid]:-0} >= 1 )) || continue        # the reserved GPU counts as mine already
        else
            (( mine < MAX_TOTAL )) || continue
            if [[ ${todo[0]} == sam3.* ]]; then
                [[ "$model" == A4000 && -e "$here/sam3_no_a4000" ]] && continue
                (( ${streak[$uuid]:-0} >= STREAK_SAM3 )) || continue
            else
                [[ "$model" == A4000 ]] && continue
                (( ${streak[$uuid]:-0} >= STREAK )) || continue
            fi
        fi
        job=${todo[0]}; cls=${job#*.}
        key=${host}_${uuid:4:8}_$(date +%s)
        log=$here/logs/$key.log
        if [[ $job == gen.* ]]; then
            cmd="$py tools/seen_unseen_make_unseen.py worker --gpu $uuid --host $host --label ${uuid:4:8}"
        else
            ls "$out/$cls"/"$cls"_*.npz | sort -t_ -k2 -n | awk -v c="$cls" '{print c, $0}' > "$here/lists/$cls.txt"
            mkdir "$here/claims/$job" 2>/dev/null || continue
            cmd="$py tools/seen_unseen_sam3.py $here/lists/$cls.txt"
        fi
        pid=$(on "$host" "cd $repo && CUDA_VISIBLE_DEVICES=$uuid HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 setsid nohup \
                 $cmd >> $log 2>&1 < /dev/null & echo \$!")
        [[ "$pid" =~ ^[0-9]+$ ]] || { event "LAUNCH_ERROR $key $job $pid"; rm -rf "$here/claims/$job"; continue; }
        echo "$host $pid $uuid $job" > "$here/state/$key.run"
        event "START $key $job pid=$pid (my GPUs $((mine + 1))/$MAX_TOTAL)"
        todo=("${todo[@]:1}")
        streak[$uuid]=0; workers=$((workers + 1)); mine=$((mine + 1))
    done < <(awk '!/^#/' "$pool" | while read -r h u m; do reserved "$u" && echo "0 $h $u $m" || echo "1 $h $u $m"; done | sort -s -k1,1 | cut -d' ' -f2-)

    per=$(for c in "${CLASSES[@]}"; do printf "%s %s/%s " "$c" "$(n_gen "$c")" "$(n_sam3 "$c")"; done)
    echo "$(now) gen_done=$n_gen_done sam3_done=$n_sam3_done workers=$workers my_gpus=$mine todo=${#todo[@]} gave_up=${gave_up[*]:-none} | $per" > "$here/STATUS"
    cat "$here/STATUS" >> "$here/status.log"
    if (( n_sam3_done + ${#gave_up[@]} >= ${#CLASSES[@]} && workers == 0 )); then
        event "ALL DONE (gave up: ${gave_up[*]:-none})"
        for u in "${RESERVE[@]}"; do rm -f "$v2_dist/reserve/$u"; done
        event "reserve removed: ${RESERVE[*]:-none} back to the V2 runs"
        if (( ${#gave_up[@]} == 0 )); then
            for c in "${CLASSES[@]}"; do ls "$out/$c"/"$c"_*.npz | sort -t_ -k2 -n | awk -v c="$c" '{print c, $0}'; done > "$here/unseen_800.txt"
            r=$(cd "$repo/ControlSketch" && SUL_BASE=$repo/outputs/seen_unseen_large/v2_seen "$repo/tools/seen_unseen_v2_dist_b.sh" merge_unseen "$here/unseen_800.txt" 2>&1)
            event "MERGE_UNSEEN $(wc -l < "$here/unseen_800.txt") images: $r"
        else
            event "Unseen jobs NOT added (gave up: ${gave_up[*]}); report"
        fi
        break
    fi
    sleep "$INTERVAL"
done
