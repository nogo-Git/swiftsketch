#!/usr/bin/env bash
# 下書きの表の SAM3（tools/confirm_tables_sam3.py worker）を、空いている GPU で回す。
#   5 分ごとに 1 回スキャン:
#     - 自分の worker が動いている GPU にほかの人のプロセスがいれば events に SHARED を記録する。
#       worker は次の画像の前に自分で確かめて終了する（今の 1 枚は最後まで終える）。
#     - 終わった worker の claim が残っていれば（途中で落ちた画像）、claim を消して fails に記録する。
#     - 残りの画像があり、空いている（プロセスなし・使用 < 1 GiB）GPU があり、自分の GPU プロセスが
#       全ホストで MAX_TOTAL 未満、worker が MAX_WORKERS 未満なら、worker を始める。
#   再開: もう一度起動すれば、per_image/ の JSON から続きを判断する。停止: $here/STOP を作る。
# 使い方: nohup ./scheduler.sh >> scheduler.log 2>&1 &
set -uo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$HOME/sketch/swiftsketch
out=$repo/outputs/confirm_tables_sam3
py=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
MAX_TOTAL=${MAX_TOTAL:-10}
MAX_WORKERS=${MAX_WORKERS:-6}
INTERVAL=${INTERVAL:-300}
TOTAL_IMAGES=280
HOSTS=(npalgpu01 npalgpu02 npalgpu03 npalgpu06 npalgpu07 npalgpu08 npalgpu09)
ssh_opts=(-n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10)
mkdir -p "$here/logs" "$here/state" "$out/fails" "$out/claims"

now() { date '+%m-%d %H:%M:%S'; }
event() { echo "$(now) $*" | tee -a "$here/events.txt"; }
on() { timeout 60 ssh "${ssh_opts[@]}" "$1" "$2"; }
apps_on() {
    on "$1" 'nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null |
             while IFS=", " read -r u p; do echo "$u $(ps -o user= -p "$p" 2>/dev/null || echo "?")"; done'
}
used_mib() {
    on "$1" "nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits" \
        | awk -F', ' -v u="$2" '$1 == u {print $2}'
}
alive() { [[ "$(on "$1" "ps -o user= -p $2" 2>/dev/null | tr -d ' ')" == "$(id -un)" ]]; }

event "SCHEDULER start pid=$$ host=$(hostname) max_total=$MAX_TOTAL max_workers=$MAX_WORKERS interval=${INTERVAL}s"
while true; do
    [[ -e "$here/STOP" ]] && { event "STOP file, exiting (running workers finish their image and continue)"; break; }
    declare -A apps=()
    mine=0
    for host in "${HOSTS[@]}"; do
        apps[$host]=$(apps_on "$host")
        mine=$((mine + $(awk -v me="$(id -un)" '$2 == me' <<< "${apps[$host]}" | wc -l)))
    done
    # claims left by a worker that is gone: the image did not finish
    for claim in "$out"/claims/*/; do
        [[ -d "$claim" ]] || continue
        sample=$(basename "$claim")
        ls "$out"/per_image/*/"$sample.json" > /dev/null 2>&1 && continue
        read -r chost cpid cgpu < "$claim/owner" 2>/dev/null || continue
        alive "$chost" "$cpid" && continue
        echo "$(now) $chost $cgpu worker gone (pid $cpid)" >> "$out/fails/$sample"
        rm -rf "$claim"; event "STALE_CLAIM $sample $chost pid=$cpid"
    done
    n_done=$(ls "$out"/per_image/*/*.json 2>/dev/null | wc -l)
    n_gaveup=$(for f in "$out"/fails/*; do [[ -f $f ]] && (( $(wc -l < "$f") >= 3 )) && echo; done | wc -l)
    left=$((TOTAL_IMAGES - n_done - n_gaveup))
    workers=0
    while read -r host idx label uuid; do
        key=${host}_gpu${idx}_${label}
        if [[ -f "$here/state/$key.run" ]]; then
            read -r _ pid _ < "$here/state/$key.run"
            if alive "$host" "$pid"; then
                workers=$((workers + 1))
                others=$(grep "^$uuid " <<< "${apps[$host]}" | awk -v me="$(id -un)" '$2 != me {print $2}' | sort -u | tr '\n' ,)
                [[ -n "$others" ]] && event "SHARED $key pid=$pid other_users=$others (worker yields before its next image)"
                continue
            fi
            event "WORKER_END $key pid=$pid: $(grep -E '^(YIELD|FAIL|NOTHING_LEFT)' "$here/logs/$key.log" | tail -1)"
            rm -f "$here/state/$key.run"
        fi
    done < <(grep -v '^#' "$here/gpus.txt")
    while read -r host idx label uuid; do
        key=${host}_gpu${idx}_${label}
        [[ -f "$here/state/$key.run" ]] && continue
        (( left > workers && mine < MAX_TOTAL && workers < MAX_WORKERS )) || break
        grep -q "^$uuid " <<< "${apps[$host]}" && continue
        used=$(used_mib "$host" "$uuid")
        [[ "$used" =~ ^[0-9]+$ ]] && (( used < 1024 )) || continue
        log=$here/logs/$key.log
        pid=$(on "$host" "cd $repo && CUDA_VISIBLE_DEVICES=$uuid HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 nohup setsid \
                 $py tools/confirm_tables_sam3.py worker --gpu $uuid --host $host --label $label >> $log 2>&1 < /dev/null & echo \$!")
        [[ "$pid" =~ ^[0-9]+$ ]] || { event "LAUNCH_ERROR $key $pid"; continue; }
        echo "$host $pid $(date +%s)" > "$here/state/$key.run"
        event "START $key pid=$pid"
        workers=$((workers + 1)); mine=$((mine + 1))
    done < <(grep -v '^#' "$here/gpus.txt")
    echo "$(now) scan: done=$n_done gaveup=$n_gaveup left=$left workers=$workers my_gpu_procs=$mine" > "$here/STATUS"
    (( left == 0 && workers == 0 )) && { event "ALL DONE"; break; }
    sleep "$INTERVAL"
done
