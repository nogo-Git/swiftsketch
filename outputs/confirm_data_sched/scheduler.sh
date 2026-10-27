#!/usr/bin/env bash
# 確認用の画像の生成（tools/make_confirm_data.py worker、クラス単位）を、空いている GPU で回す。
#   5 分ごとに 1 回スキャン:
#     - 自分の worker が動いている GPU にほかの人のプロセスがいれば events に SHARED を記録する。
#       worker は次の seed の前に自分で確かめて終了する（今の 1 枚は最後まで終える）。
#     - 終わった worker の claim が残っていれば（途中で落ちたクラス）、claim を消して fails に記録する。
#     - 20 枚に届いていないクラスがあり、空いている（プロセスなし・使用 < 1 GiB）GPU があり、自分の GPU
#       プロセスが全ホストで MAX_TOTAL 未満、worker が MAX_WORKERS 未満なら、worker を始める。
#       fails に 3 回記録されたクラスは諦める。
#   再開: もう一度起動すれば、confirm_data/<class>/ の npz と rejected.txt から続きを判断する。停止: $here/STOP を作る。
# 使い方: nohup ./scheduler.sh >> scheduler.log 2>&1 &
set -uo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$HOME/sketch/swiftsketch
out=$repo/confirm_data
py=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
MAX_TOTAL=${MAX_TOTAL:-10}
MAX_WORKERS=${MAX_WORKERS:-4}
INTERVAL=${INTERVAL:-300}
CLASSES=(airplane bicycle flower guitar horse house rabbit teapot)
HOSTS=(npalgpu01 npalgpu02 npalgpu03 npalgpu06 npalgpu07 npalgpu08 npalgpu09)
ssh_opts=(-n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10)
mkdir -p "$here/logs" "$here/state" "$here/fails" "$out/claims"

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
    # claims left by a worker that is gone: the class did not finish
    for claim in "$out"/claims/*/; do
        [[ -d "$claim" ]] || continue
        cls=$(basename "$claim")
        read -r chost cpid cgpu < "$claim/owner" 2>/dev/null || continue
        alive "$chost" "$cpid" && continue
        echo "$(now) $chost $cgpu worker gone (pid $cpid)" >> "$here/fails/$cls"
        rm -rf "$claim"; event "STALE_CLAIM $cls $chost pid=$cpid"
    done
    n_done=0; n_gaveup=0; left=0
    for cls in "${CLASSES[@]}"; do
        n=$(ls "$out/$cls"/${cls}_*.npz 2>/dev/null | wc -l)
        if (( n >= 20 )); then n_done=$((n_done + 1))
        elif [[ -f "$here/fails/$cls" ]] && (( $(wc -l < "$here/fails/$cls") >= 3 )); then n_gaveup=$((n_gaveup + 1))
        else left=$((left + 1)); fi
    done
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
            last=$(grep -E '^(YIELD|FAIL|NOTHING_LEFT)' "$here/logs/$key.log" | tail -1)
            event "WORKER_END $key pid=$pid: $last"
            if [[ "$last" =~ ^FAIL\ ([a-z]+): ]]; then echo "$(now) $key $last" >> "$here/fails/${BASH_REMATCH[1]}"; fi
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
                 $py tools/make_confirm_data.py worker --gpu $uuid --host $host --label $label >> $log 2>&1 < /dev/null & echo \$!")
        [[ "$pid" =~ ^[0-9]+$ ]] || { event "LAUNCH_ERROR $key $pid"; continue; }
        echo "$host $pid $(date +%s)" > "$here/state/$key.run"
        event "START $key pid=$pid"
        workers=$((workers + 1)); mine=$((mine + 1))
    done < <(grep -v '^#' "$here/gpus.txt")
    echo "$(now) scan: done=$n_done gaveup=$n_gaveup left=$left workers=$workers my_gpu_procs=$mine" > "$here/STATUS"
    (( left == 0 && workers == 0 )) && { event "ALL DONE"; break; }
    sleep "$INTERVAL"
done
