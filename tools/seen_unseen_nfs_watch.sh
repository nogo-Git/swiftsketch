#!/usr/bin/env bash
# Watch for the NFS /mnt/cggfs01disk (the Python environments) to come back, then check it and
# start the Seen V2 runs of the large evaluation (outputs/seen_unseen_large/).
#
# every $INTERVAL s (900): on each server, `timeout 10 stat` of the python of mysketch_env and
#   sam3_env (a dead NFS can hang ls / stat); one line per round in $W/watch.log
# when every server of the GPU pool answers OK:
#   1. Slack "NFS back"
#   2. on a free GPU of the pool (hostcheck_pass_20261026_v3.txt, no process, < 1 GiB):
#      import torch (CUDA) + pydiffvg (mysketch_env), sam3.model_builder (sam3_env)
#   3. V2 on one image (bird_1319 of the 120, n = 16, --num_iter 30, the settings of the Seen
#      runs, a copy of its SAM3 cache entry) in $W/check_<time>/: final_svg.svg must exist and
#      meta.json must say cache_hit true
#   4. passed: start tools/seen_unseen_sched.sh for v2_seen on npalgpu01 (ssh + setsid + nohup),
#      check that it runs in a session-*.scope, Slack, exit 0.
#      failed: write $W/FAILED, Slack, exit 1 (nothing is started).
#   no free GPU: try again next round.
#   the check's worker gave the GPU up to another user (VACATED, no run): not a failure; the check
#   is done again at once on another free pool GPU (idle on two looks 20 s apart), or next round.
# A file $W/STOP ends the watcher.
#
# Usage: ssh npalgpu01 "cd ~/sketch/swiftsketch && (setsid nohup tools/seen_unseen_nfs_watch.sh >> outputs/seen_unseen_large/nfs_watch/watch.out 2>&1 < /dev/null &)"
set -uo pipefail
repo="$HOME/sketch/swiftsketch"
wt="$HOME/sketch/swiftsketch_wt_67e8"
base="$repo/outputs/seen_unseen_large"
W="$base/nfs_watch"
PY=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
SAM3PY=/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python
pool="$repo/ControlSketch/output_v2_logs/dist/hostcheck_pass_20261026_v3.txt"
pool_hosts=(npalgpu01 npalgpu02 npalgpu03 npalgpu07 npalgpu08 npalgpu09)
other_hosts=(npalgpu05 npalgpu06)
interval=${INTERVAL:-900}
test_sample=bird_1319
test_target="$repo/outputs/opt_compare/inputs/bird/bird_1319.npz"
test_cache=b6b6f2d48fb038e7f27dbf30261554083e6d0b79267ba9e694d8f3bcea99bd91
mkdir -p "$W"
echo $$ > "$W/watch.pid"

stamp() { date '+%F %T'; }
log() { echo "$(stamp) $*" | tee -a "$W/watch.log"; }
slack() {
    local url; url=$(cat "$HOME/.slack_webhook_auto" 2>/dev/null) || { log "SLACK no webhook"; return; }
    local body; body=$(python3 -c 'import json,sys; print(json.dumps({"text": sys.argv[1]}))' "[seen_unseen] $1")
    if curl -s -m 20 -X POST -H 'Content-type: application/json' --data "$body" "$url" > /dev/null; then
        echo "$(stamp) $1" >> "$W/slack_sent.log"
    else
        echo "$(stamp) $1" >> "$W/slack_unsent.log"
    fi
}
rssh() { timeout "${2:-30}" ssh -o BatchMode=yes -o ConnectTimeout=10 "$1" "${@:3}" < /dev/null; }

host_ok() {
    rssh "$1" 40 "timeout 10 stat -c %s $PY > /dev/null 2>&1 && timeout 10 stat -c %s $SAM3PY > /dev/null 2>&1 && echo OK" 2>/dev/null | grep -qx OK
}

gpu_idle() {   # no process and < 1 GiB used on host $1 GPU $2
    local row used apps
    row=$(rssh "$1" 30 "nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | grep '^$2, '; nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c '$2'; true" 2>/dev/null) || return 1
    used=$(echo "$row" | head -1 | awk -F', ' '{print $2}'); apps=$(echo "$row" | tail -1)
    [[ "$used" =~ ^[0-9]+$ ]] && (( used < 1024 )) && [[ "$apps" == 0 ]]
}

free_gpu() {   # first pool GPU not in $tried, idle on two looks 20 s apart: "host uuid"
    local h u
    while read -r h u _; do
        [[ -z "$u" || "$h" == \#* || " $tried " == *" $u "* ]] && continue
        gpu_idle "$h" "$u" || continue
        sleep 20
        gpu_idle "$h" "$u" && { echo "$h $u"; return 0; }
    done < "$pool"
    return 1
}

check() {
    local h=$1 u=$2 dir="$W/check_$(date +%Y%m%d_%H%M%S)" out
    mkdir -p "$dir/runs/_semantic_cache" "$dir/dist"
    log "CHECK on $h $u -> $dir"
    out=$(rssh "$h" 900 "cd $repo/ControlSketch && CUDA_VISIBLE_DEVICES=$u timeout 600 $PY -c 'import torch, pydiffvg; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available()); assert torch.cuda.is_available(); torch.zeros(1).cuda()'" 2>&1)
    echo "$out" > "$dir/import_mysketch_env.txt"
    echo "$out" | grep -q "cuda True" || { log "FAIL import torch/pydiffvg: $(echo "$out" | tail -1)"; return 1; }
    out=$(rssh "$h" 900 "cd $wt/ControlSketch && CUDA_VISIBLE_DEVICES=$u timeout 600 $SAM3PY -c 'import sys, torch; sys.path.insert(0, \"sam3\"); from sam3.model_builder import build_sam3_image_model; from sam3.model.sam3_image_processor import Sam3Processor; print(\"sam3 ok cuda\", torch.cuda.is_available())'" 2>&1)
    echo "$out" > "$dir/import_sam3_env.txt"
    echo "$out" | grep -q "sam3 ok cuda True" || { log "FAIL import sam3: $(echo "$out" | tail -1)"; return 1; }
    cp -a "$repo/outputs/opt_compare/runs/_semantic_cache/$test_cache" "$dir/runs/_semantic_cache/"
    echo "runs|T16_s0|16|0|0.5|d0b|bird|$test_target" > "$dir/dist/jobs.txt"
    out=$(rssh "$h" 2400 "cd $repo/ControlSketch && SUL_BASE=$dir SUL_EXTRA_ARGS='--num_iter 30' RUN_TIMEOUT=1800 $repo/tools/seen_unseen_v2_dist.sh worker $u" 2>&1)
    echo "$out" > "$dir/v2_worker.txt"
    local run; run=$(ls -d "$dir"/runs/T16_s0/bird/$test_sample/*/ 2>/dev/null | head -1)
    if [[ -z "$run" || ! -s "$run/final_svg.svg" ]]; then
        # the GPU given up to another user (the worker's VACATED, before or after the run): not a
        # failure; the check is done again on another GPU. Anything else without final_svg.svg fails.
        if echo "$out" | grep -q "^VACATED" && ! echo "$out" | grep -q "^FAILED\|^CLAIM"; then
            log "RETRY V2: $h $u given up to another user ($(echo "$out" | grep '^VACATED' | head -1))"
            return 2
        fi
        log "FAIL V2: no final_svg.svg ($(echo "$out" | tail -3 | tr '\n' ' '))"; return 1
    fi
    grep -q '"cache_hit": true' "$run/meta.json" || { log "FAIL V2: SAM3 cache not hit (meta.json)"; return 1; }
    log "PASS imports + V2 one image ($(echo "$out" | grep -o 'DONE .*' | head -1))"
    return 0
}

start_seen() {
    local d="$base/v2_seen/dist" pid scope
    [[ -e "$d/jobs.txt" ]] || { log "no $d/jobs.txt"; return 1; }
    rssh npalgpu01 60 "cd $repo && (SUL_BASE=$base/v2_seen MAX_GPUS=10 setsid nohup tools/seen_unseen_sched.sh >> $d/sched.events 2>&1 < /dev/null &)"
    sleep 10
    pid=$(rssh npalgpu01 30 "pgrep -u $USER -f 'tools/seen_unseen_sched[.]sh' | head -1")
    scope=$(rssh npalgpu01 30 "grep -o 'session-[0-9]*[.]scope' /proc/$pid/cgroup 2>/dev/null")
    echo "host=npalgpu01 pid=$pid scope=$scope started=$(stamp)" > "$d/sched.pid"
    [[ -n "$pid" && -n "$scope" ]] || { log "scheduler not running or not in a session scope (pid=$pid scope=$scope)"; return 1; }
    log "STARTED Seen V2 scheduler npalgpu01 pid $pid $scope"
    slack "NFS の確認に通過し、Seen の V2（480 枚 × n 3 つ = 1,440 回）のスケジューラを npalgpu01 で起動しました（pid $pid、$scope、最大 10 GPU）。"
}

log "WATCH start pid $$ host $(hostname) interval ${interval}s"
slack "NFS の見張りを起動しました（$(hostname)、15 分ごと）。戻ったら import と V2 1 枚を確かめ、通れば Seen の V2 を始めます。"
announced=0
while true; do
    [[ -e "$W/STOP" ]] && { log "STOP file; exit"; exit 0; }
    line=""; all_pool=1
    for h in "${pool_hosts[@]}" "${other_hosts[@]}"; do
        if host_ok "$h"; then line+=" $h=OK"; else line+=" $h=NG"
            [[ " ${pool_hosts[*]} " == *" $h "* ]] && all_pool=0
        fi
    done
    log "SCAN$line"
    if (( all_pool )); then
        (( announced )) || { slack "/mnt/cggfs01disk が戻りました（$line）。確認（import と V2 1 枚）を始めます。"; announced=1; }
        tried=""; rc=2
        while (( rc == 2 )) && hu=$(free_gpu); do
            check $hu; rc=$?
            tried+=" ${hu#* }"
        done
        if (( rc == 0 )); then
            start_seen && exit 0
            touch "$W/FAILED"; slack "確認には通りましたが、Seen の V2 のスケジューラを起動できませんでした。watch.log を見てください。"; exit 1
        elif (( rc == 1 )); then
            touch "$W/FAILED"
            slack "NFS は戻りましたが、確認に失敗しました（$(tail -1 "$W/watch.log" | cut -c21-)）。Seen の V2 は始めていません。"
            exit 1
        else
            log "no free pool GPU for the check (tried:${tried:- none}); next round"
        fi
    fi
    sleep "$interval"
done
