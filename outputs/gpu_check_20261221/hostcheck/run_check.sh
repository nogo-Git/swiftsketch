#!/usr/bin/env bash
# 12/21 GPU 入れ替え後の 1 画像確認（10/26 と同じ run_v2_dist.sh check、コミット 0115e1d の worktree から）。
# 使い方（ssh + setsid nohup で）: run_check.sh KEY UUID
#   - 始める前に、その GPU にプロセスがなく使用 < 1 GiB であることを確かめる（run_v2_dist.sh の gpu_free と同じ）
#   - 実行中は 60 秒ごとに、その GPU に自分以外のプロセスがいないかを見る。いたら自分の確認だけを止める（SHARED_STOPPED）
set -uo pipefail
key=$1 uuid=$2
O=/home/takei/sketch/swiftsketch/outputs/gpu_check_20261221/hostcheck
M=/home/takei/sketch/swiftsketch
WT=/home/takei/sketch/swiftsketch_hostcheck_20261221
base=$O/runs/$key; log=$O/logs/$key.log
others() { nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null |
           while IFS=", " read -r u p; do [[ $u == "$uuid" ]] && echo "$(ps -o user= -p "$p" 2>/dev/null || echo '?')"; done |
           grep -v -x "$(id -un)" | sort -u | tr '\n' ,; }
used=$(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F', ' -v u="$uuid" '$1==u{print $2}')
procs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$uuid")
if (( procs > 0 || used >= 1024 )); then echo "NOT_FREE used=${used}MiB procs=$procs $(date '+%F %T')" >> "$log"; exit 1; fi
mkdir -p "$base/output_v2_ablate"
[[ -d $base/output_v2_ablate/_semantic_cache ]] || cp -r "$M/ControlSketch/output_v2_ablate/_semantic_cache" "$base/output_v2_ablate/"
echo "START $(date '+%F %T') host=$(hostname) uuid=$uuid" >> "$log"
cd "$WT/ControlSketch"
MAIN_REPO=$WT SAMPLES_DIR=$M/SDXL_samples SEED_CACHE=$M/ControlSketch/output_dedup_seed_cache \
CHANGED_LIST=$M/outputs/analysis/duplicate_rule/changed_images.txt CODE_COMMIT=0115e1d \
    setsid bash ./run_v2_dist.sh check "$uuid" "$base" >> "$log" 2>&1 < /dev/null &
pid=$!
echo "PID $pid" >> "$log"
while kill -0 $pid 2>/dev/null; do
    sleep 60
    o=$(others)
    if [[ -n $o ]]; then
        echo "SHARED_STOPPED other_users=$o $(date '+%F %T')" >> "$log"
        kill -- -$pid 2>/dev/null; break
    fi
done
wait $pid 2>/dev/null
echo "END $(date '+%F %T')" >> "$log"
