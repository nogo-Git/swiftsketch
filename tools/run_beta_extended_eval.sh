#!/usr/bin/env bash
# Phase 13 (beta 0.65/0.80/1.00) evaluation, run after every run is done:
#   1. wait for the 450 runs (claims/*/done in $DIST)
#   2. wait until GPU $UUID (on this host) has no compute process on two checks 5 min apart
#   3. tools/eval_rerun_stage.sh -> F4/P4/R4 (edge P/R/F) and Recognition, prefix v2_betahi_p13
#   4. DreamSIM / MS-SSIM -> outputs/analysis/beta_extended/perceptual/<tag>.json
#   5. tools/summarize_beta_extended.py and tools/make_beta_extended_figure.py
# Usage: nohup tools/run_beta_extended_eval.sh GPU_UUID > LOG 2>&1 &
set -uo pipefail
uuid=$1
root=/home/takei/sketch/swiftsketch; A=$root/outputs/analysis
dist=$root/ControlSketch/output_v2_logs/dist_betahi
py=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
qpy=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env_qwen/bin/python
script=$HOME/sketch/eval/compute_xdog_perceptual_scores.py
tags=$(for b in 065 080 100; do for n in 16 24 32; do echo D0b_b${b}_n${n}_s0; done; done)

until (( $(ls "$dist"/claims/*/done 2>/dev/null | wc -l) >= 450 )); do sleep 300; done
echo "all 450 runs done $(date '+%m-%d %H:%M')"
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -q "$uuid"; }
until ! busy && sleep 300 && ! busy; do echo "gpu busy $(date '+%H:%M')"; sleep 300; done
mkdir -p "$dist/reserve"; touch "$dist/reserve/$uuid"   # my own phase-13 worker there stays idle
echo "eval start on $uuid $(date '+%m-%d %H:%M')"

"$root/tools/eval_rerun_stage.sh" "$root/ControlSketch/output_v2_betahi" v2_betahi_p13 "$uuid" $tags \
    || { echo "EVAL FAILED"; exit 1; }
echo "eval done $(date '+%m-%d %H:%M')"

mkdir -p "$A/beta_extended/perceptual"
for tag in $tags; do
    out=$A/beta_extended/perceptual/$tag.json
    [[ -s "$out" ]] && continue
    echo "perceptual $tag $(date '+%H:%M')"
    (cd "$(dirname "$script")" && CUDA_VISIBLE_DEVICES=$uuid "$qpy" "$script" \
        --input-csv "$A/v2_betahi_p13_eval_inputs/$tag.csv" --output "$out" --device cuda) \
        || { echo "PERCEPTUAL FAILED $tag"; exit 1; }
done
rm -f "$dist/reserve/$uuid"
cd "$root"
"$py" tools/summarize_beta_extended.py || { echo "SUMMARY FAILED"; exit 1; }
"$py" tools/make_beta_extended_figure.py && "$py" tools/make_beta_extended_figure.py --f4-n 16 \
    || { echo "FIGURE FAILED"; exit 1; }
echo "ALL DONE $(date '+%m-%d %H:%M')"
