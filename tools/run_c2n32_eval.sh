#!/usr/bin/env bash
# Evaluation of C2 at n = 32 (run_c2n32_dist.sh); a copy of tools/run_review_eval.sh
# with the same tools and settings, written under outputs/review_c2c3/c2_n32/analysis/:
#   <cond>_eval_inputs/, <cond>_edge_prf.csv (F/P/R and n_sketch_px, the skeleton
#   pixel count), <cond>_eval/ (Recognition), perceptual/<tag>.json
# then tools/compare_c2_allocation.py --n 32, tools/summarize_c2_n32.py, and
# dist/eval/<cond>.done.
# Usage: tools/run_c2n32_eval.sh C2 GPU_UUID
set -euo pipefail
cond=$1; uuid=$2
root=/home/takei/sketch/swiftsketch
base=$root/outputs/review_c2c3/c2_n32; A=$base/analysis; dist=$base/dist
py=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
qpy=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env_qwen/bin/python
script=$HOME/sketch/eval/compute_xdog_perceptual_scores.py
tags=(${cond}_n32_s0)
echo "eval $cond on $(hostname) $uuid start $(date '+%m-%d %H:%M')"
mkdir -p "$A"
cd "$root"
$py tools/build_stage1_eval_inputs.py --runs "$base/runs" --output-dir "$A/${cond}_eval_inputs" \
    --conditions "${tags[@]}"
$py tools/measure_edge_prf.py --inputs "$A/${cond}_eval_inputs" --conditions "${tags[@]}" \
    --output "$A/${cond}_edge_prf.csv"
mkdir -p "$A/${cond}_eval/logs" "$A/perceptual"
for tag in "${tags[@]}"; do
    echo "recognition $tag $(date '+%H:%M')"
    (cd /home/takei/sketch/eval/element_evaluator && CUDA_VISIBLE_DEVICES=$uuid $qpy scripts/evaluate_directory.py \
        --input_csv "$A/${cond}_eval_inputs/$tag.csv" --output_csv "$A/${cond}_eval/${tag}_scores.csv" \
        --output_json_dir "$A/${cond}_eval/${tag}_details" >> "$A/${cond}_eval/logs/evaluator.log" 2>&1)
done
for tag in "${tags[@]}"; do
    out=$A/perceptual/$tag.json
    [[ -s "$out" ]] && continue
    echo "perceptual $tag $(date '+%H:%M')"
    (cd "$(dirname "$script")" && CUDA_VISIBLE_DEVICES=$uuid "$qpy" "$script" \
        --input-csv "$A/${cond}_eval_inputs/$tag.csv" --output "$out" --device cuda)
done
$py tools/compare_c2_allocation.py --n 32
$py tools/summarize_c2_n32.py
touch "$dist/eval/$cond.done"
echo "eval $cond ALL DONE $(date '+%m-%d %H:%M')"
