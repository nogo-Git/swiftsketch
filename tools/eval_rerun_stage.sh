#!/usr/bin/env bash
# Usage: tools/eval_rerun_stage.sh RUNS_ROOT PREFIX GPU TAG...
# Writes outputs/analysis/${PREFIX}_eval_inputs, ${PREFIX}_eval, ${PREFIX}_edge_prf.csv
set -euo pipefail
runs="$1"; prefix="$2"; gpu="$3"; shift 3
root=/home/takei/sketch/swiftsketch; A=$root/outputs/analysis
py=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
qpy=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env_qwen/bin/python
cd $root
$py tools/build_stage1_eval_inputs.py --runs "$runs" --output-dir $A/${prefix}_eval_inputs --conditions "$@"
$py tools/measure_edge_prf.py --inputs $A/${prefix}_eval_inputs --conditions "$@" --output $A/${prefix}_edge_prf.csv
mkdir -p $A/${prefix}_eval/logs
cd /home/takei/sketch/eval/element_evaluator
for tag in "$@"; do
  echo "=== $tag $(date +%H:%M:%S) ===" >> $A/${prefix}_eval/logs/evaluator.log
  CUDA_VISIBLE_DEVICES=$gpu $qpy scripts/evaluate_directory.py --input_csv $A/${prefix}_eval_inputs/$tag.csv \
     --output_csv $A/${prefix}_eval/${tag}_scores.csv --output_json_dir $A/${prefix}_eval/${tag}_details >> $A/${prefix}_eval/logs/evaluator.log 2>&1
done
echo "ALL DONE $(date +%H:%M:%S)" >> $A/${prefix}_eval/logs/evaluator.log
