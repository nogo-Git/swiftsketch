#!/usr/bin/env bash
# beta x n grid: after each chain phase (6, then 7) add DreamSIM / MS-SSIM and
# rewrite outputs/analysis/beta_grid/summary.txt. Stops if the chain stops.
set -uo pipefail
repo=$HOME/sketch/swiftsketch; logs=$repo/ControlSketch/output_v2_logs
py=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
for phase in 6 7; do
  until grep -q "^phase $phase done\|STOPPED" $logs/STATUS; do sleep 120; done
  if grep -q "STOPPED" $logs/STATUS; then echo "chain stopped: $(grep STOPPED $logs/STATUS | tail -1)"; exit 1; fi
  echo "phase $phase evaluated; perceptual $(date '+%m-%d %H:%M')"
  $py $repo/tools/run_beta_grid_perceptual.py --gpu 3 || { echo "perceptual failed"; exit 1; }
  $py $repo/tools/analyze_beta_grid.py > /dev/null || { echo "analysis failed"; exit 1; }
  echo "GRID_PHASE_${phase}_READY $(date '+%m-%d %H:%M')"
done
