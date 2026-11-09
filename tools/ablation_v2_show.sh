#!/usr/bin/env bash
# Print the command line that run_main_v2_dist.sh ran for one V2_n16_s0 image
# (run_one of ControlSketch/run_v2_chain.sh at git HEAD, mode d0b, beta 0.5, the v2
# wrapper with --zero_order interior), without running anything on a GPU.
# run_one makes the class directory, so OUT_BASE is a scratch directory (SHOW_BASE);
# tools/ablation_v2.py maps it back to outputs/main_v2 or outputs/ablation_v2.
# The HEAD files run_one reads (object_sketching*.py, config.py, losses, configs/element_weights_v2)
# are those of main_v2: nothing under them has been committed since 1bdacf8ed16.
# Usage: SHOW_BASE=DIR tools/ablation_v2_show.sh CLASS NPZ
set -uo pipefail
main_repo=/home/takei/sketch/swiftsketch
self_dir=$main_repo/ControlSketch
export OUT_BASE=${SHOW_BASE:?set SHOW_BASE}
export SEED_CACHE=$main_repo/ControlSketch/output_dedup_seed_cache
eval "$(git -C "$main_repo" show "HEAD:ControlSketch/run_v2_chain.sh" \
        | sed -n '/^script_dir=/,/^worker() {/p' | sed '$d' \
        | sed "s|^script_dir=.*|script_dir=$self_dir|")"
real_python=$python_bin
review_python() {
    local script=$1; shift
    echo "$real_python" "${script/object_sketching.py/object_sketching_table_v2.py}" --zero_order interior "$@"
}
python_bin=review_python
wait_gpu_idle() { :; }
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}
run_one runs V2_n16_s0 16 0 0.5 d0b "$1" "$2" | grep -v -E '^(RUN|DONE|SKIP) '
exit 0
