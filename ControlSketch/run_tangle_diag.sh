#!/usr/bin/env bash
# Task 4 of the tangling check (diagnostic, not a method change): which term makes the
# strokes straddle. 10 lion images (outputs/tangle_check/diag/selection.txt, the same as
# rerun/selection.txt), n = 16, seed 0, three conditions with the V2 teacher arguments
# (run_one of run_v2_chain.sh, mode d0b, beta 0.5, object_sketching_table_v2.py
# --zero_order interior):
#   v2       as is
#   posonly  --geo_cov_weight 0   (coverage removed, position only)
#   covonly  --geo_pos_weight 0   (position removed, coverage only)
# --save_interval 20 (svg_logs every 20 iterations; 0-400 by 20 and 100s after are used),
# run through tools/tangle_diag_run.py, which records per-step control points and the
# gradients of each term into <run>/diag_grads.npz (see that file).
#
#   D        outputs/tangle_check/diag
#   jobs     D/jobs.txt  "<cond> <sample>", image by image (v2, posonly, covonly)
#   runs     D/runs/<cond>/lion/<sample>/<sample>_16_strokes_<cond>_s0/
#   claims   mkdir D/claims/<cond>__<sample>; `info` (host, uuid, pid, start), `done`
#   resume   per run: final_svg.svg and diag_grads.npz present -> skipped; a claim without
#            `done` whose worker is gone is moved to D/stale/ by tools/tangle_diag_sched.py
#            together with the partial run directory (redone from the start).
#   worker   one per (host, GPU UUID); before each claim the GPU must have no compute
#            process and < 1 GiB used, and D/vacate/<uuid>, D/STOP must not exist;
#            otherwise it exits after the run in progress.
#   failure  a failed run is moved to D/stale/<cond>__<sample>.fail.<t>; after 2 failures
#            the job is skipped.
#
# Usage: run_tangle_diag.sh worker UUID | run_tangle_diag.sh show COND SAMPLE
set -uo pipefail

main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
cs="$main_repo/ControlSketch"
D="$main_repo/outputs/tangle_check/diag"
python_bin=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
sam3_python=/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python
elements_path="$HOME/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json"
export PATH="$(dirname "$python_bin"):$PATH"
host=$(hostname)

stamp() { date '+%m-%d %H:%M:%S'; }

run_dir() { echo "$D/runs/$1/lion/$2/$2_16_strokes_$1_s0"; }

args_for() {
    local cond=$1 sample=$2 extra=()
    case $cond in
        v2) extra=() ;;
        posonly) extra=(--geo_cov_weight 0) ;;
        covonly) extra=(--geo_pos_weight 0) ;;
        *) echo "unknown condition $cond" >&2; return 1 ;;
    esac
    echo --zero_order interior \
        --target "$main_repo/outputs/teacher_v2/inputs/lion/$sample.npz" \
        --output_dir "$D/runs/$cond/lion" --wandb_name "${sample}_16_strokes_${cond}_s0" \
        --num_strokes 16 --seed 0 --object_name lion \
        --save_svg_in_dict 0 --annotate_clip_score 0 \
        --init_placement semantic \
        --semantic_parts auto --semantic_segmenter sam3 \
        --sam3_python "$sam3_python" --sam3_confidence_threshold 0.3 \
        --semantic_fallback error --geo_anchor_weight 0 --geo_hold 0.2 \
        --element_candidates commonsketch --candidate_filter all --use_caption false \
        --element_source all --weight_source table --instance_floor per_element \
        --outline_budget_ratio 0.5 --union_area_check true --duplicate_mask_iou 0.9 \
        --commonsketch_elements_path "$elements_path" --cache_dir "$D/_semantic_cache" \
        --save_interval 20 "${extra[@]}"
}

complete() { [[ -s "$(run_dir "$1" "$2")/final_svg.svg" && -s "$(run_dir "$1" "$2")/diag_grads.npz" ]]; }

gpu_free() {
    local u=$1 used procs
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$u" 2>/dev/null) || return 1
    procs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$u")
    (( ${used:-99999} < 1024 && procs == 0 ))
}

worker() {
    local uuid=$1 log="$D/logs/worker_${host}_$1.log" cond sample job start rd
    mkdir -p "$D/logs" "$D/claims"
    exec >> "$log" 2>&1
    echo "$(stamp) START $host $uuid pid $$"
    while true; do
        [[ -e "$D/STOP" ]] && { echo "$(stamp) STOP"; break; }
        [[ -e "$D/vacate/$uuid" ]] && { echo "$(stamp) VACATED (vacate file)"; break; }
        gpu_free "$uuid" || { echo "$(stamp) VACATED (GPU not free)"; break; }
        job=""
        while read -r c s; do
            [[ -z "$c" ]] && continue
            complete "$c" "$s" && continue
            (( $(ls "$D/stale" | grep -c "^${c}__$s\.fail\.") >= 2 )) && continue
            mkdir "$D/claims/${c}__$s" 2>/dev/null || continue
            job="$c $s"; break
        done < "$D/jobs.txt"
        [[ -z "$job" ]] && { echo "$(stamp) NOTHING LEFT"; break; }
        read -r cond sample <<< "$job"
        printf 'host=%s uuid=%s pid=%s start=%s\n' "$host" "$uuid" "$$" "$(date +%s)" \
            > "$D/claims/${cond}__$sample/info"
        echo "$(stamp) RUN $cond $sample"
        start=$SECONDS
        rd=$(run_dir "$cond" "$sample")
        mkdir -p "$rd"
        (cd "$cs" && CUDA_VISIBLE_DEVICES=$uuid HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
            TANGLE_DIAG_OUT="$rd/diag_grads.npz" \
            "$python_bin" "$main_repo/tools/tangle_diag_run.py" $(args_for "$cond" "$sample"))
        if complete "$cond" "$sample"; then
            echo "end=$(date +%s) seconds=$((SECONDS - start))" > "$D/claims/${cond}__$sample/done"
            echo "$(stamp) DONE $cond $sample $((SECONDS - start))s"
        else
            echo "$(stamp) FAIL $cond $sample"
            mv "$D/claims/${cond}__$sample" "$D/stale/${cond}__$sample.fail.$(date +%s)" 2>/dev/null || true
            break
        fi
    done
    echo "$(stamp) EXIT"
}

mkdir -p "$D/stale" "$D/vacate"
case ${1:-} in
    worker) worker "$2" ;;
    show) echo "$python_bin $main_repo/tools/tangle_diag_run.py $(args_for "$2" "$3")" ;;
    *) echo "usage: $0 worker UUID | show COND SAMPLE" >&2; exit 2 ;;
esac
