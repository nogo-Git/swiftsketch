#!/usr/bin/env bash
# Task 2 of the tangling check: regenerate 10 lion images with the V2 teacher settings
# (object_sketching_table_v2.py --zero_order interior, mode d0b, beta 0.5, n = 16,
# seed 0; the arguments of run_one in run_v2_chain.sh) with --save_interval 50, so that
# svg_logs/ holds iterations 0, 50, ..., 2000 (0/100/.../500/750/1000/1500/2000 used).
#
#   R        outputs/tangle_check/rerun
#   inputs   outputs/teacher_v2/inputs/lion/<sample>.npz (read only)
#   cache    R/_semantic_cache (a copy of the teacher's SAM 3 cache of these 10 images)
#   runs     R/runs/lion/<sample>/<sample>_16_strokes_R16_s0/
#   claims   mkdir R/claims/<sample>; `info` (host, uuid, pid, start), `done` (end, s)
#   resume   per image: a run whose final_svg.svg exists is skipped; a claim without
#            `done` whose worker is gone is moved to R/stale/ by the scheduler, with
#            the partial run directory.
#   worker   one per (host, GPU UUID); before each claim the GPU must have no compute
#            process and < 1 GiB used, and R/vacate/<uuid> and R/STOP must not exist;
#            otherwise it exits after the image in progress.
#
# Usage: run_tangle_rerun.sh worker UUID | run_tangle_rerun.sh show SAMPLE
set -uo pipefail

main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
cs="$main_repo/ControlSketch"
R="$main_repo/outputs/tangle_check/rerun"
python_bin=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
sam3_python=/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python
elements_path="$HOME/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json"
export PATH="$(dirname "$python_bin"):$PATH"
host=$(hostname)

stamp() { date '+%m-%d %H:%M:%S'; }

command_for() {
    local sample=$1
    local run_name="${sample}_16_strokes_R16_s0"
    echo "$python_bin" object_sketching_table_v2.py --zero_order interior \
        --target "$main_repo/outputs/teacher_v2/inputs/lion/$sample.npz" \
        --output_dir "$R/runs/lion" --wandb_name "$run_name" \
        --num_strokes 16 --seed 0 --object_name lion \
        --save_svg_in_dict 0 --annotate_clip_score 0 \
        --init_placement semantic \
        --semantic_parts auto --semantic_segmenter sam3 \
        --sam3_python "$sam3_python" --sam3_confidence_threshold 0.3 \
        --semantic_fallback error --geo_anchor_weight 0 --geo_hold 0.2 \
        --element_candidates commonsketch --candidate_filter all --use_caption false \
        --element_source all --weight_source table --instance_floor per_element \
        --outline_budget_ratio 0.5 --union_area_check true --duplicate_mask_iou 0.9 \
        --commonsketch_elements_path "$elements_path" --cache_dir "$R/_semantic_cache" \
        --save_interval 50
}

final_of() { echo "$R/runs/lion/$1/$1_16_strokes_R16_s0/final_svg.svg"; }

gpu_free() {  # uuid -> 0 when no compute process and < 1 GiB used
    local u=$1 used procs
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$u" 2>/dev/null) || return 1
    procs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$u")
    (( ${used:-99999} < 1024 && procs == 0 ))
}

worker() {
    local uuid=$1 log="$R/logs/worker_${host}_$1.log" sample start
    mkdir -p "$R/logs" "$R/claims"
    exec >> "$log" 2>&1
    echo "$(stamp) START $host $uuid pid $$"
    while true; do
        [[ -e "$R/STOP" ]] && { echo "$(stamp) STOP"; break; }
        [[ -e "$R/vacate/$uuid" ]] && { echo "$(stamp) VACATED (vacate file)"; break; }
        gpu_free "$uuid" || { echo "$(stamp) VACATED (GPU not free)"; break; }
        sample=""
        while read -r s _; do
            [[ -z "$s" || "$s" == \#* ]] && continue
            [[ -s "$(final_of "$s")" ]] && continue
            mkdir "$R/claims/$s" 2>/dev/null || continue
            sample=$s; break
        done < "$R/selection.txt"
        [[ -z "$sample" ]] && { echo "$(stamp) NOTHING LEFT"; break; }
        printf 'host=%s uuid=%s pid=%s start=%s\n' "$host" "$uuid" "$$" "$(date +%s)" > "$R/claims/$sample/info"
        echo "$(stamp) RUN $sample"
        start=$SECONDS
        (cd "$cs" && CUDA_VISIBLE_DEVICES=$uuid HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
            $(command_for "$sample"))
        if [[ -s "$(final_of "$sample")" ]]; then
            echo "end=$(date +%s) seconds=$((SECONDS - start))" > "$R/claims/$sample/done"
            echo "$(stamp) DONE $sample $((SECONDS - start))s"
        else
            echo "$(stamp) FAIL $sample"
            echo "fail=$(date +%s)" >> "$R/claims/$sample/info"
            mv "$R/claims/$sample" "$R/stale/$sample.$(date +%s)" 2>/dev/null || true
            break
        fi
    done
    echo "$(stamp) EXIT"
}

mkdir -p "$R/stale" "$R/vacate"
case ${1:-} in
    worker) worker "$2" ;;
    show) command_for "$2" ;;
    *) echo "usage: $0 worker UUID | show SAMPLE" >&2; exit 2 ;;
esac
