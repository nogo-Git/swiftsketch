#!/usr/bin/env bash
# The v2 runs: duplicate-mask rule on, every phase after the (a) rerun.
#
#   1  D0b n=16/24/32 seed 0, only the images whose element set the rule changes
#   2  K-Means init + geometry loss on the D0b element reference, seed 0
#   3  D0b seeds 1 and 2, n=16/24/32
#   4  K-Means with no geometry loss (the ControlSketch baseline), seeds 0-2
#   5  D0b beta 0.35 and 0.20, n=16, seed 0
#   6  beta x n grid: n=24/32, beta 0.35/0.25           (PHASES="6 7")
#   7  beta x n grid: n=24/32 beta 0.15, n=16 beta 0.25/0.15
#   8  geometry-loss ablation, n=16 seed 0: no SDS, position only, coverage only
#   9  ablation n=24/32: no SDS
#  10  D0b n=32 beta 0.35 seeds 1-2; K-Means + geo seeds 1-2, n=16/24/32
#  11  ablation n=24/32: position only, coverage only
#  12  D0b with the unreviewed VLM weights (configs/element_weights_raw/tables_orig), seed 0
#  13  D0b beta 1.00/0.80/0.65, n=16/24/32, seed 0 (beta 1.00: every stroke on the
#      outline, the elements stay in the geometry reference)
#
# GPUS may list indices or UUIDs. A worker waits before each job until its GPU
# holds less than GPU_IDLE_MIB of memory, so a GPU someone else took is left alone.
#
# Code comes from this checkout; outputs go to OUT_BASE, never over an existing
# run. Jobs are pulled from a shared queue by one worker per GPU. After each
# phase the outputs are evaluated (F4, Coverage, Recognition) into
# outputs/analysis/v2_*, and the chain stops at the first phase with a failure.
#
# Usage: nohup ./run_v2_chain.sh [FIRST_PHASE] > $OUT_BASE/output_v2_logs/chain.log 2>&1 &
set -uo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd "$script_dir/.." && pwd)
main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
out_base="${OUT_BASE:-$main_repo/ControlSketch}"
analysis="$main_repo/outputs/analysis"
samples_dir="${SAMPLES_DIR:-$main_repo/SDXL_samples}"
seed_cache="${SEED_CACHE:-$out_base/output_dedup_seed_cache}"
changed_list="${CHANGED_LIST:-$analysis/duplicate_rule/changed_images.txt}"
python_bin="${CONTROL_SKETCH_PYTHON:-/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python}"
# make_video calls ffmpeg, which lives in the same environment.
export PATH="$(dirname "$python_bin"):$PATH"
sam3_python="${SAM3_PYTHON:-/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python}"
elements_path="${COMMONSKETCH_ELEMENTS_PATH:-$HOME/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json}"
gpus=(${GPUS:-0 1 2 3})
first_phase="${1:-1}"
logs="$out_base/output_v2_logs"
classes=(airplane bicycle elephant fish flower guitar horse house rabbit teapot)
mkdir -p "$logs"

for path in "$samples_dir" "$elements_path" "$sam3_python" "$seed_cache" "$changed_list"; do
    [[ -e "$path" ]] || { echo "missing: $path" >&2; exit 1; }
done

ablate_tag() { case $1 in nosds) echo NoSDS ;; posonly) echo PosOnly ;; covonly) echo CovOnly ;; esac; }

wait_gpu_idle() {
    local used
    while used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" 2>/dev/null) \
            && (( ${used:-0} > ${GPU_IDLE_MIB:-1000} )); do
        echo "WAIT  gpu=$1 busy ${used}MiB $(date +%H:%M:%S)"; sleep 300
    done
}

# job line: root|tag|n|seed|beta|mode|image_filter
phase_jobs() {
    local phase=$1 n seed
    case "$phase" in
        1) for n in 16 24 32; do echo "output_v2_d0b|D0b_n${n}_s0|$n|0|0.5|d0b|changed"; done ;;
        2) for n in 16 24 32; do echo "output_v2_kmgeo|KMgeo_n${n}_s0|$n|0|0.5|kmgeo|all"; done ;;
        3) for seed in 1 2; do for n in 16 24 32; do
               echo "output_v2_d0b|D0b_n${n}_s${seed}|$n|$seed|0.5|d0b|all"; done; done ;;
        4) for seed in 0 1 2; do for n in 16 24 32; do
               echo "output_v2_kmeans|KM_n${n}_s${seed}|$n|$seed|0.5|km|all"; done; done ;;
        5) echo "output_v2_d0b|D0b_b035_n16_s0|16|0|0.35|d0b|all"
           echo "output_v2_d0b|D0b_b020_n16_s0|16|0|0.20|d0b|all" ;;
        # beta x n grid. n0 = round(beta n); the two n0 = 8 cells come first.
        6) echo "output_v2_d0b|D0b_b035_n24_s0|24|0|0.35|d0b|all"
           echo "output_v2_d0b|D0b_b025_n32_s0|32|0|0.25|d0b|all"
           echo "output_v2_d0b|D0b_b025_n24_s0|24|0|0.25|d0b|all"
           echo "output_v2_d0b|D0b_b035_n32_s0|32|0|0.35|d0b|all" ;;
        8) for mode in nosds posonly covonly; do
               echo "output_v2_ablate|$(ablate_tag $mode)_n16_s0|16|0|0.5|$mode|all"; done ;;
        9) for n in 24 32; do echo "output_v2_ablate|NoSDS_n${n}_s0|$n|0|0.5|nosds|all"; done ;;
        10) for seed in 1 2; do echo "output_v2_d0b|D0b_b035_n32_s${seed}|32|$seed|0.35|d0b|all"; done
            for seed in 1 2; do for n in 16 24 32; do
                echo "output_v2_kmgeo|KMgeo_n${n}_s${seed}|$n|$seed|0.5|kmgeo|all"; done; done ;;
        12) for n in 16 24 32; do echo "output_v2_vlmw|D0bVLMW_n${n}_s0|$n|0|0.5|d0bvlmw|all"; done ;;
        13) for beta in 1.00 0.80 0.65; do for n in 16 24 32; do
                echo "output_v2_betahi|D0b_b${beta/./}_n${n}_s0|$n|0|$beta|d0b|all"; done; done ;;
        11) for mode in posonly covonly; do for n in 24 32; do
                echo "output_v2_ablate|$(ablate_tag $mode)_n${n}_s0|$n|0|0.5|$mode|all"; done; done ;;
        7) echo "output_v2_d0b|D0b_b015_n24_s0|24|0|0.15|d0b|all"
           echo "output_v2_d0b|D0b_b015_n32_s0|32|0|0.15|d0b|all"
           echo "output_v2_d0b|D0b_b025_n16_s0|16|0|0.25|d0b|all"
           echo "output_v2_d0b|D0b_b015_n16_s0|16|0|0.15|d0b|all" ;;
    esac
}

run_one() {
    local root=$1 tag=$2 n=$3 seed=$4 beta=$5 mode=$6 object_name=$7 target=$8
    local sample; sample=$(basename "$target" .npz)
    local class_dir="$out_base/$root/$tag/$object_name"
    local run_name="${sample}_${n}_strokes_${tag}"
    [[ -s "$class_dir/$sample/$run_name/final_svg.svg" ]] && { echo "SKIP  $tag $sample"; return 0; }
    mkdir -p "$class_dir"
    local common=(--target "$target" --output_dir "$class_dir" --wandb_name "$run_name"
        --num_strokes "$n" --seed "$seed" --object_name "$object_name"
        --save_svg_in_dict 0 --annotate_clip_score 0)
    local semantic=(--semantic_parts auto --semantic_segmenter sam3
        --sam3_python "$sam3_python" --sam3_confidence_threshold 0.3
        --semantic_fallback error --geo_anchor_weight 0 --geo_hold 0.2
        --element_candidates commonsketch --candidate_filter all --use_caption false
        --element_source all --weight_source table --instance_floor per_element
        --outline_budget_ratio "$beta" --union_area_check true --duplicate_mask_iou 0.9
        --commonsketch_elements_path "$elements_path" --cache_dir "$out_base/$root/_semantic_cache")
    local extra
    case "$mode" in
        d0b)   extra=(--init_placement semantic "${semantic[@]}") ;;
        kmgeo) extra=(--init_placement kmeans --geo_reference elements "${semantic[@]}") ;;
        km)    extra=(--init_placement kmeans --geo_pos_weight 0 --geo_cov_weight 0
                      --geo_tan_weight 0 --grad_log false) ;;
        nosds)   extra=(--init_placement semantic "${semantic[@]}" --sds_loss_weight 0) ;;
        posonly) extra=(--init_placement semantic "${semantic[@]}" --geo_cov_weight 0) ;;
        covonly) extra=(--init_placement semantic "${semantic[@]}" --geo_pos_weight 0) ;;
        d0bvlmw) extra=(--init_placement semantic "${semantic[@]}"
                        --element_weight_root "$main_repo/configs/element_weights_raw/tables_orig") ;;
    esac
    wait_gpu_idle "$CUDA_VISIBLE_DEVICES"
    local start=$SECONDS
    echo "RUN   $tag $object_name/$sample $(date +%H:%M:%S)"
    (cd "$script_dir" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        "$python_bin" object_sketching.py "${common[@]}" "${extra[@]}") || return 1
    echo "DONE  $tag $object_name/$sample $((SECONDS - start))s"
    [[ -s "$class_dir/$sample/$run_name/final_svg.svg" ]]
}

worker() {
    local queue=$1 counter=$2 gpu=$3 failures=0 index line
    export CUDA_VISIBLE_DEVICES=$gpu
    while true; do
        index=$(flock "$counter" bash -c 'i=$(cat "$0"); echo $((i + 1)) > "$0"; echo "$i"' "$counter")
        line=$(sed -n "$((index + 1))p" "$queue")
        [[ -z "$line" ]] && break
        IFS='|' read -r root tag n seed beta mode object_name target <<< "$line"
        if ! run_one "$root" "$tag" "$n" "$seed" "$beta" "$mode" "$object_name" "$target"; then
            echo "FAILED $tag $object_name/$(basename "$target" .npz)"; failures=$((failures + 1))
        fi
    done
    echo "WORKER_DONE gpu=$gpu failures=$failures"
    (( failures == 0 ))
}

run_phase() {
    local phase=$1 queue="$logs/phase${phase}_queue.txt" counter="$logs/phase${phase}_counter"
    : > "$queue"; echo 0 > "$counter"
    shopt -s nullglob
    while IFS='|' read -r root tag n seed beta mode filter; do
        # Each output root gets its own cache, copied once before any worker starts.
        if [[ "$mode" != km && ! -d "$out_base/$root/_semantic_cache" ]]; then
            mkdir -p "$out_base/$root"; cp -r "$seed_cache" "$out_base/$root/_semantic_cache"
        fi
        for object_name in "${classes[@]}"; do
            for target in "$samples_dir/$object_name"/*.npz; do
                if [[ "$filter" == changed ]] && ! grep -qx "$(basename "$target" .npz)" "$changed_list"; then
                    continue
                fi
                # SAMPLE_FILTER="a_1 b_2" restricts a phase to those images (smoke tests).
                if [[ -n "${SAMPLE_FILTER:-}" && " $SAMPLE_FILTER " != *" $(basename "$target" .npz) "* ]]; then
                    continue
                fi
                echo "$root|$tag|$n|$seed|$beta|$mode|$object_name|$target" >> "$queue"
            done
        done
    done < <(phase_jobs "$phase")
    echo "=== phase $phase: $(wc -l < "$queue") runs, $(date '+%m-%d %H:%M') ==="
    local pids=() status=0
    for gpu in "${gpus[@]}"; do
        worker "$queue" "$counter" "$gpu" > "$logs/phase${phase}_gpu${gpu}.log" 2>&1 &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    grep -h "^FAILED" "$logs"/phase${phase}_gpu*.log
    return $status
}

evaluate_phase() {
    local phase=$1 root tags
    for root in $(phase_jobs "$phase" | cut -d'|' -f1 | sort -u); do
        tags=$(phase_jobs "$phase" | awk -F'|' -v r="$root" '$1 == r {print $2}')
        # The evaluator loads a 7B VLM, so it runs only while no sketch job holds the GPU.
        wait_gpu_idle "${gpus[0]}"
        "$repo_dir/tools/eval_rerun_stage.sh" "$out_base/$root" "v2_${root#output_v2_}_p${phase}" \
            "${gpus[0]}" $tags || return 1
    done
    "$python_bin" "$repo_dir/tools/summarize_v2_phase.py" --phase "$phase" \
        > "$analysis/v2_summary_phase${phase}.txt" 2>&1
}

for phase in ${PHASES:-1 2 3 4 5}; do
    (( phase < first_phase )) && continue
    if ! run_phase "$phase"; then
        echo "STOPPED phase=$phase: failures above $(date '+%m-%d %H:%M')" | tee "$logs/STATUS"
        exit 1
    fi
    [[ -n "${SKIP_EVAL:-}" ]] && { echo "phase $phase run, evaluation skipped"; continue; }
    if ! evaluate_phase "$phase"; then
        echo "STOPPED phase=$phase: evaluation failed $(date '+%m-%d %H:%M')" | tee "$logs/STATUS"
        exit 1
    fi
    echo "phase $phase done $(date '+%m-%d %H:%M')" | tee -a "$logs/STATUS"
done
echo "ALL PHASES DONE $(date '+%m-%d %H:%M')" | tee -a "$logs/STATUS"
