#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
shard_index="${1:?Usage: $0 SHARD_INDEX GPU_ID [SAMPLES_DIR]}"
gpu_id="${2:?Usage: $0 SHARD_INDEX GPU_ID [SAMPLES_DIR]}"
shard_count="${SHARD_COUNT:-4}"
samples_dir="${3:-${SAMPLES_DIR:-$script_dir/../SDXL_samples}}"
output_root="${OUTPUT_ROOT:-$script_dir/output_sketches/element_candidates}"
control_python="${CONTROL_SKETCH_PYTHON:-python}"
sam3_python="${SAM3_PYTHON:-python}"
commonsketch_json="${COMMONSKETCH_JSON:-$HOME/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json}"
visibility_root="${REFERENCE_VISIBILITY_ROOT:-$HOME/sketch/eval/outputs_eval_20260825}"
candidate_filter="${CANDIDATE_FILTER:-visible}"
vlm_seed="${VLM_SEED:-0}"
read -r -a conditions <<< "${CONDITIONS:-C0 C1 C2 C3}"
read -r -a seeds <<< "${SEEDS:-0 1 2}"
stroke_counts=(16 24 32)

if ! [[ "$shard_index" =~ ^[0-9]+$ ]] || ((shard_index >= shard_count)); then
    echo "SHARD_INDEX must be in [0, SHARD_COUNT)" >&2
    exit 1
fi
if [[ ! -d "$samples_dir" ]]; then
    echo "Samples do not exist: $samples_dir" >&2
    exit 1
fi
if ((${#seeds[@]} < 3)); then
    echo "At least three seeds are required" >&2
    exit 1
fi

mapfile -d '' targets < <(find "$samples_dir" -mindepth 2 -maxdepth 2 -type f \
    \( -iname '*.npz' -o -iname '*.npy' \) -print0 | sort -z)

for condition in "${conditions[@]}"; do
    case "$condition" in
        C0) element_candidates=none; use_caption=false ;;
        C1) element_candidates=none; use_caption=true ;;
        C2) element_candidates=commonsketch; use_caption=false ;;
        C3) element_candidates=commonsketch; use_caption=true ;;
        *) echo "Unsupported condition: $condition" >&2; exit 1 ;;
    esac
    condition_root="$output_root/$condition"
    cache_dir="$condition_root/cache"
    mkdir -p "$cache_dir"

    for ((index=shard_index; index<${#targets[@]}; index+=shard_count)); do
        target=${targets[index]}
        class_name=$(basename "$(dirname "$target")")
        sample=$(basename "${target%.*}")
        target_output="$condition_root/$class_name"
        for strokes in "${stroke_counts[@]}"; do
            for seed in "${seeds[@]}"; do
                run_name="${sample}_${strokes}_strokes_seed${seed}"
                result="$target_output/$sample/$run_name/final_svg.svg"
                if [[ -s "$result" ]]; then
                    echo "SKIP $condition $class_name/$sample n=$strokes seed=$seed"
                    continue
                fi
                echo "RUN $condition $class_name/$sample n=$strokes seed=$seed"
                (
                    cd "$script_dir"
                    CUDA_VISIBLE_DEVICES="$gpu_id" "$control_python" object_sketching.py \
                        --target "$target" --output_dir "$target_output" \
                        --cache_dir "$cache_dir" --wandb_name "$run_name" \
                        --num_iter 2000 --num_strokes "$strokes" --seed "$seed" \
                        --vlm_seed "$vlm_seed" --object_name "$class_name" \
                        --init_placement semantic --semantic_parts auto \
                        --semantic_segmenter sam3 --sam3_python "$sam3_python" \
                        --semantic_fallback error --save_svg_in_dict 0 \
                        --annotate_clip_score 0 --geo_anchor_weight 0 \
                        --geo_hold 0.3 --geo_pos_weight 0.1 \
                        --geo_cov_weight 0.1 --geo_decay 0.3 --grad_log false \
                        --element_candidates "$element_candidates" \
                        --candidate_filter "$candidate_filter" \
                        --use_caption "$use_caption" \
                        --commonsketch_elements_path "$commonsketch_json" \
                        --reference_visibility_root "$visibility_root"
                )
            done
        done
    done
done
