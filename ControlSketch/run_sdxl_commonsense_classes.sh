#!/usr/bin/env bash
set -uo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
gpu_id="${1:?Usage: $0 GPU_ID [SDXL_SAMPLES_DIR]}"
samples_dir="${2:-${SAMPLES_DIR:-$script_dir/../SDXL_samples}}"
output_dir="${OUTPUT_DIR:-$script_dir/output_sdxl_commonsense}"
cache_dir="${CACHE_DIR:-$output_dir/_semantic_cache}"
control_sketch_python="${CONTROL_SKETCH_PYTHON:-python}"
sam3_python="${SAM3_PYTHON:-/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python}"
commonsketch_elements_path="${COMMONSKETCH_ELEMENTS_PATH:-/home/takei/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json}"
stroke_counts=(16 24 32)

case "$gpu_id" in
    0) classes=(airplane flower rabbit) ;;
    1) classes=(bicycle fish teapot) ;;
    2) classes=(elephant house) ;;
    3) classes=(guitar horse) ;;
    *)
        echo "GPU_ID must be 0, 1, 2, or 3" >&2
        exit 1
        ;;
esac

if [[ ! -d "$samples_dir" ]]; then
    echo "SDXL sample directory does not exist: $samples_dir" >&2
    exit 1
fi
if ! command -v "$control_sketch_python" >/dev/null 2>&1; then
    echo "ControlSketch Python is not available: $control_sketch_python" >&2
    exit 1
fi
if [[ ! -x "$sam3_python" ]]; then
    echo "SAM3 Python is not executable: $sam3_python" >&2
    exit 1
fi
if [[ ! -f "$commonsketch_elements_path" ]]; then
    echo "CommonSketch metadata does not exist: $commonsketch_elements_path" >&2
    exit 1
fi

samples_dir=$(cd "$samples_dir" && pwd)
mkdir -p "$output_dir" "$cache_dir"
output_dir=$(cd "$output_dir" && pwd)
cache_dir=$(cd "$cache_dir" && pwd)

echo "GPU: $gpu_id"
echo "Classes: ${classes[*]}"
echo "Stroke counts: ${stroke_counts[*]}"
echo "Inputs: $samples_dir"
echo "Output: $output_dir"
echo "Cache: $cache_dir"

shopt -s nullglob
scheduled=0
skipped=0
failures=0

for object_name in "${classes[@]}"; do
    targets=("$samples_dir/$object_name"/*.npz)
    if [[ ${#targets[@]} -eq 0 ]]; then
        echo "WARNING: no .npz files found for class: $object_name" >&2
        failures=$((failures + 1))
        continue
    fi

    class_output_dir="$output_dir/$object_name"
    mkdir -p "$class_output_dir"

    for target in "${targets[@]}"; do
        sample=$(basename "$target" .npz)

        for num_strokes in "${stroke_counts[@]}"; do
            run_name="${sample}_${num_strokes}_strokes"
            result="$class_output_dir/$sample/$run_name/final_svg.svg"

            if [[ -s "$result" ]]; then
                echo "SKIP gpu=$gpu_id class=$object_name image=$sample strokes=$num_strokes"
                skipped=$((skipped + 1))
                continue
            fi

            echo "RUN gpu=$gpu_id class=$object_name image=$sample strokes=$num_strokes"
            scheduled=$((scheduled + 1))

            if ! (
                cd "$script_dir"
                CUDA_VISIBLE_DEVICES="$gpu_id" "$control_sketch_python" object_sketching.py \
                    --target "$target" \
                    --output_dir "$class_output_dir" \
                    --wandb_name "$run_name" \
                    --num_strokes "$num_strokes" \
                    --object_name "$object_name" \
                    --init_placement semantic \
                    --semantic_parts auto \
                    --semantic_segmenter sam3 \
                    --sam3_python "$sam3_python" \
                    --semantic_fallback error \
                    --save_svg_in_dict 0 \
                    --annotate_clip_score 0 \
                    --geo_anchor_weight 0 \
                    --geo_hold 0.2 \
                    --element_candidates commonsketch \
                    --candidate_filter all \
                    --use_caption false \
                    --commonsketch_elements_path "$commonsketch_elements_path" \
                    --cache_dir "$cache_dir"
            ); then
                echo "FAILED gpu=$gpu_id class=$object_name image=$sample strokes=$num_strokes" >&2
                failures=$((failures + 1))
            fi
        done
    done
done

echo "DONE gpu=$gpu_id scheduled=$scheduled skipped=$skipped failures=$failures"
if ((failures > 0)); then
    exit 1
fi
