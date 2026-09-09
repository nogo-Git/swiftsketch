#!/usr/bin/env bash
# Stage 1 of the element-recovery experiment: four conditions, n=16, one seed.
#
# GPUs are assigned per IMAGE, never per condition. Every condition therefore
# spans all GPUs, and the four conditions for one image share a GPU, so a
# within-image comparison across conditions carries no hardware difference.
set -uo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
gpu_slot="${1:?Usage: $0 GPU_SLOT [N_SLOTS]}"
n_slots="${2:-4}"

samples_dir="${SAMPLES_DIR:-$script_dir/../SDXL_samples}"
output_root="${OUTPUT_DIR:-$script_dir/output_stage1}"
cache_root="${CACHE_DIR:-$output_root/_semantic_cache}"
python_bin="${CONTROL_SKETCH_PYTHON:-/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python}"
sam3_python="${SAM3_PYTHON:-/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python}"
elements_path="${COMMONSKETCH_ELEMENTS_PATH:-$HOME/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json}"
num_strokes="${NUM_STROKES:-16}"
seed="${SEED:-0}"
classes=(airplane bicycle elephant fish flower guitar horse house rabbit teapot)

# condition | element_source | weight_source | instance_floor | sam3 threshold
#
# The union area check is on in every condition, D0 included. It affects one
# element-image in 450, and keeping it uniform means each pair of conditions
# differs only in the factor being studied. Exact historical behaviour is
# --union_area_check false.
conditions=(
    "D0|vlm_filtered|vlm|per_element|0.5"
    "D0c|vlm_filtered|vlm|per_element|0.3"
    "D0b|all|table|per_element|0.3"
    "D1|all|table|none|0.3"
)

for path in "$samples_dir" "$elements_path" "$sam3_python"; do
    [[ -e "$path" ]] || { echo "missing: $path" >&2; exit 1; }
done
# The enumeration cache must be warm: the VLM lives in a separate environment
# and cannot be loaded from here. Seed it from the baseline runs, which used
# the same prompt and therefore the same entry hash.
seed_cache="${SEED_CACHE:-$script_dir/output_sdxl_commonsense/_semantic_cache}"
mkdir -p "$output_root" "$cache_root"
if [[ -d "$seed_cache" ]] && [[ -z "$(ls -A "$cache_root" 2>/dev/null)" ]]; then
    echo "seeding enumeration cache from $seed_cache"
    cp -r "$seed_cache"/. "$cache_root"/
fi
output_root=$(cd "$output_root" && pwd)
cache_root=$(cd "$cache_root" && pwd)
samples_dir=$(cd "$samples_dir" && pwd)

shopt -s nullglob
targets=()
for object_name in "${classes[@]}"; do
    for target in "$samples_dir/$object_name"/*.npz; do
        targets+=("$object_name|$target")
    done
done
echo "slot $gpu_slot/$n_slots: ${#targets[@]} images, ${#conditions[@]} conditions"

scheduled=0; skipped=0; failures=0; index=-1
for entry in "${targets[@]}"; do
    index=$((index + 1))
    # Image-major assignment: this image's conditions all land on this GPU.
    (( index % n_slots == gpu_slot )) || continue

    object_name="${entry%%|*}"
    target="${entry#*|}"
    sample=$(basename "$target" .npz)

    for spec in "${conditions[@]}"; do
        IFS='|' read -r cond element_source weight_source floor threshold <<< "$spec"
        run_name="${sample}_${num_strokes}_strokes_${cond}"
        class_dir="$output_root/$cond/$object_name"
        result="$class_dir/$sample/$run_name/final_svg.svg"

        if [[ -s "$result" ]]; then
            echo "SKIP  $cond $object_name/$sample"
            skipped=$((skipped + 1))
            continue
        fi
        mkdir -p "$class_dir"
        echo "RUN   $cond $object_name/$sample gpu_slot=$gpu_slot"
        scheduled=$((scheduled + 1))

        if ! (
            cd "$script_dir"
            CUDA_VISIBLE_DEVICES="$gpu_slot" \
            HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
            "$python_bin" object_sketching.py \
                --target "$target" \
                --output_dir "$class_dir" \
                --wandb_name "$run_name" \
                --num_strokes "$num_strokes" \
                --seed "$seed" \
                --object_name "$object_name" \
                --init_placement semantic \
                --semantic_parts auto \
                --semantic_segmenter sam3 \
                --sam3_python "$sam3_python" \
                --sam3_confidence_threshold "$threshold" \
                --semantic_fallback error \
                --save_svg_in_dict 0 \
                --annotate_clip_score 0 \
                --geo_anchor_weight 0 \
                --geo_hold 0.2 \
                --element_candidates commonsketch \
                --candidate_filter all \
                --use_caption false \
                --element_source "$element_source" \
                --weight_source "$weight_source" \
                --instance_floor "$floor" \
                --outline_budget_ratio 0.5 \
                --union_area_check true \
                --commonsketch_elements_path "$elements_path" \
                --cache_dir "$cache_root"
        ); then
            echo "FAILED $cond $object_name/$sample" >&2
            failures=$((failures + 1))
        fi
    done
done

echo "DONE slot=$gpu_slot scheduled=$scheduled skipped=$skipped failures=$failures"
(( failures == 0 ))
