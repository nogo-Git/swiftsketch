#!/usr/bin/env bash
# Seed expansion, narrowed: D0b and D1 only, n in {16, 24}, two extra seeds.
#
# D0b wins at n=16 and D1 wins at n=24, by +0.009 and +0.003 in F4. Both points
# need seeds before the reversal can be called real, so n=16 is included as
# well as n=24. n=32 stays at one seed: it is there for the trend.
set -uo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
gpu_slot="${1:?Usage: $0 GPU_SLOT [N_SLOTS]}"
n_slots="${2:-4}"

samples_dir="${SAMPLES_DIR:-$script_dir/../SDXL_samples}"
output_root="${OUTPUT_DIR:-$script_dir/output_stage5_seeds}"
cache_root="${CACHE_DIR:-$output_root/_semantic_cache}"
python_bin="${CONTROL_SKETCH_PYTHON:-/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python}"
sam3_python="${SAM3_PYTHON:-/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python}"
elements_path="${COMMONSKETCH_ELEMENTS_PATH:-$HOME/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json}"
classes=(airplane bicycle elephant fish flower guitar horse house rabbit teapot)

# condition | element_source | weight_source | instance_floor | threshold
conditions=("D0b|all|table|per_element|0.3" "D1|all|table|none|0.3")
stroke_counts=(16 24)
seeds=(1 2)

for path in "$samples_dir" "$elements_path" "$sam3_python"; do
    [[ -e "$path" ]] || { echo "missing: $path" >&2; exit 1; }
done
seed_cache="${SEED_CACHE:-$script_dir/output_stage1/_semantic_cache}"
mkdir -p "$output_root" "$cache_root"
if [[ -d "$seed_cache" ]] && [[ -z "$(ls -A "$cache_root" 2>/dev/null)" ]]; then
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
echo "slot $gpu_slot/$n_slots: ${#targets[@]} images x ${#conditions[@]} cond x ${#stroke_counts[@]} n x ${#seeds[@]} seeds"

# GPU 3 is an RTX A4000, the others are A5000s. In the n=32 run the A4000 slot
# was still going after the other three had finished, so images are dealt out
# in proportion to measured speed (1 : 1 : 1 : 0.85) rather than evenly. That
# gives 13/13/13/11 images, which lands all four slots within twelve minutes of
# each other instead of leaving one to finish alone.
assignment=(0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2)

scheduled=0; skipped=0; failures=0; index=-1
for entry in "${targets[@]}"; do
    index=$((index + 1))
    (( assignment[index] == gpu_slot )) || continue
    object_name="${entry%%|*}"; target="${entry#*|}"
    sample=$(basename "$target" .npz)

    for seed in "${seeds[@]}"; do
      for num_strokes in "${stroke_counts[@]}"; do
        for spec in "${conditions[@]}"; do
            IFS='|' read -r cond element_source weight_source floor threshold <<< "$spec"
            tag="${cond}_n${num_strokes}_s${seed}"
            run_name="${sample}_${num_strokes}_strokes_${tag}"
            class_dir="$output_root/$tag/$object_name"
            result="$class_dir/$sample/$run_name/final_svg.svg"
            if [[ -s "$result" ]]; then
                echo "SKIP  $tag $object_name/$sample"; skipped=$((skipped + 1)); continue
            fi
            mkdir -p "$class_dir"
            echo "RUN   $tag $object_name/$sample gpu_slot=$gpu_slot"
            scheduled=$((scheduled + 1))
            if ! (
                cd "$script_dir"
                CUDA_VISIBLE_DEVICES="$gpu_slot" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
                "$python_bin" object_sketching.py \
                    --target "$target" --output_dir "$class_dir" --wandb_name "$run_name" \
                    --num_strokes "$num_strokes" --seed "$seed" --object_name "$object_name" \
                    --init_placement semantic --semantic_parts auto --semantic_segmenter sam3 \
                    --sam3_python "$sam3_python" --sam3_confidence_threshold "$threshold" \
                    --semantic_fallback error --save_svg_in_dict 0 --annotate_clip_score 0 \
                    --geo_anchor_weight 0 --geo_hold 0.2 \
                    --element_candidates commonsketch --candidate_filter all --use_caption false \
                    --element_source "$element_source" --weight_source "$weight_source" \
                    --instance_floor "$floor" --outline_budget_ratio 0.5 --union_area_check true \
                    --commonsketch_elements_path "$elements_path" --cache_dir "$cache_root"
            ); then
                echo "FAILED $tag $object_name/$sample" >&2; failures=$((failures + 1))
            fi
        done
      done
    done
done
echo "DONE slot=$gpu_slot scheduled=$scheduled skipped=$skipped failures=$failures"
(( failures == 0 ))
