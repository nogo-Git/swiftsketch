#!/usr/bin/env bash
# Rerun of the D0b runs that read the semantic cache before the from_cache fix.
#
# Those runs rebuilt the retained elements through the VLM clean-up, which
# dropped `body` and renamed underscored identifiers away from their masks.
# Only stage-1 D0b (n=16, seed 0) missed the cache and is left as it is.
#
#   PHASE=a  n=24, n=32, seed 0         -> output_rerun_stage3_n / _stage4_n32
#   PHASE=b  n=24, n=32, seeds 1 and 2  -> output_rerun_stage5_seeds / _stage6_n32seeds
#   PHASE=c  beta 0.35 and 0.20, n=16   -> output_rerun_stage2_beta
#
# The layout and tags mirror the runs being replaced, so the evaluation tools
# take the new roots through --runs unchanged. Nothing is written to the old roots.
set -uo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
gpu_slot="${1:?Usage: PHASE=a|b|c $0 GPU_SLOT}"
phase="${PHASE:?set PHASE to a, b or c}"

samples_dir="${SAMPLES_DIR:-$script_dir/../SDXL_samples}"
python_bin="${CONTROL_SKETCH_PYTHON:-/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python}"
sam3_python="${SAM3_PYTHON:-/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python}"
elements_path="${COMMONSKETCH_ELEMENTS_PATH:-$HOME/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json}"
seed_cache="${SEED_CACHE:-$script_dir/output_stage1/_semantic_cache}"
classes=(airplane bicycle elephant fish flower guitar horse house rabbit teapot)

# root | n | seed | beta | tag
case "$phase" in
    a) jobs=(
        "output_rerun_stage3_n|24|0|0.5|D0b"
        "output_rerun_stage4_n32|32|0|0.5|D0b"
    ) ;;
    b) jobs=(
        "output_rerun_stage5_seeds|24|1|0.5|D0b_n24_s1"
        "output_rerun_stage5_seeds|24|2|0.5|D0b_n24_s2"
        "output_rerun_stage6_n32seeds|32|1|0.5|D0b_n32_s1"
        "output_rerun_stage6_n32seeds|32|2|0.5|D0b_n32_s2"
    ) ;;
    c) jobs=(
        "output_rerun_stage2_beta|16|0|0.35|D0b_b035"
        "output_rerun_stage2_beta|16|0|0.20|D0b_b020"
    ) ;;
    *) echo "unknown PHASE: $phase" >&2; exit 1 ;;
esac

for path in "$samples_dir" "$elements_path" "$sam3_python" "$seed_cache"; do
    [[ -e "$path" ]] || { echo "missing: $path" >&2; exit 1; }
done
samples_dir=$(cd "$samples_dir" && pwd)

# The masks come from the stage-1 cache, so every rerun sees the masks the
# stage-1 D0b runs were optimised against and SAM3 is not re-run.
for job in "${jobs[@]}"; do
    root="$script_dir/${job%%|*}"
    mkdir -p "$root/_semantic_cache"
    if [[ -z "$(ls -A "$root/_semantic_cache" 2>/dev/null)" ]]; then
        cp -r "$seed_cache"/. "$root/_semantic_cache"/
    fi
done

shopt -s nullglob
targets=()
for object_name in "${classes[@]}"; do
    for target in "$samples_dir/$object_name"/*.npz; do
        targets+=("$object_name|$target")
    done
done

# GPU 3 is an RTX A4000; images are dealt 13/13/13/11 as in stage 5.
assignment=(0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2 3 0 1 2)
echo "phase $phase slot $gpu_slot: ${#targets[@]} images x ${#jobs[@]} jobs"

scheduled=0; skipped=0; failures=0; index=-1
for entry in "${targets[@]}"; do
    index=$((index + 1))
    (( assignment[index] == gpu_slot )) || continue
    object_name="${entry%%|*}"; target="${entry#*|}"
    sample=$(basename "$target" .npz)

    for job in "${jobs[@]}"; do
        IFS='|' read -r root num_strokes seed beta tag <<< "$job"
        output_root="$script_dir/$root"
        run_name="${sample}_${num_strokes}_strokes_${tag}"
        class_dir="$output_root/$tag/$object_name"
        result="$class_dir/$sample/$run_name/final_svg.svg"
        if [[ -s "$result" ]]; then
            echo "SKIP  $tag $object_name/$sample"; skipped=$((skipped + 1)); continue
        fi
        mkdir -p "$class_dir"
        echo "RUN   $tag $object_name/$sample gpu_slot=$gpu_slot $(date +%H:%M:%S)"
        scheduled=$((scheduled + 1))
        if ! (
            cd "$script_dir"
            CUDA_VISIBLE_DEVICES="$gpu_slot" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
            "$python_bin" object_sketching.py \
                --target "$target" --output_dir "$class_dir" --wandb_name "$run_name" \
                --num_strokes "$num_strokes" --seed "$seed" --object_name "$object_name" \
                --init_placement semantic --semantic_parts auto --semantic_segmenter sam3 \
                --sam3_python "$sam3_python" --sam3_confidence_threshold 0.3 \
                --semantic_fallback error --save_svg_in_dict 0 --annotate_clip_score 0 \
                --geo_anchor_weight 0 --geo_hold 0.2 \
                --element_candidates commonsketch --candidate_filter all --use_caption false \
                --element_source all --weight_source table \
                --instance_floor per_element --outline_budget_ratio "$beta" --union_area_check true \
                --commonsketch_elements_path "$elements_path" --cache_dir "$output_root/_semantic_cache"
        ); then
            echo "FAILED $tag $object_name/$sample" >&2; failures=$((failures + 1))
        fi
    done
done
echo "DONE phase=$phase slot=$gpu_slot scheduled=$scheduled skipped=$skipped failures=$failures"
(( failures == 0 ))
