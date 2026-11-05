#!/usr/bin/env bash
# Task 6 of the tangling work: countermeasures for the coverage term.
# 30 images (outputs/tangle_fix/selection.txt), n = 16, seed 0, V2 teacher arguments
# (run_one of run_v2_chain.sh, mode d0b, beta 0.5, --zero_order interior) through
# ControlSketch/object_sketching_table_v2_tangle.py:
#   v2           --cov_mode v2                    (the V2 rerun, the baseline)
#   cov_inst     --cov_mode inst                  (coverage pulls only assigned strokes)
#   orient_init  --cov_mode v2 --init_orient 1    (only the initial stroke direction)
#   cov_orient   --cov_mode orient --init_orient 1
# --save_interval 20 (0-400 by 20 and the 100s after are used).
#
#   F        outputs/tangle_fix
#   jobs     F/jobs.txt "<cond> <class> <sample>"; the first job, eqcheck, runs on one GPU
#            object_sketching_table_v2.py (through tools/tangle_diag_run.py, which only
#            records the control points) and the wrapper with its defaults, both with
#            --num_iter 20, and compares the initial control points and the iteration-0
#            losses (tools/tangle_fix_eqcheck.py -> F/eqcheck/RESULT = PASS|FAIL). No
#            other job is claimed before PASS; FAIL stops every worker (F/STOP).
#   runs     F/runs/<cond>/<class>/<sample>/<sample>_16_strokes_<cond>_s0/
#   claims   mkdir F/claims/<cond>__<sample>; `info`, `done`
#   resume   per run: final_svg.svg present -> skipped; a claim without `done` whose
#            worker is gone is moved to F/stale/ by tools/tangle_fix_sched.py with the
#            partial run directory; a failed run is retried once (2 failures -> skipped).
#   worker   one per (host, GPU UUID, model); before each claim the GPU must have no compute
#            process and < 1 GiB used, and F/vacate/<uuid>, F/STOP must not exist.
#   model    the 4 conditions of one image run on one GPU model: F/image_model/<sample>
#            holds the model (A4000, RTX6000Ada, A6000, A5000; pass-list names), written by
#            the first worker that claims a job of the image (noclobber); a worker skips
#            the jobs of images fixed to another model. The model is also written to the
#            claim's `info` (model=...).
#
# Usage: run_tangle_fix.sh worker UUID MODEL | run_tangle_fix.sh show COND CLASS SAMPLE
set -uo pipefail

main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
cs="$main_repo/ControlSketch"
F="$main_repo/outputs/tangle_fix"
python_bin=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
sam3_python=/mnt/cggfs01disk/takei/miniconda3/envs/sam3_env/bin/python
elements_path="$HOME/sketch/sea/data/CommonSketch/metadata/commonsense_elements.json"
export PATH="$(dirname "$python_bin"):$PATH"
host=$(hostname)

stamp() { date '+%m-%d %H:%M:%S'; }

run_dir() { echo "$F/runs/$1/$2/$3/$3_16_strokes_$1_s0"; }

common_args() {  # cls sample out_dir run_name
    echo --zero_order interior \
        --target "$main_repo/outputs/teacher_v2/inputs/$1/$2.npz" \
        --output_dir "$3" --wandb_name "$4" \
        --num_strokes 16 --seed 0 --object_name "$1" \
        --save_svg_in_dict 0 --annotate_clip_score 0 \
        --init_placement semantic \
        --semantic_parts auto --semantic_segmenter sam3 \
        --sam3_python "$sam3_python" --sam3_confidence_threshold 0.3 \
        --semantic_fallback error --geo_anchor_weight 0 --geo_hold 0.2 \
        --element_candidates commonsketch --candidate_filter all --use_caption false \
        --element_source all --weight_source table --instance_floor per_element \
        --outline_budget_ratio 0.5 --union_area_check true --duplicate_mask_iou 0.9 \
        --commonsketch_elements_path "$elements_path" --cache_dir "$F/runs/_semantic_cache"
}

cond_args() {
    case $1 in
        v2) echo --cov_mode v2 --init_orient 0 ;;
        cov_inst) echo --cov_mode inst --init_orient 0 ;;
        orient_init) echo --cov_mode v2 --init_orient 1 ;;
        cov_orient) echo --cov_mode orient --init_orient 1 ;;
        *) echo "unknown condition $1" >&2; return 1 ;;
    esac
}

complete() {
    if [[ $1 == eqcheck ]]; then [[ -s "$F/eqcheck/RESULT" ]]; return; fi
    [[ -s "$(run_dir "$1" "$2" "$3")/final_svg.svg" ]]
}

gpu_free() {
    local u=$1 used procs
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$u" 2>/dev/null) || return 1
    procs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$u")
    (( ${used:-99999} < 1024 && procs == 0 ))
}

run_eqcheck() {  # cls sample uuid
    local cls=$1 sample=$2 uuid=$3 E="$F/eqcheck"
    mkdir -p "$E"
    (cd "$cs" && CUDA_VISIBLE_DEVICES=$uuid HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        TANGLE_DIAG_OUT="$E/orig_diag.npz" "$python_bin" "$main_repo/tools/tangle_diag_run.py" \
        $(common_args "$cls" "$sample" "$E/orig" "${sample}_orig") --num_iter 20) || return 1
    (cd "$cs" && CUDA_VISIBLE_DEVICES=$uuid HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        "$python_bin" object_sketching_table_v2_tangle.py --cov_mode v2 --init_orient 0 \
        $(common_args "$cls" "$sample" "$E/wrap" "${sample}_wrap") --num_iter 20) || return 1
    "$python_bin" "$main_repo/tools/tangle_fix_eqcheck.py" "$E" "$sample"
}

model_ok() {  # sample model -> 0 if the image is (or now becomes) fixed to this model
    local f="$F/image_model/$1"
    mkdir -p "$F/image_model"
    [[ -s "$f" ]] || ( set -o noclobber; echo "$2" > "$f" ) 2>/dev/null
    [[ "$(cat "$f" 2>/dev/null)" == "$2" ]]
}

worker() {
    local uuid=$1 model=${2:?model} log="$F/logs/worker_${host}_$1.log" cond cls sample job start
    mkdir -p "$F/logs" "$F/claims"
    exec >> "$log" 2>&1
    echo "$(stamp) START $host $uuid $model pid $$"
    while true; do
        [[ -e "$F/STOP" ]] && { echo "$(stamp) STOP"; break; }
        [[ -e "$F/vacate/$uuid" ]] && { echo "$(stamp) VACATED (vacate file)"; break; }
        gpu_free "$uuid" || { echo "$(stamp) VACATED (GPU not free)"; break; }
        job=""
        while read -r c k s; do
            [[ -z "$c" ]] && continue
            complete "$c" "$k" "$s" && continue
            (( $(ls "$F/stale" | grep -c "^${c}__$s\.fail\.") >= 2 )) && continue
            if [[ $c != eqcheck ]] && ! grep -qx PASS "$F/eqcheck/RESULT" 2>/dev/null; then
                break  # nothing but eqcheck before it has passed
            fi
            [[ $c == eqcheck ]] || [[ -e "$F/claims/${c}__$s" ]] || model_ok "$s" "$model" || continue
            mkdir "$F/claims/${c}__$s" 2>/dev/null || continue
            job="$c $k $s"; break
        done < "$F/jobs.txt"
        if [[ -z "$job" ]]; then
            if grep -qx PASS "$F/eqcheck/RESULT" 2>/dev/null || [[ -e "$F/STOP" ]]; then
                echo "$(stamp) NOTHING LEFT"; break
            fi
            echo "$(stamp) waiting for eqcheck"; sleep 60; continue
        fi
        read -r cond cls sample <<< "$job"
        printf 'host=%s uuid=%s model=%s pid=%s start=%s\n' "$host" "$uuid" "$model" "$$" "$(date +%s)" > "$F/claims/${cond}__$sample/info"
        echo "$(stamp) RUN $cond $cls $sample"
        start=$SECONDS
        if [[ $cond == eqcheck ]]; then
            run_eqcheck "$cls" "$sample" "$uuid"
            if grep -qx PASS "$F/eqcheck/RESULT" 2>/dev/null; then
                echo "end=$(date +%s) seconds=$((SECONDS - start))" > "$F/claims/${cond}__$sample/done"
                echo "$(stamp) DONE eqcheck PASS"
            else
                echo "$(stamp) FAIL eqcheck"; touch "$F/STOP"; break
            fi
            continue
        fi
        (cd "$cs" && CUDA_VISIBLE_DEVICES=$uuid HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
            "$python_bin" object_sketching_table_v2_tangle.py $(cond_args "$cond") \
            $(common_args "$cls" "$sample" "$F/runs/$cond/$cls" "${sample}_16_strokes_${cond}_s0") --save_interval 20)
        if complete "$cond" "$cls" "$sample"; then
            echo "end=$(date +%s) seconds=$((SECONDS - start))" > "$F/claims/${cond}__$sample/done"
            echo "$(stamp) DONE $cond $sample $((SECONDS - start))s"
        else
            echo "$(stamp) FAIL $cond $sample"
            mv "$F/claims/${cond}__$sample" "$F/stale/${cond}__$sample.fail.$(date +%s)" 2>/dev/null || true
            rd=$(run_dir "$cond" "$cls" "$sample")
            [[ -d "$rd" ]] && mv "$rd" "$F/stale/run_${cond}__$sample.fail.$(date +%s)"
            break
        fi
    done
    echo "$(stamp) EXIT"
}

mkdir -p "$F/stale" "$F/vacate"
case ${1:-} in
    worker) worker "$2" "${3:-}" ;;
    show) echo "$python_bin object_sketching_table_v2_tangle.py $(cond_args "$2") $(common_args "$3" "$4" "$F/runs/$2/$3" "${4}_16_strokes_${2}_s0") --save_interval 20" ;;
    *) echo "usage: $0 worker UUID MODEL | show COND CLASS SAMPLE" >&2; exit 2 ;;
esac
