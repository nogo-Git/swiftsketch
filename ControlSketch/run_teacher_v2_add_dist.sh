#!/usr/bin/env bash
# Teacher data with the v2 tables for the 103 images that replace the bottom-edge images
# (outputs/teacher_v2/selection_v2_added.txt, tools/teacher_v2_replace.py): SAM3, then
# n = 16, 24 and 32, seed 0 (a copy of run_teacher_v2_dist.sh with the job list, the dist
# directory and the write step changed):
#
#   sam3__<sample>    tools/teacher_v2.py sam3 (into OUT/runs/_semantic_cache), batched
#   T16_s0__<sample>  object_sketching_table_v2.py --zero_order interior, mode d0b, beta 0.5,
#                     n = 16, after sam3__<sample>; then svg_16s of OUT/data/<class>/<sample>.npz
#   T24_s0__<sample>  the same, n = 24, after T16_s0__<sample> (the same npz); svg_24s
#   T32_s0__<sample>  the same, n = 32, after T24_s0__<sample>; svg_32s
#
#   jobs, claims, worker, resume, failure: as in run_teacher_v2_dist.sh (DIST = OUT/dist_add);
#   a run longer than $RUN_TIMEOUT s (default 5400) is killed and counts as failed.
#
# Usage:
#   run_teacher_v2_add_dist.sh jobs | worker UUID | show SAMPLE
set -uo pipefail
CODE_COMMIT=${CODE_COMMIT:?set CODE_COMMIT}
self_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
review_base="${TEACHER_V2_BASE:-$main_repo/outputs/teacher_v2}"
dist="$review_base/dist_add"
host=$(hostname)
code_paths=(ControlSketch losses configs/element_weights_v2 tools/teacher_v2.py tools/teacher_v2_n2432.py tools/table_uniform_init_check.py
            tools/draft_tables_sam3.py)

code_ok() {
    GIT_OPTIONAL_LOCKS=0 git -C "$main_repo" diff --quiet "$CODE_COMMIT" -- "${code_paths[@]}"
}

# Variables, phase_jobs and run_one exactly as committed (OUT_BASE: where runs go;
# SAMPLES_DIR and SEED_CACHE only pass the existence check, nothing is read from them).
export OUT_BASE="$review_base"
export SAMPLES_DIR="$review_base/inputs"
export SEED_CACHE="$review_base/runs/_semantic_cache"
mkdir -p "$SEED_CACHE"
eval "$(git -C "$main_repo" show "$CODE_COMMIT:ControlSketch/run_v2_chain.sh" \
        | sed -n '/^script_dir=/,/^worker() {/p' | sed '$d' \
        | sed "s|^script_dir=.*|script_dir=$self_dir|")"
real_python=$python_bin

# run_one calls "$python_bin" object_sketching.py ARGS; every run uses the v2 wrapper.
review_python() {
    local script=$1; shift
    case ${REVIEW_COND:?} in
        T16_*|T24_*|T32_*) ${SHOW_ONLY:+echo} timeout -k 60 "${RUN_TIMEOUT:-5400}" "$real_python" "${script/object_sketching.py/object_sketching_table_v2.py}" \
                  --zero_order interior "$@" ;;
        *) echo "unknown condition $REVIEW_COND" >&2; return 1 ;;
    esac
}
python_bin=review_python

gpu_row() {
    nvidia-smi --query-gpu=uuid,name,memory.used --format=csv,noheader,nounits 2>/dev/null \
        | grep "^$1, "
}
gpu_model() { gpu_row "$1" | cut -d, -f2 | sed 's/^ *//'; }
gpu_index() {
    nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null | awk -F', ' -v u="$1" '$2 == u {print $1}'
}
gpu_free() {   # no compute process and < 1 GiB used
    local uuid=$1 row used apps
    row=$(gpu_row "$uuid") || return 1
    used=${row##*, }
    [[ "$used" =~ ^[0-9]+$ ]] || return 1
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$uuid")
    (( used < 1024 && apps == 0 ))
}

write_jobs() {
    mkdir -p "$dist/claims"
    local out="$dist/jobs.txt" tmp="$dist/jobs.txt.tmp"
    local list="$review_base/selection_v2_added.txt" n
    [[ -s "$list" ]] || { echo "run tools/teacher_v2_replace.py first" >&2; return 1; }
    awk -v d="$review_base/inputs" '{print "sam3|sam3|16|0|0.5|sam3|" $1 "|" d "/" $1 "/" $2}' "$list" > "$tmp"
    for n in 16 24 32; do
        awk -v d="$review_base/inputs" -v n=$n '{print "runs|T" n "_s0|" n "|0|0.5|d0b|" $1 "|" d "/" $1 "/" $2}' \
            "$list" >> "$tmp"
    done
    mv "$tmp" "$out"
    echo "$(wc -l < "$out") jobs -> $out"
}

show() {
    local sample=$1 line
    wait_gpu_idle() { :; }
    grep "|runs|\|^runs|.*/$sample.npz$" "$dist/jobs.txt" | grep "/$sample.npz$" | while IFS='|' read -r root tag n seed beta mode object_name target; do
        echo -n "$tag: "
        SHOW_ONLY=1 REVIEW_COND=$tag run_one "$root" "$tag" "$n" "$seed" "$beta" "$mode" "$object_name" "$target"
        echo "then: write svg_${n}s from $out_base/$root/$tag/$object_name/$sample/${sample}_${n}_strokes_${tag}/final_svg.svg"
    done
}

# one run, then svg_{n}s
run_job() {
    local root=$1 tag=$2 n=$3 seed=$4 beta=$5 mode=$6 object_name=$7 target=$8 sample
    sample=$(basename "$target" .npz)
    REVIEW_COND=$tag run_one "$root" "$tag" "$n" "$seed" "$beta" "$mode" "$object_name" "$target" || return 1
    local svg="$out_base/$root/$tag/$object_name/$sample/${sample}_${n}_strokes_${tag}/final_svg.svg"
    if [[ $n == 16 ]]; then
        "$real_python" "$main_repo/tools/teacher_v2.py" write "$target" "$svg"
    else
        "$real_python" "$main_repo/tools/teacher_v2_n2432.py" write "$n" "$target" "$svg"
    fi
}

# a batch of SAM3 jobs in one process (the models load once); per image a `done`
sam3_batch() {
    local list=$1 rc cls t sample key json first_failed=""
    (cd "$main_repo" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        "$real_python" tools/teacher_v2.py sam3 "$list"); rc=$?
    while read -r cls t; do
        sample=$(basename "$t" .npz); key="sam3__$sample"; json="$review_base/sam3/$cls/$sample.json"
        if [[ -s "$json" ]]; then
            printf "end=%s\nseconds=%s\n" "$(date '+%F %T')" \
                "$(sed -n 's/.*"seconds": \([0-9.]*\).*/\1/p' "$json")" > "$dist/claims/$key/done"
        elif [[ $rc != 0 && $rc != 3 && -z "$first_failed" ]]; then
            first_failed=$key
            mkdir -p "$dist/attempts"
            mv "$dist/claims/$key" "$dist/attempts/$key.$(date +%s).$host"
            echo "FAILED $key host=$host gpu=$CUDA_VISIBLE_DEVICES"
        else
            rm -rf "$dist/claims/$key"   # not reached: back to the queue
        fi
    done < "$list"
    return $rc
}

attempts() { ls -d "$dist/attempts/$1".* 2>/dev/null | wc -l; }
stamp() { date '+%m-%d %H:%M:%S'; }

worker() {
    local uuid=$1 failed_here=() consecutive=0 line key claim start batch rc list
    export CUDA_VISIBLE_DEVICES=$uuid
    local model; model=$(gpu_model "$uuid")
    local index; index=$(gpu_index "$uuid")
    echo "WORKER host=$host gpu=$uuid model=$model pid=$$ start=$(stamp)"
    while true; do
        [[ -e "$dist/STOP" ]] && { echo "STOP file $(stamp)"; break; }
        [[ -e "$dist/vacate/$uuid" ]] && { echo "VACATED: vacate file $(stamp)"; break; }
        code_ok || { echo "CODE_CHANGED: tree differs from $CODE_COMMIT, exiting $(stamp)"; break; }
        sleep 5   # let the memory of the run just finished be released
        gpu_free "$uuid" || { echo "VACATED: GPU not free (other process) $(stamp)"; break; }
        line=""; batch=()
        while IFS= read -r candidate; do
            IFS='|' read -r root tag n seed beta mode object_name target <<< "$candidate"
            [[ -n "$line" && $tag != sam3 ]] && break
            key="${tag}__$(basename "$target" .npz)"
            [[ -d "$dist/claims/$key" ]] && continue
            [[ $tag != sam3 && ! -e "$dist/claims/sam3__$(basename "$target" .npz)/done" ]] && continue
            [[ $tag == T24_s0 && ! -e "$dist/claims/T16_s0__$(basename "$target" .npz)/done" ]] && continue
            [[ $tag == T32_s0 && ! -e "$dist/claims/T24_s0__$(basename "$target" .npz)/done" ]] && continue
            [[ " ${failed_here[*]} " == *" $key "* ]] && continue
            (( $(attempts "$key") >= 2 )) && continue
            if mkdir "$dist/claims/$key" 2>/dev/null; then
                printf "host=%s\ngpu_index=%s\ngpu=%s\nmodel=%s\npid=%s\nstart=%s\n" \
                    "$host" "$index" "$uuid" "$model" "$$" "$(date '+%F %T')" > "$dist/claims/$key/info"
                [[ -z "$line" ]] && line=$candidate
                [[ $tag != sam3 ]] && break
                batch+=("$object_name $target")
                (( ${#batch[@]} >= ${SAM3_BATCH:-20} )) && break
            fi
        done < "$dist/jobs.txt"
        [[ -z "$line" ]] && { echo "NO_JOBS_LEFT $(stamp)"; break; }
        IFS='|' read -r root tag n seed beta mode object_name target <<< "$line"
        if [[ $tag == sam3 ]]; then
            list="$dist/lists/$host.$$.$(date +%s).txt"
            mkdir -p "$dist/lists"; printf "%s\n" "${batch[@]}" > "$list"
            echo "CLAIM sam3 x${#batch[@]} host=$host gpu=$uuid model=$model $(stamp)"
            sam3_batch "$list"; rc=$?
            (( rc == 3 )) && { echo "VACATED: another user on the GPU $(stamp)"; break; }
            if (( rc != 0 )); then
                consecutive=$((consecutive + 1))
                (( consecutive >= 2 )) && { echo "TWO_FAILURES_IN_A_ROW, exiting"; break; }
            else
                consecutive=0
            fi
            continue
        fi
        key="${tag}__$(basename "$target" .npz)"
        claim="$dist/claims/$key"; start=$(date +%s)
        echo "CLAIM $key host=$host gpu=$uuid model=$model $(stamp)"
        if run_job "$root" "$tag" "$n" "$seed" "$beta" "$mode" "$object_name" "$target"; then
            printf "end=%s\nseconds=%s\n" "$(date '+%F %T')" "$(( $(date +%s) - start ))" > "$claim/done"
            consecutive=0
        else
            echo "FAILED $tag $object_name/$(basename "$target" .npz) host=$host gpu=$uuid"
            mkdir -p "$dist/attempts"
            mv "$claim" "$dist/attempts/$key.$(date +%s).$host"
            failed_here+=("$key"); consecutive=$((consecutive + 1))
            (( consecutive >= 2 )) && { echo "TWO_FAILURES_IN_A_ROW, exiting"; break; }
        fi
    done
    echo "WORKER_DONE host=$host gpu=$uuid $(stamp)"
}

code_ok || { echo "code differs from $CODE_COMMIT; nothing started" >&2; exit 1; }
case "${1:-}" in
    jobs)   write_jobs ;;
    worker) worker "$2" ;;
    show)   show "$2" ;;
    *)      echo "usage: $0 jobs | worker UUID | show SAMPLE" >&2; exit 2 ;;
esac
