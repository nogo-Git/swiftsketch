#!/usr/bin/env bash
# V2 sketches of the 120 hold-out images of the comparison with the optimization
# (outputs/opt_compare/selection.txt, tools/opt_compare.py) and SAM3 of all 600 hold-out
# images (a copy of run_teacher_v2_add_dist.sh with the base, the job list and the steps
# after a run changed):
#
#   sam3__<sample>    tools/opt_compare.py sam3 (OUT/sam3, OUT/runs/_semantic_cache), batched;
#                     first the 120, after the runs the other 480 (OUT/sam3_rest.txt)
#   T16_s0__<sample>  object_sketching_table_v2.py --zero_order interior, mode d0b, beta 0.5,
#   T24_s0__<sample>  n = 16 / 24 / 32, seed 0, after sam3__<sample>; the sketch stays in
#   T32_s0__<sample>  OUT/runs/<tag>/<class>/<sample>/<sample>_<n>_strokes_<tag>/final_svg.svg,
#                     the seconds of the run in OUT/dist/claims/<key>/done, the GPU in .../info
#
#   jobs, claims, worker, resume, failure: as in run_teacher_v2_dist.sh (DIST = OUT/dist);
#   a run longer than $RUN_TIMEOUT s (default 5400) is killed and counts as failed.
#
# Usage:
#   tools/run_opt_compare_dist.sh jobs | worker UUID | show SAMPLE
set -uo pipefail
CODE_COMMIT=${CODE_COMMIT:?set CODE_COMMIT}
self_dir="${MAIN_REPO:-$HOME/sketch/swiftsketch}/ControlSketch"   # this script is in tools/, outside the code paths of the running teacher jobs
main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
review_base="${OPT_COMPARE_BASE:-$main_repo/outputs/opt_compare}"
dist="$review_base/dist"
host=$(hostname)
code_paths=(ControlSketch losses configs/element_weights_v2 tools/teacher_v2.py tools/opt_compare.py tools/table_uniform_init_check.py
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
    local list="$review_base/selection.txt" n
    [[ -s "$list" ]] || { echo "run tools/opt_compare.py select first" >&2; return 1; }
    awk -v d="$review_base/inputs" '{print "sam3|sam3|16|0|0.5|sam3|" $1 "|" d "/" $1 "/" $2}' "$list" > "$tmp"
    for n in 16 24 32; do
        awk -v d="$review_base/inputs" -v n=$n '{print "runs|T" n "_s0|" n "|0|0.5|d0b|" $1 "|" d "/" $1 "/" $2}' \
            "$list" >> "$tmp"
    done
    awk -v d="$review_base/inputs" '{print "sam3|sam3|16|0|0.5|sam3|" $1 "|" d "/" $1 "/" $2}' \
        "$review_base/sam3_rest.txt" >> "$tmp"
    mv "$tmp" "$out"
    echo "$(wc -l < "$out") jobs -> $out"
}

show() {
    local sample=$1 line
    wait_gpu_idle() { :; }
    grep "|runs|\|^runs|.*/$sample.npz$" "$dist/jobs.txt" | grep "/$sample.npz$" | while IFS='|' read -r root tag n seed beta mode object_name target; do
        echo -n "$tag: "
        SHOW_ONLY=1 REVIEW_COND=$tag run_one "$root" "$tag" "$n" "$seed" "$beta" "$mode" "$object_name" "$target"
    done
}

# one run
run_job() {
    REVIEW_COND=$2 run_one "$@"
}

# a batch of SAM3 jobs in one process (the models load once); per image a `done`
sam3_batch() {
    local list=$1 rc cls t sample key json first_failed=""
    (cd "$main_repo" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        "$real_python" tools/opt_compare.py sam3 "$list"); rc=$?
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
