#!/usr/bin/env bash
# Teacher data with the v2 tables, n = 16, seed 0 (a copy of run_main_v2_dist.sh with
# the conditions, the paths and the job list changed), 1,200 training images
# (tools/teacher_v2.py select: OUT/inputs/<class>/<sample>.npz, OUT = outputs/teacher_v2):
#
#   sam3__<sample>    pass a: tools/teacher_v2.py sam3 (SAM3 of the v2 table elements
#                     into the new cache OUT/runs/_semantic_cache, no optimization),
#                     up to $SAM3_BATCH (20) images in one process
#   T16_s0__<sample>  pass b: object_sketching_table_v2.py --zero_order interior, mode
#                     d0b, beta 0.5 (run_one of run_v2_chain.sh at $CODE_COMMIT, as V2
#                     of the main table); claimed only once sam3__<sample> is done.
#                     Then tools/teacher_v2.py write puts final_svg.svg into the
#                     svg_16s key of OUT/data/<class>/<sample>.npz.
#
#   jobs     $DIST/jobs.txt: the 1,200 SAM3 jobs, then the 1,200 runs
#   claims   mkdir $DIST/claims/<job>__<sample>. `info` holds host, GPU index, UUID,
#            model, worker pid and start; `done` the end and the seconds.
#   worker   one per (host, GPU UUID). Before every claim the GPU must have no
#            compute process and < 1 GiB in use; otherwise the worker exits
#            (VACATED) after finishing the job in progress (SAM3: the image in
#            progress). $DIST/vacate/<uuid> (run_teacher_v2_sched.sh) does the same,
#            $DIST/STOP stops every worker.
#   resume   per image: a SAM3 result or a run whose final_svg.svg exists is skipped;
#            a claim with no `done` whose worker is gone is released by the scheduler.
#   failure  a failed job is released for another worker (at most 2 attempts); a
#            worker that fails twice in a row exits.
#
# Usage:
#   run_teacher_v2_dist.sh jobs              write $DIST/jobs.txt
#   run_teacher_v2_dist.sh worker UUID       loop on this host's GPU UUID
#   run_teacher_v2_dist.sh show SAMPLE       print the commands of one image (no GPU)
set -uo pipefail

CODE_COMMIT=${CODE_COMMIT:?set CODE_COMMIT}
self_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
review_base="${TEACHER_V2_BASE:-$main_repo/outputs/teacher_v2}"
dist="$review_base/dist"
host=$(hostname)
code_paths=(ControlSketch losses configs/element_weights_v2 tools/teacher_v2.py tools/table_uniform_init_check.py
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
        T16_*) ${SHOW_ONLY:+echo} "$real_python" "${script/object_sketching.py/object_sketching_table_v2.py}" \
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
    [[ -s "$review_base/selection.txt" ]] || { echo "run tools/teacher_v2.py select first" >&2; return 1; }
    awk -v d="$review_base/inputs" '{print "sam3|sam3|16|0|0.5|sam3|" $1 "|" d "/" $1 "/" $2}' \
        "$review_base/selection.txt" > "$tmp"
    awk -v d="$review_base/inputs" '{print "runs|T16_s0|16|0|0.5|d0b|" $1 "|" d "/" $1 "/" $2}' \
        "$review_base/selection.txt" >> "$tmp"
    mv "$tmp" "$out"
    echo "$(wc -l < "$out") jobs -> $out"
}

show() {
    local sample=$1 line
    line=$(grep "|T16_s0|.*/$sample.npz$" "$dist/jobs.txt") || { echo "no job $sample" >&2; return 1; }
    IFS='|' read -r root tag n seed beta mode object_name target <<< "$line"
    echo "pass a: $real_python tools/teacher_v2.py sam3 LIST   (a line of LIST: $object_name $target)"
    wait_gpu_idle() { :; }
    echo -n "pass b: "
    SHOW_ONLY=1 REVIEW_COND=$tag run_one "$root" "$tag" "$n" "$seed" "$beta" "$mode" "$object_name" "$target"
    echo "then: $real_python $main_repo/tools/teacher_v2.py write $target $out_base/$root/$tag/$object_name/$sample/${sample}_${n}_strokes_${tag}/final_svg.svg"
}

# one run of pass b, then svg_16s
run_job() {
    local root=$1 tag=$2 n=$3 seed=$4 beta=$5 mode=$6 object_name=$7 target=$8 sample
    sample=$(basename "$target" .npz)
    REVIEW_COND=$tag run_one "$root" "$tag" "$n" "$seed" "$beta" "$mode" "$object_name" "$target" || return 1
    "$real_python" "$main_repo/tools/teacher_v2.py" write "$target" \
        "$out_base/$root/$tag/$object_name/$sample/${sample}_${n}_strokes_${tag}/final_svg.svg"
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
