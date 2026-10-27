#!/usr/bin/env bash
# The main table with the fixed v2 tables (a copy of run_review_dist.sh with the
# conditions, the paths and the job list changed), the 50 evaluation images:
#
#   V2_n<n>_s<seed>      object_sketching_table_v2.py --zero_order interior
#                        (configs/element_weights_v2, table elements only, w_k = 1/K
#                        for the allocation and the coverage weight: outline 1,
#                        element 1/K), mode d0b, beta 0.5, n = 16/24/32, seeds 0-2
#   KMgeoV2_n16_s0       + geometry loss: K-Means init + the geometry loss on the
#                        element reference of the same v2 run (mode kmgeo)
#
# Everything else is run_one of ControlSketch/run_v2_chain.sh at commit $CODE_COMMIT
# (read with git show), as for D0b and C2. Outputs go to $OUT_BASE/runs/<tag>/
# (OUT_BASE = outputs/main_v2), one semantic cache for the root, copied once from the
# seed cache every v2 run started from; house/walls, never segmented on the
# evaluation images, is segmented by SAM3 on the first house run of each image.
#
#   jobs     $DIST/jobs.txt in the order of the request: V2_n16_s0 with the five house
#            images first, V2_n16_s1, V2_n16_s2, V2_n24_s0-2, V2_n32_s0-2, KMgeoV2_n16_s0
#   claims   mkdir $DIST/claims/<tag>__<sample>. `info` holds host, GPU index, UUID,
#            model, worker pid and start; `done` the end and the seconds.
#   worker   one per (host, GPU UUID). Before every claim the GPU must have no
#            compute process and < 1 GiB in use; otherwise the worker exits
#            (VACATED) after finishing the run in progress. $DIST/vacate/<uuid>
#            (run_main_v2_sched.sh) does the same, $DIST/STOP stops every worker.
#   resume   a run whose final_svg.svg exists is skipped (run_one); a claim with no
#            `done` whose worker is gone is released by run_main_v2_sched.sh.
#   failure  a failed run is released for another worker (at most 2 attempts); a
#            worker that fails twice in a row exits.
#
# Usage:
#   run_main_v2_dist.sh jobs              write $DIST/jobs.txt
#   run_main_v2_dist.sh worker UUID       loop on this host's GPU UUID
#   run_main_v2_dist.sh show TAG SAMPLE   print the command of one run (no GPU)
set -uo pipefail

CODE_COMMIT=${CODE_COMMIT:?set CODE_COMMIT}
self_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
review_base="${MAIN_V2_BASE:-$main_repo/outputs/main_v2}"
dist="$review_base/dist"
host=$(hostname)
code_paths=(ControlSketch losses configs/element_weights_v2)

code_ok() {
    GIT_OPTIONAL_LOCKS=0 git -C "$main_repo" diff --quiet "$CODE_COMMIT" -- "${code_paths[@]}"
}

# Variables, phase_jobs and run_one exactly as committed (OUT_BASE: where runs go;
# the semantic seed cache is the one every v2 run started from).
export OUT_BASE="$review_base"
export SEED_CACHE="${SEED_CACHE:-$main_repo/ControlSketch/output_dedup_seed_cache}"
eval "$(git -C "$main_repo" show "$CODE_COMMIT:ControlSketch/run_v2_chain.sh" \
        | sed -n '/^script_dir=/,/^worker() {/p' | sed '$d' \
        | sed "s|^script_dir=.*|script_dir=$self_dir|")"
real_python=$python_bin

# run_one calls "$python_bin" object_sketching.py ARGS; every condition runs the v2 wrapper.
review_python() {
    local script=$1; shift
    case ${REVIEW_COND:?} in
        V2_*|KMgeoV2_*) ${SHOW_ONLY:+echo} "$real_python" "${script/object_sketching.py/object_sketching_table_v2.py}" \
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
    local out="$dist/jobs.txt" tmp="$dist/jobs.txt.tmp" object_name target n seed
    : > "$tmp"
    list_images() {   # house first, then the classes in order
        for target in "$samples_dir"/house/*.npz; do echo "house|$target"; done
        for object_name in "${classes[@]}"; do
            [[ "$object_name" == house ]] && continue
            for target in "$samples_dir/$object_name"/*.npz; do echo "$object_name|$target"; done
        done
    }
    for job in 16:0 16:1 16:2 24:0 24:1 24:2 32:0 32:1 32:2; do
        n=${job%:*}; seed=${job#*:}
        list_images | while IFS='|' read -r object_name target; do
            echo "runs|V2_n${n}_s${seed}|$n|$seed|0.5|d0b|$object_name|$target"
        done >> "$tmp"
    done
    list_images | while IFS='|' read -r object_name target; do
        echo "runs|KMgeoV2_n16_s0|16|0|0.5|kmgeo|$object_name|$target"
    done >> "$tmp"
    mv "$tmp" "$out"
    [[ -d "$review_base/runs/_semantic_cache" ]] \
        || { mkdir -p "$review_base/runs"; cp -r "$seed_cache" "$review_base/runs/_semantic_cache"; }
    echo "$(wc -l < "$out") jobs -> $out"
}

show() {
    local tag=$1 sample=$2 line
    line=$(grep "|$tag|.*/$sample.npz$" "$dist/jobs.txt") || { echo "no job $tag $sample" >&2; return 1; }
    IFS='|' read -r root tag n seed beta mode object_name target <<< "$line"
    wait_gpu_idle() { :; }
    SHOW_ONLY=1 REVIEW_COND=$tag run_one "$root" "$tag" "$n" "$seed" "$beta" "$mode" "$object_name" "$target"
}

attempts() { ls -d "$dist/attempts/$1".* 2>/dev/null | wc -l; }
stamp() { date '+%m-%d %H:%M:%S'; }

worker() {
    local uuid=$1 failed_here=() consecutive=0 line key claim start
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
        line=""
        while IFS= read -r candidate; do
            IFS='|' read -r root tag n seed beta mode object_name target <<< "$candidate"
            key="${tag}__$(basename "$target" .npz)"
            [[ -d "$dist/claims/$key" ]] && continue
            [[ " ${failed_here[*]} " == *" $key "* ]] && continue
            (( $(attempts "$key") >= 2 )) && continue
            if mkdir "$dist/claims/$key" 2>/dev/null; then line=$candidate; break; fi
        done < "$dist/jobs.txt"
        [[ -z "$line" ]] && { echo "NO_JOBS_LEFT $(stamp)"; break; }
        IFS='|' read -r root tag n seed beta mode object_name target <<< "$line"
        claim="$dist/claims/$key"; start=$(date +%s)
        printf "host=%s\ngpu_index=%s\ngpu=%s\nmodel=%s\npid=%s\nstart=%s\n" \
            "$host" "$index" "$uuid" "$model" "$$" "$(date '+%F %T')" > "$claim/info"
        echo "CLAIM $key host=$host gpu=$uuid model=$model $(stamp)"
        if REVIEW_COND=$tag \
                run_one "$root" "$tag" "$n" "$seed" "$beta" "$mode" "$object_name" "$target"; then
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
    show)   show "$2" "$3" ;;
    *)      echo "usage: $0 jobs | worker UUID | show TAG SAMPLE" >&2; exit 2 ;;
esac
