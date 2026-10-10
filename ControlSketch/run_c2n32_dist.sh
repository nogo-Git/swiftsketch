#!/usr/bin/env bash
# Review condition C2 (uniform weights, w_k = 1/K for the stroke allocation and the
# coverage weight) at n = 32, seed 0, the 50 evaluation images. A copy of
# run_review_dist.sh with only C2 and n = 32: object_sketching_uniform.py runs
# run_one of ControlSketch/run_v2_chain.sh at commit $CODE_COMMIT in mode d0b,
# beta 0.5; outputs go to $OUT_BASE/runs/C2_n32_s0/ (OUT_BASE =
# outputs/review_c2c3/c2_n32). Claims, workers, resume and failures as in
# run_review_dist.sh.
#
# Usage:
#   run_c2n32_dist.sh jobs                    write $DIST/jobs.txt
#   run_c2n32_dist.sh worker UUID             loop on this host's GPU UUID
set -uo pipefail

CODE_COMMIT=${CODE_COMMIT:?set CODE_COMMIT}
self_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
review_base="${REVIEW_BASE:-$main_repo/outputs/review_c2c3/c2_n32}"
dist="$review_base/dist"
host=$(hostname)
code_paths=(ControlSketch losses)

code_ok() {
    GIT_OPTIONAL_LOCKS=0 git -C "$main_repo" diff --quiet "$CODE_COMMIT" -- "${code_paths[@]}"
}

# Variables, phase_jobs and run_one exactly as committed (OUT_BASE: where runs go;
# the semantic seed cache is the one every v2 run started from).
export OUT_BASE="${OUT_BASE_OVERRIDE:-$review_base}"
export SEED_CACHE="${SEED_CACHE:-$main_repo/ControlSketch/output_dedup_seed_cache}"
eval "$(git -C "$main_repo" show "$CODE_COMMIT:ControlSketch/run_v2_chain.sh" \
        | sed -n '/^script_dir=/,/^worker() {/p' | sed '$d' \
        | sed "s|^script_dir=.*|script_dir=$self_dir|")"
real_python=$python_bin

# run_one calls "$python_bin" object_sketching.py ARGS; $REVIEW_COND picks what runs.
review_python() {
    local script=$1; shift
    case ${REVIEW_COND:?} in
        C2_*) "$real_python" "${script/object_sketching.py/object_sketching_uniform.py}" "$@" \
                  ${REVIEW_EXTRA:-} ;;
        *) echo "unknown condition $REVIEW_COND" >&2; return 1 ;;
    esac
}
python_bin=review_python

gpu_row() {
    nvidia-smi --query-gpu=uuid,name,memory.used --format=csv,noheader,nounits 2>/dev/null \
        | grep "^$1, "
}
gpu_model() { gpu_row "$1" | cut -d, -f2 | sed 's/^ *//'; }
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
    local out="$dist/jobs.txt" tmp="$dist/jobs.txt.tmp" object_name target
    : > "$tmp"
    for object_name in "${classes[@]}"; do
        for target in "$samples_dir/$object_name"/*.npz; do
            echo "runs|C2_n32_s0|32|0|0.5|d0b|$object_name|$target" >> "$tmp"
        done
    done
    mv "$tmp" "$out"
    # One semantic cache for the output root, copied once, as run_phase does.
    [[ -d "$review_base/runs/_semantic_cache" ]] \
        || { mkdir -p "$review_base/runs"; cp -r "$seed_cache" "$review_base/runs/_semantic_cache"; }
    echo "$(wc -l < "$out") jobs -> $out"
}

attempts() { ls -d "$dist/attempts/$1".* 2>/dev/null | wc -l; }
stamp() { date '+%m-%d %H:%M:%S'; }

worker() {
    local uuid=$1 failed_here=() consecutive=0 line key claim start
    export CUDA_VISIBLE_DEVICES=$uuid
    local model; model=$(gpu_model "$uuid")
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
        printf "host=%s\ngpu=%s\nmodel=%s\npid=%s\nstart=%s\n" \
            "$host" "$uuid" "$model" "$$" "$(date '+%F %T')" > "$claim/info"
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
    *)      echo "usage: $0 jobs | worker UUID" >&2; exit 2 ;;
esac
