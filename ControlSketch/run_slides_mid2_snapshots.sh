#!/usr/bin/env bash
# Slides (interim presentation, outputs/slides_mid2/, figure A): re-run chosen
# images with the strokes saved at iterations 0, 100, 250, 500, 1000, 2000
# (object_sketching_snapshots.py; the saves keep the random state), n = 16, seed 0:
#
#   C3   the proposed initialization, geometry loss off: d0b with
#        --geo_pos_weight 0 --geo_cov_weight 0 --geo_tan_weight 0 appended
#        (the condition of run_review_dist.sh, Table 3)
#   D0b  the proposed method (d0b, beta 0.5)
#
# run_one of run_v2_chain.sh as it stands, with OUT_BASE = outputs/slides_mid2:
# runs go to outputs/slides_mid2/runs/<tag>/<class>/<sample>/<run>/. The semantic
# cache is a copy of output_dedup_seed_cache, as for every v2 run.
#
#   jobs     $DIST/jobs.txt: tag|gpu model|class|target. The model is the one the
#            existing run used, so a worker first takes jobs of its own model;
#            with ANY_MODEL=1 it takes any job.
#   claims   mkdir $DIST/claims/<tag>__<sample> (atomic). `info`: host, GPU,
#            pid, start; `done`: end and seconds.
#   worker   one per (host, GPU UUID). Before every claim the GPU must have no
#            compute process and < 1 GiB in use, and $DIST/vacate/<uuid> must
#            not exist; otherwise the worker exits. A run in progress is always
#            finished first. $DIST/STOP stops every worker the same way.
#   resume   run_one skips a run whose final_svg.svg exists; a claim with no
#            `done` whose worker is gone is released by `release`.
#
# Usage:
#   run_slides_mid2_snapshots.sh jobs SPEC_FILE   SPEC lines: tag model class sample
#   run_slides_mid2_snapshots.sh worker UUID
#   run_slides_mid2_snapshots.sh release          drop claims of dead workers
#   OUT_BASE_OVERRIDE=DIR run_slides_mid2_snapshots.sh check UUID TAG SAMPLE
set -uo pipefail

self_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
mid2="$main_repo/outputs/slides_mid2"
dist="$mid2/dist"
host=$(hostname)

export OUT_BASE="${OUT_BASE_OVERRIDE:-$mid2}"
export SEED_CACHE="${SEED_CACHE:-$main_repo/ControlSketch/output_dedup_seed_cache}"
eval "$(sed -n '/^script_dir=/,/^worker() {/p' "$self_dir/run_v2_chain.sh" | sed '$d')"
real_python=$python_bin

snapshot_python() {
    local script=$1; shift
    local wrapper=${script/object_sketching.py/object_sketching_snapshots.py}
    case ${SNAP_TAG:?} in
        C3_*)  "$real_python" "$wrapper" "$@" --geo_pos_weight 0 --geo_cov_weight 0 \
                   --geo_tan_weight 0 ${SNAP_EXTRA:-} ;;
        D0b_*) "$real_python" "$wrapper" "$@" ${SNAP_EXTRA:-} ;;
        *) echo "unknown tag $SNAP_TAG" >&2; return 1 ;;
    esac
}
python_bin=snapshot_python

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
stamp() { date '+%m-%d %H:%M:%S'; }
ensure_cache() {
    [[ -d "$OUT_BASE/runs/_semantic_cache" ]] \
        || { mkdir -p "$OUT_BASE/runs"; cp -r "$SEED_CACHE" "$OUT_BASE/runs/_semantic_cache"; }
}

write_jobs() {
    local spec=$1 tag model object_name sample
    mkdir -p "$dist/claims"
    : > "$dist/jobs.txt.tmp"
    while read -r tag model object_name sample; do
        [[ -z "$tag" || "$tag" == \#* ]] && continue
        echo "$tag|${model//_/ }|$object_name|$samples_dir/$object_name/$sample.npz" >> "$dist/jobs.txt.tmp"
    done < "$spec"
    mv "$dist/jobs.txt.tmp" "$dist/jobs.txt"
    ensure_cache
    echo "$(wc -l < "$dist/jobs.txt") jobs -> $dist/jobs.txt"
}

run_job() {   # tag object_name target
    SNAP_TAG=$1 run_one runs "$1" 16 0 0.5 d0b "$2" "$3"
}

check() {
    local uuid=$1 tag=$2 sample=$3 object_name=${3%_*}
    export CUDA_VISIBLE_DEVICES=$uuid
    ensure_cache
    SNAP_EXTRA="--num_iter 20 --snapshot_iters 0,5,10,20" \
        run_job "$tag" "$object_name" "$samples_dir/$object_name/$sample.npz"
}

release() {
    local claim h pid
    for claim in "$dist"/claims/*/; do
        [[ -e "$claim/done" ]] && continue
        [[ -e "$claim/info" ]] || continue
        h=$(sed -n 's/^host=//p' "$claim/info"); pid=$(sed -n 's/^pid=//p' "$claim/info")
        if ! timeout 20 ssh -n -o BatchMode=yes "$h" "kill -0 $pid" 2>/dev/null; then
            echo "release $(basename "$claim") (worker $h:$pid gone)"
            mkdir -p "$dist/stale"; mv "$claim" "$dist/stale/$(basename "$claim").$(date +%s)"
        fi
    done
}

worker() {
    local uuid=$1 model line candidate key claim start tag jmodel object_name target
    export CUDA_VISIBLE_DEVICES=$uuid
    model=$(gpu_model "$uuid")
    echo "WORKER host=$host gpu=$uuid model=$model any=${ANY_MODEL:-0} pid=$$ start=$(stamp)"
    while true; do
        [[ -e "$dist/STOP" ]] && { echo "STOP file $(stamp)"; break; }
        [[ -e "$dist/vacate/$uuid" ]] && { echo "VACATED: vacate file $(stamp)"; break; }
        sleep 5   # let the memory of the run just finished be released
        gpu_free "$uuid" || { echo "VACATED: GPU not free (other process) $(stamp)"; break; }
        line=""
        for pass in own any; do
            [[ $pass == any && "${ANY_MODEL:-0}" != 1 ]] && break
            while IFS= read -r candidate; do
                IFS='|' read -r tag jmodel object_name target <<< "$candidate"
                [[ $pass == own && "$jmodel" != "$model" ]] && continue
                key="${tag}__$(basename "$target" .npz)"
                [[ -d "$dist/claims/$key" ]] && continue
                if mkdir "$dist/claims/$key" 2>/dev/null; then line=$candidate; break 2; fi
            done < "$dist/jobs.txt"
        done
        [[ -z "$line" ]] && { echo "NO_JOBS_LEFT $(stamp)"; break; }
        IFS='|' read -r tag jmodel object_name target <<< "$line"
        claim="$dist/claims/$key"; start=$(date +%s)
        printf "host=%s\ngpu=%s\nmodel=%s\njob_model=%s\npid=%s\nstart=%s\n" \
            "$host" "$uuid" "$model" "$jmodel" "$$" "$(date '+%F %T')" > "$claim/info"
        echo "CLAIM $key host=$host gpu=$uuid model=$model $(stamp)"
        if run_job "$tag" "$object_name" "$target"; then
            printf "end=%s\nseconds=%s\n" "$(date '+%F %T')" "$(( $(date +%s) - start ))" > "$claim/done"
        else
            echo "FAILED $key host=$host gpu=$uuid $(stamp)"
            mkdir -p "$dist/failed"; mv "$claim" "$dist/failed/$key.$(date +%s).$host"
            break
        fi
    done
    echo "WORKER_DONE host=$host gpu=$uuid $(stamp)"
}

case "${1:-}" in
    jobs)    write_jobs "$2" ;;
    worker)  worker "$2" ;;
    release) release ;;
    check)   [[ -n "${OUT_BASE_OVERRIDE:-}" ]] || { echo "check needs OUT_BASE_OVERRIDE" >&2; exit 2; }
             check "$2" "$3" "$4" ;;
    *) echo "usage: $0 jobs SPEC | worker UUID | release | [OUT_BASE_OVERRIDE=DIR] check UUID TAG SAMPLE" >&2
       exit 2 ;;
esac
