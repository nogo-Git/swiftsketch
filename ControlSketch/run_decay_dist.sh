#!/usr/bin/env bash
# Ablation of the geometry-loss weight decay
#     lambda(r) = exp(-max(r - r_h, 0) / r_d)       (losses/geo_loss.py, GeoLoss.forward)
# r_h = --geo_hold, r_d = --geo_decay. The proposed method (D0b v2) runs with
# r_h = r_d = 0.2; here only those two change:
#
#   NoDecay    r_h = 1.0             lambda = 1 for every step (r <= 1)
#   FastDecay  r_h = 0.2, r_d = 0.1
#   SlowDecay  r_h = 0.2, r_d = 0.4
#
# beta 0.5, seed 0, the 50 evaluation images, n = 16 / 24 / 32. The run itself is
# run_one of ControlSketch/run_v2_chain.sh at commit $CODE_COMMIT (read with git
# show, as run_v2_dist.sh does) in mode d0b, so every other argument is the one
# of the proposed method; the decay arguments are appended after them, and
# argparse keeps the last value. Outputs go to $OUT_BASE/runs/<tag>/.
#
#   jobs     $DIST/jobs.txt, one run per line: NoDecay first, then Fast, then Slow
#   claims   mkdir $DIST/claims/<tag>__<sample> (atomic on the shared file
#            system). `info` holds host, GPU, worker pid and start; `done` the end.
#   worker   one per (host, GPU UUID). Before every claim the GPU must have no
#            compute process and < 1 GiB in use. If it does not, someone else is
#            on it: the worker exits (VACATED) instead of waiting; the run it had
#            in progress was finished first. $DIST/vacate/<uuid> (written by
#            run_decay_sched.sh) does the same, $DIST/STOP stops every worker.
#   resume   a run whose final_svg.svg exists is skipped (run_one); a claim with
#            no `done` whose worker is gone is released by run_decay_sched.sh.
#   failure  a failed run is released for another worker (at most 2 attempts);
#            a worker that fails twice in a row exits.
#
# Usage:
#   run_decay_dist.sh jobs              write $DIST/jobs.txt
#   run_decay_dist.sh worker UUID       loop on this host's GPU UUID
set -uo pipefail

CODE_COMMIT=${CODE_COMMIT:?set CODE_COMMIT}
self_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
decay_base="${DECAY_BASE:-$main_repo/outputs/ablation_decay}"
dist="$decay_base/dist"
host=$(hostname)
code_paths=(ControlSketch losses)

code_ok() {
    GIT_OPTIONAL_LOCKS=0 git -C "$main_repo" diff --quiet "$CODE_COMMIT" -- "${code_paths[@]}"
}

# Variables, phase_jobs and run_one exactly as committed (OUT_BASE: where runs go;
# the semantic seed cache is the one every v2 run started from).
export OUT_BASE="$decay_base"
export SEED_CACHE="${SEED_CACHE:-$main_repo/ControlSketch/output_dedup_seed_cache}"
eval "$(git -C "$main_repo" show "$CODE_COMMIT:ControlSketch/run_v2_chain.sh" \
        | sed -n '/^script_dir=/,/^worker() {/p' | sed '$d' \
        | sed "s|^script_dir=.*|script_dir=$self_dir|")"
real_python=$python_bin

decay_args() {
    case $1 in
        NoDecay_*)   echo --geo_hold 1.0 ;;
        FastDecay_*) echo --geo_hold 0.2 --geo_decay 0.1 ;;
        SlowDecay_*) echo --geo_hold 0.2 --geo_decay 0.4 ;;
        *) return 1 ;;
    esac
}
# run_one calls "$python_bin" object_sketching.py ...; append the decay arguments.
decay_python() { "$real_python" "$@" ${DECAY_ARGS:?}; }
python_bin=decay_python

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
    local out="$dist/jobs.txt" tmp="$dist/jobs.txt.tmp" cond n object_name target
    : > "$tmp"
    for cond in NoDecay FastDecay SlowDecay; do
        for n in 16 24 32; do
            for object_name in "${classes[@]}"; do
                for target in "$samples_dir/$object_name"/*.npz; do
                    echo "runs|${cond}_n${n}_s0|$n|0|0.5|d0b|$object_name|$target" >> "$tmp"
                done
            done
        done
    done
    mv "$tmp" "$out"
    # One semantic cache for the output root, copied once, as run_phase does.
    [[ -d "$decay_base/runs/_semantic_cache" ]] \
        || { mkdir -p "$decay_base/runs"; cp -r "$seed_cache" "$decay_base/runs/_semantic_cache"; }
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
        if DECAY_ARGS=$(decay_args "$tag") \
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
