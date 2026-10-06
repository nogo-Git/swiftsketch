#!/usr/bin/env bash
# Phases 10 and 11 of run_v2_chain.sh, spread over free GPUs on several hosts.
#
# The run itself (arguments, output paths, SKIP rule) is run_one from
# run_v2_chain.sh at commit $CODE_COMMIT, read with git show, so every host runs
# exactly the commands the chain would. What this adds is the scheduling:
#
#   jobs     $dist/jobs.txt, one run per line in priority order
#            (phase 10 K-Means + geo, phase 10 D0b beta 0.35, phase 11 B / C)
#   claims   mkdir $dist/claims/<tag>__<sample> is atomic on the shared file
#            system, so a run is started by exactly one worker. The directory
#            holds `info` (host, GPU, start) and then `done` or `failed`.
#   workers  one per (host, GPU UUID). Before every claim the GPU must have no
#            compute process and less than 1 GiB in use; otherwise the worker
#            waits and claims nothing. $dist/reserve/<uuid> also makes it wait
#            (the evaluator borrows the GPU), $dist/STOP_WORKERS_V3 makes it exit.
#  npalgpu01 its chain (run_v2_chain.sh, PHASES="8 9 10 11", started 10-05 22:52)
#            keeps running and checks only final_svg.svg, so the workers here keep
#            out of its way: a run it has started (a RUN line in its phase10/11
#            worker logs) is never claimed, and phase-10 runs are no longer
#            claimed once its phase-8 queue is fully taken (over an hour before
#            it can reach phase 10). Phase 11 is worked from the other end: the
#            chain takes its queue front to back, the workers here back to front,
#            and only runs at least $GAP places ahead of the chain's next index
#            (its phase11_counter, 0 before it gets there). The chain needs about
#            two hours for $GAP runs of its own, the longest run here took 27 min,
#            so the chain cannot reach a run that is still in progress here.
#            If the chain has stopped or finished, these limits no longer apply.
#   v3       jobs_v3.txt: same runs, a 9th field = index in the chain's phase-11
#            queue (-1 for phase 10), phase 11 listed back to front.
#            Before every claim the code must still equal $CODE_COMMIT.
#   failure  a failed run is released for another worker (at most 2 attempts);
#            a worker that fails twice in a row exits.
#
# Usage:
#   run_v2_dist.sh jobs [PHASE...]        write $dist/jobs_v3.txt (default: phases 10 and 11)
#   run_v2_dist.sh worker UUID            loop on this host's GPU UUID
#   run_v2_dist.sh check UUID OUT_BASE    one image (PosOnly n=16 airplane_3) into OUT_BASE
set -uo pipefail

# CODE_COMMIT: the commit whose run_one the workers use; DIST: claims, jobs and
# STOP files, one directory per experiment.
CODE_COMMIT=${CODE_COMMIT:-1027039}
self_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
main_repo="${MAIN_REPO:-$HOME/sketch/swiftsketch}"
dist="${DIST:-$main_repo/ControlSketch/output_v2_logs/dist}"
host=$(hostname)
# Paths whose content the runs and evaluation depend on.
code_paths=(ControlSketch losses tools/eval_rerun_stage.sh tools/build_stage1_eval_inputs.py
            tools/measure_edge_prf.py tools/summarize_v2_phase.py)

code_ok() {   # tracked files only; no index lock, so hosts can check at the same time
    GIT_OPTIONAL_LOCKS=0 git -C "$main_repo" diff --quiet "$CODE_COMMIT" -- "${code_paths[@]}"
}

# Variables, phase_jobs and run_one exactly as committed (the chain's main loop is not taken).
eval "$(git -C "$main_repo" show "$CODE_COMMIT:ControlSketch/run_v2_chain.sh" \
        | sed -n '/^script_dir=/,/^worker() {/p' | sed '$d' \
        | sed "s|^script_dir=.*|script_dir=$self_dir|")"

# On a host with a broken GPU, nvidia-smi -i <UUID> fails outright, so query every
# GPU and pick the row. Row: "uuid, name, memory.used".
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
    local out="$dist/jobs_v3.txt" tmp="$dist/jobs_v3.txt.tmp" phase root tag n seed beta mode filter object_name target
    local phases=("$@"); (( ${#phases[@]} )) || phases=(10 11)
    : > "$tmp"
    for phase in "${phases[@]}"; do
        local lines=()
        while IFS='|' read -r root tag n seed beta mode filter; do
            for object_name in "${classes[@]}"; do
                for target in "$samples_dir/$object_name"/*.npz; do
                    lines+=("$root|$tag|$n|$seed|$beta|$mode|$object_name|$target")
                done
            done
        done < <(if (( phase == 10 )); then phase_jobs 10 | grep kmgeo; phase_jobs 10 | grep -v kmgeo;
                 else phase_jobs "$phase"; fi)
        if (( phase == 11 )); then
            for ((i = ${#lines[@]} - 1; i >= 0; i--)); do echo "${lines[$i]}|$i" >> "$tmp"; done
        else
            printf '%s|-1\n' "${lines[@]}" >> "$tmp"
        fi
    done
    mv "$tmp" "$out"
    echo "$(wc -l < "$out") jobs -> $out"
}

attempts() { ls -d "$dist/attempts/$1".* 2>/dev/null | wc -l; }

# --- staying out of the way of the npalgpu01 chain (see header) ---
chain_logs="$main_repo/ControlSketch/output_v2_logs"
chain_over() { grep -q "STOPPED\|ALL PHASES DONE" "$chain_logs/chain_ablate.log" 2>/dev/null; }
queue_taken() {   # every line of phase $1's queue has been handed to a chain worker
    local q="$chain_logs/phase$1_queue.txt" c="$chain_logs/phase$1_counter"
    [[ -s "$q" && -s "$c" ]] && (( $(cat "$c") >= $(wc -l < "$q") ))
}
phase_of() { case $1 in KMgeo_*|D0b_*) echo 10 ;; *) echo 11 ;; esac; }
phase_open() {
    chain_over && return 0
    case $(phase_of "$1") in
        10) ! queue_taken 8 && [[ ! -e "$chain_logs/phase9_queue.txt" && ! -e "$chain_logs/phase10_queue.txt" ]] ;;
        11) return 0 ;;   # limited by index, see phase11_ahead
    esac
}
GAP=20
phase11_ahead() {   # phase11_ahead INDEX: far enough ahead of the chain's phase-11 position
    chain_over && return 0
    local next=0 c="$chain_logs/phase11_counter"
    [[ -s "$c" ]] && next=$(cat "$c")
    (( $1 >= next + GAP ))
}
started_by_chain() { cat "$chain_logs"/phase1[01]_gpu*.log 2>/dev/null | grep -q "^RUN   $1 $2 "; }

worker() {
    local uuid=$1 failed_here=() consecutive=0 line key claim start status
    export CUDA_VISIBLE_DEVICES=$uuid
    local model; model=$(gpu_model "$uuid")
    echo "WORKER host=$host gpu=$uuid model=$model pid=$$ start=$(date '+%m-%d %H:%M:%S')"
    while true; do
        [[ -e "$dist/STOP_WORKERS_V3" ]] && { echo "STOP_WORKERS_V3 file $(date '+%m-%d %H:%M:%S')"; break; }
        if ! code_ok; then echo "CODE_CHANGED: tree differs from $CODE_COMMIT, exiting $(date '+%m-%d %H:%M:%S')"; break; fi
        if [[ -e "$dist/reserve/$uuid" ]] || ! gpu_free "$uuid"; then
            echo "WAIT  gpu busy or reserved $(date '+%m-%d %H:%M:%S')"; sleep 120; continue
        fi
        line=""
        while IFS= read -r candidate; do
            IFS='|' read -r root tag n seed beta mode object_name target index <<< "$candidate"
            (( index >= 0 )) && ! phase11_ahead "$index" && continue
            key="${tag}__$(basename "$target" .npz)"
            [[ -d "$dist/claims/$key" ]] && continue
            phase_open "$tag" || continue
            started_by_chain "$tag" "$object_name/$(basename "$target" .npz)" && continue
            [[ " ${failed_here[*]} " == *" $key "* ]] && continue
            (( $(attempts "$key") >= 2 )) && continue
            if mkdir "$dist/claims/$key" 2>/dev/null; then line=$candidate; break; fi
        done < "$dist/jobs_v3.txt"
        [[ -z "$line" ]] && { echo "NO_JOBS_LEFT $(date '+%m-%d %H:%M:%S')"; break; }
        IFS='|' read -r root tag n seed beta mode object_name target index <<< "$line"
        claim="$dist/claims/$key"; start=$(date +%s)
        printf "host=%s\ngpu=%s\nmodel=%s\nstart=%s\n" "$host" "$uuid" "$model" "$(date '+%F %T')" > "$claim/info"
        echo "CLAIM $key host=$host gpu=$uuid model=$model $(date '+%m-%d %H:%M:%S')"
        if run_one "$root" "$tag" "$n" "$seed" "$beta" "$mode" "$object_name" "$target"; then
            printf "end=%s\nseconds=%s\n" "$(date '+%F %T')" "$(( $(date +%s) - start ))" > "$claim/done"
            consecutive=0
        else
            echo "FAILED $tag $object_name/$(basename "$target" .npz) host=$host gpu=$uuid"
            mkdir -p "$dist/attempts"
            mv "$claim" "$dist/attempts/$key.$(date +%s).$host"   # release for another worker
            failed_here+=("$key"); consecutive=$((consecutive + 1))
            (( consecutive >= 2 )) && { echo "TWO_FAILURES_IN_A_ROW, exiting"; break; }
        fi
    done
    echo "WORKER_DONE host=$host gpu=$uuid $(date '+%m-%d %H:%M:%S')"
}

check() {   # one image into a separate OUT_BASE, for comparing loss_history.csv
    local uuid=$1 base=$2
    export CUDA_VISIBLE_DEVICES=$uuid
    out_base=$base
    mkdir -p "$base/output_v2_ablate"
    [[ -d "$base/output_v2_ablate/_semantic_cache" ]] \
        || cp -r "$main_repo/ControlSketch/output_v2_ablate/_semantic_cache" "$base/output_v2_ablate/"
    echo "CHECK host=$host gpu=$uuid model=$(gpu_model "$uuid")"
    run_one output_v2_ablate PosOnly_n16_s0 16 0 0.5 posonly airplane "$samples_dir/airplane/airplane_3.npz" \
        && echo CHECK_DONE || echo CHECK_FAILED
}

code_ok || { echo "code differs from $CODE_COMMIT; nothing started" >&2; exit 1; }
case "${1:-}" in
    jobs)   shift; write_jobs "$@" ;;
    worker) worker "$2" ;;
    check)  check "$2" "$3" ;;
    *)      echo "usage: $0 jobs | worker UUID | check UUID OUT_BASE" >&2; exit 2 ;;
esac
