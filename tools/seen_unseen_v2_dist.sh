#!/usr/bin/env bash
# V2 (and ControlSketch) runs of the Seen / Unseen large evaluation (outputs/seen_unseen_large/),
# a copy of tools/run_opt_compare_dist.sh with these changes only:
#
#   code      the runs use the code of $CODE_COMMIT (default 67e8d749267, the commit of the
#             120 runs of outputs/opt_compare) from the git worktree $CODE_REPO
#             (default ~/sketch/swiftsketch_wt_67e8), not the working tree of the main repo,
#             which has uncommitted changes of another session in ControlSketch/ and losses/
#   base      $SUL_BASE (outputs/seen_unseen_large/<part>); runs go to
#             $SUL_BASE/runs/<tag>/<class>/<sample>/<sample>_<n>_strokes_<tag>/final_svg.svg,
#             the SAM3 cache is $SUL_BASE/runs/_semantic_cache (for v2_seen a copy of
#             outputs/opt_compare/runs/_semantic_cache, the SAM3 of 11/4; the original is not written)
#   jobs      $SUL_BASE/dist/jobs.txt, written by `jobs LIST MODE` from a list "class path.npz":
#               MODE d0b: T16_s0 / T24_s0 / T32_s0 (object_sketching_table_v2.py --zero_order
#                         interior, mode d0b, beta 0.5, seed 0: the settings of the 120)
#               MODE km:  KM16_s0 / KM24_s0 / KM32_s0 (the ControlSketch of the main table:
#                         object_sketching.py, mode km of run_v2_chain.sh, seed 0)
#             a run needs $SUL_BASE/dist/claims/sam3__<sample>/done only when REQUIRE_SAM3=1
#   timeout   a run over $RUN_TIMEOUT s (default 5400 = 90 min) is killed; its claim goes to
#             dist/attempts/ and the job back to the queue (at most 2 attempts)
#   SUL_EXTRA_ARGS  appended to the command (only the NFS-recovery check: --num_iter 30)
#   other user: as before; the worker finishes the run in progress, then exits (vacate file).
#
# Usage: SUL_BASE=... tools/seen_unseen_v2_dist.sh jobs LIST MODE | worker UUID | show SAMPLE
set -uo pipefail
CODE_COMMIT=${CODE_COMMIT:-67e8d749267}
main_repo="$HOME/sketch/swiftsketch"
code_repo="${CODE_REPO:-$HOME/sketch/swiftsketch_wt_67e8}"
self_dir="$code_repo/ControlSketch"
base="${SUL_BASE:?set SUL_BASE}"
dist="$base/dist"
host=$(hostname)
code_paths=(ControlSketch losses configs/element_weights_v2 tools/teacher_v2.py tools/opt_compare.py tools/table_uniform_init_check.py
            tools/draft_tables_sam3.py)

code_ok() {
    [[ "$(git -C "$code_repo" rev-parse HEAD)" == "$(git -C "$code_repo" rev-parse "$CODE_COMMIT")" ]] \
        && GIT_OPTIONAL_LOCKS=0 git -C "$code_repo" diff --quiet "$CODE_COMMIT" -- "${code_paths[@]}"
}

export OUT_BASE="$base"
export SAMPLES_DIR="$main_repo/outputs/opt_compare/inputs"   # existence check only
export SEED_CACHE="$base/runs/_semantic_cache"
export MAIN_REPO="$main_repo"
mkdir -p "$SEED_CACHE"
eval "$(git -C "$code_repo" show "$CODE_COMMIT:ControlSketch/run_v2_chain.sh" \
        | sed -n '/^script_dir=/,/^worker() {/p' | sed '$d' \
        | sed "s|^script_dir=.*|script_dir=$self_dir|")"
real_python=$python_bin

review_python() {
    local script=$1; shift
    case ${REVIEW_COND:?} in
        T16_*|T24_*|T32_*) ${SHOW_ONLY:+echo} timeout -k 60 "${RUN_TIMEOUT:-5400}" "$real_python" "${script/object_sketching.py/object_sketching_table_v2.py}" \
                  --zero_order interior "$@" ${SUL_EXTRA_ARGS:-} ;;
        KM16_*|KM24_*|KM32_*) ${SHOW_ONLY:+echo} timeout -k 60 "${RUN_TIMEOUT:-5400}" "$real_python" "$script" "$@" ${SUL_EXTRA_ARGS:-} ;;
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
    local list=$1 mode=$2 out="$dist/jobs.txt" tmp="$dist/jobs.txt.tmp" n prefix
    mkdir -p "$dist/claims"
    [[ -e "$out" ]] && { echo "$out exists; not rewritten" >&2; return 1; }
    case $mode in d0b) prefix=T ;; km) prefix=KM ;; *) echo "mode d0b|km" >&2; return 2 ;; esac
    : > "$tmp"
    for n in 16 24 32; do
        awk -v n=$n -v p=$prefix -v m=$mode '{print "runs|" p n "_s0|" n "|0|0.5|" m "|" $1 "|" $2}' "$list" >> "$tmp"
    done
    mv "$tmp" "$out"
    echo "$(wc -l < "$out") jobs -> $out"
}

show() {
    wait_gpu_idle() { :; }
    grep "/$1.npz$" "$dist/jobs.txt" | while IFS='|' read -r root tag n seed beta mode object_name target; do
        echo -n "$tag: "
        SHOW_ONLY=1 REVIEW_COND=$tag run_one "$root" "$tag" "$n" "$seed" "$beta" "$mode" "$object_name" "$target"
    done
}

run_job() { REVIEW_COND=$2 run_one "$@"; }
attempts() { ls -d "$dist/attempts/$1".* 2>/dev/null | wc -l; }
stamp() { date '+%m-%d %H:%M:%S'; }

worker() {
    local uuid=$1 failed_here=() consecutive=0 line key claim start
    export CUDA_VISIBLE_DEVICES=$uuid
    local model; model=$(gpu_model "$uuid")
    local index; index=$(gpu_index "$uuid")
    echo "WORKER host=$host gpu=$uuid model=$model pid=$$ start=$(stamp)"
    mkdir -p "$dist/claims"
    while true; do
        [[ -e "$dist/STOP" ]] && { echo "STOP file $(stamp)"; break; }
        [[ -e "$dist/vacate/$uuid" ]] && { echo "VACATED: vacate file $(stamp)"; break; }
        code_ok || { echo "CODE_CHANGED: $code_repo differs from $CODE_COMMIT, exiting $(stamp)"; break; }
        sleep 5
        gpu_free "$uuid" || { echo "VACATED: GPU not free (other process) $(stamp)"; break; }
        line=""
        while IFS= read -r candidate; do
            IFS='|' read -r root tag n seed beta mode object_name target <<< "$candidate"
            key="${tag}__$(basename "$target" .npz)"
            [[ -d "$dist/claims/$key" ]] && continue
            [[ "${REQUIRE_SAM3:-0}" == 1 && ! -e "$dist/claims/sam3__$(basename "$target" .npz)/done" ]] && continue
            [[ " ${failed_here[*]} " == *" $key "* ]] && continue
            (( $(attempts "$key") >= 2 )) && continue
            if mkdir "$dist/claims/$key" 2>/dev/null; then
                printf "host=%s\ngpu_index=%s\ngpu=%s\nmodel=%s\npid=%s\nstart=%s\n" \
                    "$host" "$index" "$uuid" "$model" "$$" "$(date '+%F %T')" > "$dist/claims/$key/info"
                line=$candidate; break
            fi
        done < "$dist/jobs.txt"
        [[ -z "$line" ]] && { echo "NO_JOBS_LEFT $(stamp)"; break; }
        IFS='|' read -r root tag n seed beta mode object_name target <<< "$line"
        key="${tag}__$(basename "$target" .npz)"
        claim="$dist/claims/$key"; start=$(date +%s)
        echo "CLAIM $key host=$host gpu=$uuid model=$model $(stamp)"
        if run_job "$root" "$tag" "$n" "$seed" "$beta" "$mode" "$object_name" "$target"; then
            printf "end=%s\nseconds=%s\n" "$(date '+%F %T')" "$(( $(date +%s) - start ))" > "$claim/done"
            consecutive=0
        else
            echo "FAILED $key host=$host gpu=$uuid seconds=$(( $(date +%s) - start )) $(stamp)"
            mkdir -p "$dist/attempts"
            mv "$claim" "$dist/attempts/$key.$(date +%s).$host"
            failed_here+=("$key"); consecutive=$((consecutive + 1))
            (( consecutive >= 2 )) && { echo "TWO_FAILURES_IN_A_ROW, exiting"; break; }
        fi
    done
    echo "WORKER_DONE host=$host gpu=$uuid $(stamp)"
}

code_ok || { echo "code at $code_repo differs from $CODE_COMMIT; nothing started" >&2; exit 1; }
case "${1:-}" in
    jobs)   write_jobs "$2" "$3" ;;
    worker) worker "$2" ;;
    show)   show "$2" ;;
    *)      echo "usage: $0 jobs LIST MODE | worker UUID | show SAMPLE" >&2; exit 2 ;;
esac
