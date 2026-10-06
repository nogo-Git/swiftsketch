#!/usr/bin/env bash
# Overnight coordinator (runs on npalgpu01, nohup). Every 5 minutes:
#   1. evaluation (F4 / Coverage / Recognition via tools/eval_rerun_stage.sh) of a
#      phase-10/11 group as soon as all its runs exist -- unless the npalgpu01
#      chain has already entered that phase, in which case the chain does it;
#   2. DreamSIM / MS-SSIM (perceptual_batch.sh) for every evaluated condition
#      of phases 8-11 that lacks them;
#   3. the ablation tables (tools/analyze_geo_ablation.py) and, once n = 16
#      A/B/C are evaluated, the qualitative figure (tools/make_geo_ablation_figure.py);
#   4. OVERNIGHT_REPORT.txt.
# GPU work borrows a pool GPU: $dist/reserve/<uuid> stops its worker claiming,
# and the job starts once gpu_is_free.sh says the GPU is idle.
set -uo pipefail
cs=/home/takei/sketch/swiftsketch/ControlSketch
repo=/home/takei/sketch/swiftsketch
logs=$cs/output_v2_logs
dist=$logs/dist
A=$repo/outputs/analysis
py=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
mkdir -p "$dist/reserve" "$dist/coord"

log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }

all_exist() {   # all_exist ROOT TAG...: 50 final_svg.svg per tag
    local root=$1 tag; shift
    for tag; do
        (( $(ls "$cs/$root/$tag"/*/*/*/final_svg.svg 2>/dev/null | wc -l) >= 50 )) || return 1
    done
}

# Runs "$@" on a borrowed pool GPU; @GPU@ in the arguments becomes its UUID.
with_gpu() {
    local entry host uuid waited args
    while read -r host uuid; do
        [[ -z "$host" || "$host" == \#* ]] && continue
        touch "$dist/reserve/$uuid"; waited=0
        until ssh -n -o BatchMode=yes "$host" bash "$dist/gpu_is_free.sh" "$uuid"; do
            sleep 60; waited=$((waited + 60))
            (( waited >= 2700 )) && break
        done
        if ssh -n -o BatchMode=yes "$host" bash "$dist/gpu_is_free.sh" "$uuid"; then
            args="${*//@GPU@/$uuid}"
            log "GPU $host $uuid: $args"
            ssh -n -o BatchMode=yes "$host" "cd $repo && $args"
            local rc=$?
            rm -f "$dist/reserve/$uuid"
            return $rc
        fi
        log "GPU $host $uuid not free after 45 min, trying the next"
        rm -f "$dist/reserve/$uuid"
    done < "$dist/eval_gpus.txt"
    return 1
}

evaluate_group() {   # evaluate_group NAME PHASE ROOT PREFIX TAG...
    local name=$1 phase=$2 root=$3 prefix=$4; shift 4
    [[ -e "$dist/coord/$name.done" ]] && return 0
    all_exist "$root" "$@" || return 0
    if [[ -e "$logs/phase${phase}_queue.txt" ]]; then
        log "$name: npalgpu01 chain is in phase $phase; its evaluation is left to the chain"
        touch "$dist/coord/$name.done"; return 0
    fi
    log "$name: all runs exist, evaluating"
    if with_gpu tools/eval_rerun_stage.sh "$cs/$root" "$prefix" @GPU@ "$@" \
            >> "$dist/coord/$name.log" 2>&1; then
        touch "$dist/coord/$name.done"; log "$name: evaluated"
    else
        log "$name: evaluation FAILED (see $dist/coord/$name.log)"
    fi
}

needs_perceptual() {
    local spec prefix tag
    for spec in v2_kmgeo_p10:KMgeo_n16_s1 v2_kmgeo_p10:KMgeo_n24_s1 v2_kmgeo_p10:KMgeo_n32_s1 \
                v2_kmgeo_p10:KMgeo_n16_s2 v2_kmgeo_p10:KMgeo_n24_s2 v2_kmgeo_p10:KMgeo_n32_s2 \
                v2_d0b_p10:D0b_b035_n32_s1 v2_d0b_p10:D0b_b035_n32_s2; do
        prefix=${spec%%:*}; tag=${spec#*:}
        [[ -s "$A/${prefix}_eval/${tag}_scores.csv" && ! -s "$A/perceptual_v2/${tag}_dreamsim.json" ]] && return 0
    done
    for spec in v2_ablate_p8:NoSDS_n16_s0 v2_ablate_p8:PosOnly_n16_s0 v2_ablate_p8:CovOnly_n16_s0 \
                v2_ablate_p9:NoSDS_n24_s0 v2_ablate_p9:NoSDS_n32_s0 \
                v2_ablate_p11:PosOnly_n24_s0 v2_ablate_p11:PosOnly_n32_s0 \
                v2_ablate_p11:CovOnly_n24_s0 v2_ablate_p11:CovOnly_n32_s0; do
        prefix=${spec%%:*}; tag=${spec#*:}
        [[ -s "$A/${prefix}_eval/${tag}_scores.csv" && ! -s "$A/geo_ablation/perceptual/$tag.json" ]] && return 0
    done
    return 1
}

all_perceptual() {   # every phase 8-11 condition has its DreamSIM / MS-SSIM JSON
    local tag
    for tag in KMgeo_n16_s1 KMgeo_n24_s1 KMgeo_n32_s1 KMgeo_n16_s2 KMgeo_n24_s2 KMgeo_n32_s2 \
               D0b_b035_n32_s1 D0b_b035_n32_s2; do
        [[ -s "$A/perceptual_v2/${tag}_dreamsim.json" ]] || return 1
    done
    for tag in NoSDS_n16_s0 PosOnly_n16_s0 CovOnly_n16_s0 NoSDS_n24_s0 NoSDS_n32_s0 \
               PosOnly_n24_s0 PosOnly_n32_s0 CovOnly_n24_s0 CovOnly_n32_s0; do
        [[ -s "$A/geo_ablation/perceptual/$tag.json" ]] || return 1
    done
}

eval_finished() {   # the evaluator writes ALL DONE at the end of each eval_rerun_stage.sh
    grep -q "ALL DONE" "$A/$1_eval/logs/evaluator.log" 2>/dev/null
}

log "coordinator start (pid $$)"
while true; do
    evaluate_group p10_kmgeo 10 output_v2_kmgeo v2_kmgeo_p10 \
        KMgeo_n16_s1 KMgeo_n24_s1 KMgeo_n32_s1 KMgeo_n16_s2 KMgeo_n24_s2 KMgeo_n32_s2
    evaluate_group p10_d0b 10 output_v2_d0b v2_d0b_p10 D0b_b035_n32_s1 D0b_b035_n32_s2
    evaluate_group p11 11 output_v2_ablate v2_ablate_p11 \
        PosOnly_n24_s0 PosOnly_n32_s0 CovOnly_n24_s0 CovOnly_n32_s0

    # Perceptual only once no evaluation of the same prefix is still being written.
    if needs_perceptual; then
        log "perceptual: pending conditions found"
        if with_gpu bash "$dist/perceptual_batch.sh" @GPU@ >> "$dist/coord/perceptual.log" 2>&1; then
            log "perceptual: done"
        else
            log "perceptual: FAILED or partial (see $dist/coord/perceptual.log)"
        fi
    fi

    if eval_finished v2_ablate_p8 || eval_finished v2_ablate_p9 || eval_finished v2_ablate_p11; then
        (cd "$repo" && "$py" tools/analyze_geo_ablation.py > "$dist/coord/analysis.log" 2>&1) \
            || log "analysis FAILED (see $dist/coord/analysis.log)"
        if eval_finished v2_ablate_p8 && [[ ! -s "$A/figure_geo_ablation/geo_ablation_n16.png" ]]; then
            (cd "$repo" && "$py" tools/make_geo_ablation_figure.py >> "$dist/coord/figure.log" 2>&1) \
                && log "figure written" || log "figure FAILED (see $dist/coord/figure.log)"
        fi
    fi

    "$py" "$dist/overnight_report.py" > /dev/null 2>> "$dist/coord/report.err" \
        || log "report FAILED (see $dist/coord/report.err)"

    if all_perceptual; then
        log "everything evaluated; coordinator exits"
        break
    fi
    sleep 300
done
