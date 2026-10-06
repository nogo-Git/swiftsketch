#!/usr/bin/env bash
# perceptual_batch.sh UUID: DreamSIM / MS-SSIM for every phase 8-11 condition evaluated but
# not yet scored. Phase 10 -> outputs/analysis/perceptual_v2/<tag>_dreamsim.json (as phase 2-4);
# ablation tags -> outputs/analysis/geo_ablation/perceptual/<tag>.json (analyze_geo_ablation).
set -uo pipefail
uuid=$1
repo=/home/takei/sketch/swiftsketch; A=$repo/outputs/analysis
py=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
qpy=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env_qwen/bin/python
script=$HOME/sketch/eval/compute_xdog_perceptual_scores.py
status=0
for spec in v2_kmgeo_p10:KMgeo_n16_s1 v2_kmgeo_p10:KMgeo_n24_s1 v2_kmgeo_p10:KMgeo_n32_s1 \
            v2_kmgeo_p10:KMgeo_n16_s2 v2_kmgeo_p10:KMgeo_n24_s2 v2_kmgeo_p10:KMgeo_n32_s2 \
            v2_d0b_p10:D0b_b035_n32_s1 v2_d0b_p10:D0b_b035_n32_s2; do
    prefix=${spec%%:*}; tag=${spec#*:}
    out=$A/perceptual_v2/${tag}_dreamsim.json; src=$A/${prefix}_eval_inputs/$tag.csv
    [[ -s "$out" || ! -s "$A/${prefix}_eval/${tag}_scores.csv" ]] && continue
    echo "perceptual $tag $(date '+%m-%d %H:%M:%S')"
    (cd "$(dirname "$script")" && CUDA_VISIBLE_DEVICES=$uuid "$qpy" "$script" --input-csv "$src" \
        --output "$out" --device cuda) || status=1
done
(cd "$repo" && "$py" tools/analyze_geo_ablation.py --run-perceptual --gpu "$uuid" > /dev/null) || status=1
exit $status
