#!/usr/bin/env bash
# 確認用の画像の生成（confirm_data_sched）と SAM3（confirm_tables_sam3/sched）の 2 つのスケジューラが両方終わってから、
# 集計（tools/confirm_tables_sam3_summary.py）を作り、今回の新規ファイルだけをコミットする。
# runs/・キャッシュ・生成した画像（confirm_data/）は入れない。
repo=$HOME/sketch/swiftsketch
py=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
finished() { grep -q "ALL DONE\|STOP file" "$1/events.txt" && ! pgrep -u "$(id -un)" -f "$1/scheduler.sh" > /dev/null; }
until finished "$repo/outputs/confirm_data_sched" && finished "$repo/outputs/confirm_tables_sam3/sched"; do sleep 300; done
cd "$repo" || exit 1
CUDA_VISIBLE_DEVICES= $py tools/confirm_tables_sam3_summary.py > outputs/confirm_tables_sam3/sched/summary_run.txt 2>&1 \
    || { echo "$(date) summary failed, not committing"; exit 1; }
dist=ControlSketch/output_v2_logs/dist
files=(tools/heldout_split.py tools/make_confirm_data.py tools/confirm_tables_sam3.py tools/confirm_tables_sam3_summary.py
       outputs/data_split_20261027/split.json outputs/data_split_20261027/heldout_eval_100.txt
       outputs/confirm_data_sched/scheduler.sh outputs/confirm_data_sched/gpus.txt
       outputs/confirm_tables_sam3/sched/scheduler.sh outputs/confirm_tables_sam3/sched/gpus.txt
       outputs/confirm_tables_sam3/sched/commit_after_schedulers.sh
       outputs/confirm_tables_sam3/summary outputs/confirm_tables_sam3/overlays outputs/confirm_tables_sam3/per_image
       $dist/judge_hostchecks_20261026.py $dist/judge_hostchecks_20261026_v2.py $dist/judge_hostchecks_20261026_v3.py
       $dist/hostcheck_repeat_20261026.tsv $dist/hostcheck_determinism_20261026_v3.tsv
       $dist/hostcheck_results_20261026_v3.txt $dist/hostcheck_detail_20261026_v3.tsv
       $dist/hostcheck_pass_20261026_v3.txt $dist/gpu_pool_20261026_v3.txt
       outputs/plan_20261027/estimate.md)
if [[ -n "$(git diff --cached --name-only)" ]]; then echo "$(date) index not empty, not committing"; exit 1; fi
for f in "${files[@]}"; do
    [[ -e "$f" ]] || { echo "$(date) $f missing, not committing"; exit 1; }
    if git ls-files --error-unmatch "$f" > /dev/null 2>&1 && [[ ! -d "$f" ]]; then echo "$(date) $f already tracked, not committing"; exit 1; fi
done
git add -- "${files[@]}"
if git diff --cached --name-status | grep -v '^A'; then echo "$(date) non-new file staged, not committing"; git reset -q; exit 1; fi
git commit -q -F - <<'MSG'
確認用の画像（評価用の取り分け・8 クラスの SDXL 生成）と，14 クラスの表の要素の SAM3 を確認用の画像で確かめるスクリプト・集計（重ねた画像・検出率・重なり・物体を覆う割合・除外の案）を追加

1 画像確認の判定を 2 段（決定的な部分の一致と，繰り返しの差の最大値の 1.5 倍）にした判定スクリプトと結果，今後の所要時間の見積もりも追加。

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
MSG
echo "$(date) committed $(git log --oneline -1)"
