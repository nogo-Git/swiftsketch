#!/usr/bin/env bash
# After the (a) rerun: evaluate it, merge dedup-masks, test, start the v2 chain.
# Stops at the first failing step and says why in STATUS.
set -uo pipefail
repo=$HOME/sketch/swiftsketch; cs=$repo/ControlSketch; A=$repo/outputs/analysis
logs=$cs/output_v2_logs; py=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
stop() { echo "STOPPED before phase 1: $* $(date '+%m-%d %H:%M')" | tee -a "$logs/STATUS"; exit 1; }
echo "post_a started $(date '+%m-%d %H:%M')"
until [ "$(grep -l '^DONE phase=a' $cs/output_rerun_logs/phase_a_slot*.log 2>/dev/null | wc -l)" -ge 4 ]; do sleep 120; done
grep -h '^DONE phase=a' $cs/output_rerun_logs/phase_a_slot*.log
grep -q '^FAILED' $cs/output_rerun_logs/phase_a_slot*.log && stop "(a) has failed runs"
grep -h '^DONE phase=a' $cs/output_rerun_logs/phase_a_slot*.log | grep -vq 'failures=0' && stop "(a) reported failures"
[ "$(find $cs/output_rerun_stage3_n $cs/output_rerun_stage4_n32 -name final_svg.svg | wc -l)" -eq 100 ] || stop "(a) is missing runs"
echo "(a) complete; evaluating $(date '+%H:%M')"
$repo/tools/eval_rerun_stage.sh $cs/output_rerun_stage3_n rerun_stage3 0 D0b || stop "(a) n=24 evaluation failed"
$repo/tools/eval_rerun_stage.sh $cs/output_rerun_stage4_n32 rerun_stage4 0 D0b || stop "(a) n=32 evaluation failed"
{
  echo "## n=24"; $py $repo/tools/compare_rerun_scores.py "old D0b n24 (cache bug)=stage3:D0b" "new D0b n24=rerun_stage3:D0b" "D0 n24=stage3:D0" "K-Means n24=normal:normal_n24"
  echo; echo "## n=32"; $py $repo/tools/compare_rerun_scores.py "old D0b n32 (cache bug)=stage4:D0b" "new D0b n32=rerun_stage4:D0b" "D0 n32=stage4:D0" "K-Means n32=normal:normal_n32"
} > $A/rerun_a_summary.txt 2>&1 || stop "(a) summary failed"
echo "merging dedup-masks $(date '+%H:%M')"
git -C $repo merge --ff-only dedup-masks || stop "merge of dedup-masks failed"
(cd $repo && $py -m unittest discover -s tests -p 'test_*.py') > $logs/tests_after_merge.log 2>&1 || stop "tests failed after the merge (see tests_after_merge.log)"
echo "starting chain $(date '+%H:%M')"
nohup $cs/run_v2_chain.sh 1 > $logs/chain.log 2>&1 &
echo "chain pid $!"
