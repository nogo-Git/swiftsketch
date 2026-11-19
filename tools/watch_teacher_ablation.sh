#!/bin/bash
# Watcher of the teacher ablation (training -> evaluation -> summary). Exits (and prints why) on the first of:
#   DONE         OUT/summary/report.md written and "SUMMARY done" in OUT/sched.events
#   STOP         RUNS/STOP or OUT/STOP
#   TRAIN_ERROR  Traceback / Error in RUNS/sched.out or a worker.log, or a condition started more than MAX_STARTS times
#   TRAIN_DEAD   the training scheduler (pid in RUNS/sched.pid) gone without EVAL_STARTED in RUNS/sched.events
#   EVAL_ERROR   FAILED / SUMMARY failed in OUT/sched.events, Traceback in OUT/sched.out, OUT/summary.log or a
#                worker log, or a file in OUT/failed
#   EVAL_DEAD    after EVAL_STARTED, no live "<EVAL_SCRIPT> sched" process of mine and no "SUMMARY done"
# Usage: tools/watch_teacher_ablation.sh [RUNS OUT [INTERVAL]]   (defaults: the real directories, 120 s)
R=/home/takei/sketch/swiftsketch/outputs
RUNS=${1:-$R/swiftsketch_runs_teacher_ablation}
OUT=${2:-$R/swiftsketch_eval/final_teacher_ablation}
INTERVAL=${3:-120}
EVAL_SCRIPT=${EVAL_SCRIPT:-swiftsketch_final_eval_teacher_ablation.py}
MAX_STARTS=${MAX_STARTS:-12}
say() { echo "$(date '+%m-%d %H:%M:%S') $1"; exit 0; }
while true; do
  if [ -f "$OUT/summary/report.md" ] && grep -q "SUMMARY done" "$OUT/sched.events" 2>/dev/null; then say DONE; fi
  [ -f "$RUNS/STOP" ] && say "STOP $(cat "$RUNS/STOP")"
  [ -f "$OUT/STOP" ] && say "STOP (eval) $(cat "$OUT/STOP")"
  hit=$(grep -lE "Traceback|Error" "$RUNS/sched.out" "$RUNS"/*/worker.log 2>/dev/null | head -3)
  [ -n "$hit" ] && say "TRAIN_ERROR $hit: $(grep -hE -m2 'Traceback|Error' $hit | tail -2)"
  for c in $(grep -oE "WORKER_START [^ ]+" "$RUNS/sched.events" 2>/dev/null | sort | uniq -c | awk -v m=$MAX_STARTS '$1 > m {print $3}'); do
    say "TRAIN_ERROR $c started more than $MAX_STARTS times: $(tail -3 "$RUNS/$c/worker.log" 2>/dev/null)"
  done
  if ! grep -q EVAL_STARTED "$RUNS/sched.events" 2>/dev/null; then
    pid=$(cat "$RUNS/sched.pid" 2>/dev/null)
    if [ -z "$pid" ] || ! ps -o cmd= -p "$pid" 2>/dev/null | grep -q swiftsketch_train_sched; then
      grep -q ALL_DONE "$RUNS/sched.events" 2>/dev/null || say "TRAIN_DEAD scheduler pid ${pid:-none}: $(tail -3 "$RUNS/sched.out" 2>/dev/null)"
    fi
  else
    ev=$(grep -E "FAILED|SUMMARY failed" "$OUT/sched.events" 2>/dev/null | tail -1)
    [ -n "$ev" ] && say "EVAL_ERROR $ev"
    hit=$(grep -lE "Traceback" "$OUT/sched.out" "$OUT/summary.log" "$OUT"/worker_*.log 2>/dev/null | head -3)
    [ -n "$hit" ] && say "EVAL_ERROR $hit: $(grep -h -A0 -E 'Error|Exit' $hit | tail -2)"
    [ -n "$(ls -A "$OUT/failed" 2>/dev/null)" ] && say "EVAL_ERROR failed jobs: $(ls "$OUT/failed")"
    if ! pgrep -u "$(id -u)" -f "$EVAL_SCRIPT sched" > /dev/null; then
      sleep 20  # the summary may just be finishing
      grep -q "SUMMARY done" "$OUT/sched.events" 2>/dev/null || say "EVAL_DEAD no evaluation scheduler: $(tail -2 "$OUT/sched.out" 2>/dev/null)"
    fi
  fi
  sleep "$INTERVAL"
done
