#!/usr/bin/env bash
# Every 10 min: start a phase-13 worker on a pool GPU that was free on two
# consecutive checks and has no worker of mine. Prints one line per action.
S=$(dirname "$0")
D=/home/takei/sketch/swiftsketch/ControlSketch/output_v2_logs/dist_betahi
CS=/home/takei/sketch/swiftsketch/ControlSketch
LOG=$S/gpu_autoadd.log
declare -A seen_free
while true; do
  [[ -e $D/STOP_WORKERS_V3 ]] && { echo "$(date '+%m-%d %H:%M') STOP file, autoadd exits"; exit 0; }
  # unclaimed jobs left?
  left=$(cut -d'|' -f2,8 $D/jobs_v3.txt | while IFS='|' read -r tag t; do
           k="${tag}__$(basename "$t" .npz)"; [[ -d $D/claims/$k ]] || echo x; done | wc -l)
  if (( left == 0 )); then echo "$(date '+%m-%d %H:%M') no unclaimed jobs, autoadd exits"; exit 0; fi
  for h in $(awk '{print $1}' $S/gpu_pool.txt | sort -u); do
    info=$(timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=10 $h \
      "nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits 2>/dev/null; echo APPS; nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null; echo MINE; pgrep -u takei -af 'run_v2_dist.sh worker' | grep -o 'GPU-[0-9a-f-]*' | sort -u" 2>/dev/null < /dev/null) \
      || { echo "$(date '+%m-%d %H:%M') $h ssh failed" >> $LOG; continue; }
    for u in $(awk -v h=$h '$1==h{print $2}' $S/gpu_pool.txt); do
      used=$(echo "$info" | sed -n '1,/^APPS$/p' | grep "^$u, " | awk -F', ' '{print $2}')
      apps=$(echo "$info" | sed -n '/^APPS$/,/^MINE$/p' | grep -c "$u")
      mine=$(echo "$info" | sed -n '/^MINE$/,$p' | grep -c "$u")
      if (( mine > 0 )); then seen_free[$u]=0; continue; fi
      if [[ "$used" =~ ^[0-9]+$ ]] && (( used < 1024 && apps == 0 )); then
        seen_free[$u]=$(( ${seen_free[$u]:-0} + 1 ))
      else
        seen_free[$u]=0
      fi
      echo "$(date '+%m-%d %H:%M') $h $u used=${used:-?} apps=$apps mine=$mine free_streak=${seen_free[$u]}" >> $LOG
      if (( ${seen_free[$u]} >= 2 )); then
        rm -f $D/reserve/$u
        timeout 30 ssh -o BatchMode=yes $h "cd $CS && CODE_COMMIT=a55be65 DIST=$D nohup ./run_v2_dist.sh worker $u >> $D/worker_${h}_gpu$u.log 2>&1 < /dev/null &" < /dev/null
        echo "$h $u $(date '+%m-%d %H:%M:%S') autoadd" >> $D/launched.txt
        echo "$(date '+%m-%d %H:%M') ADDED worker $h $u"
        seen_free[$u]=0
      fi
    done
  done
  sleep 600
done
