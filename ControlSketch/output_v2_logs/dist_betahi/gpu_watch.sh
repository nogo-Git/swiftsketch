#!/usr/bin/env bash
# Every 5 min: compute processes on my 9 GPUs that belong to someone else.
# Prints one line per finding (event); every check is also logged to gpu_watch.log.
D=/home/takei/sketch/swiftsketch/ControlSketch/output_v2_logs/dist_betahi
LOG=$(dirname "$0")/gpu_watch.log
while true; do
  # active = GPUs whose latest line in launched.txt (matched by UUID prefix) is not "vacated"
  active=$(awk '{key=substr($2,1,12); host[key]=$1; if ($0 ~ /vacated/) st[key]=0; else {st[key]=1; full[key]=$2}}
                END{for (k in st) if (st[k]) print host[k], full[k]}' $D/launched.txt)
  for h in $(echo "$active" | awk '{print $1}' | sort -u); do
    uuids=$(echo "$active" | awk -v h=$h '$1==h{print $2}' | paste -sd'|')
    out=$(timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=10 $h "nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>/dev/null | grep -E '$uuids' | while IFS=', ' read -r u p m rest; do echo \"\$u \$p \$m \$(ps -o user= -p \$p)\"; done" 2>&1 < /dev/null)
    rc=$?
    ts=$(date '+%m-%d %H:%M')
    if (( rc != 0 )); then echo "$ts $h CHECK_FAILED rc=$rc" | tee -a $LOG; continue; fi
    echo "$ts $h ok: $(echo "$out" | tr '\n' ';')" >> $LOG
    other=$(echo "$out" | awk 'NF>=4 && $4!="takei"')
    if [[ -n "$other" ]]; then
      echo "$ts $h OTHER_USER_ON_MY_GPU: $(echo "$other" | tr '\n' ';')"
      # the worker on that GPU claims nothing new while reserve/<uuid> exists
      mkdir -p $D/reserve
      for u in $(echo "$other" | awk '{print $1}' | sort -u); do touch $D/reserve/$u; done
    fi
  done
  sleep 300
done
