#!/usr/bin/env bash
# Every 2 minutes: judge the one-image checks; for every host+GPU model that passed,
# start run_v2_dist.sh workers on its candidate GPUs (once each). Exits when every
# candidate is either launched or its check has finished without passing.
set -uo pipefail
cs=/home/takei/sketch/swiftsketch/ControlSketch
logs=$cs/output_v2_logs; dist=$logs/dist
py=/mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python
touch "$dist/launched.txt"
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
while true; do
    "$py" "$dist/judge_hostchecks.py" > /dev/null 2>> "$dist/launcher.err"
    pending=0
    while read -r host label uuid big; do
        [[ -z "$host" || "$host" == \#* ]] && continue
        grep -q "$uuid" "$dist/launched.txt" && continue
        line=$(grep "^  $host $label " "$dist/hostcheck_results.txt")
        if [[ "$line" == *合格* && "$line" != *不合格* ]]; then
            if timeout 60 ssh -n -o BatchMode=yes "$host" \
                "cd $cs; setsid nohup ./run_v2_dist.sh worker $uuid > $logs/dist_${host}_gpu$uuid.log 2>&1 < /dev/null &"; then
                echo "$host $label $uuid $(date '+%m-%d %H:%M:%S')" >> "$dist/launched.txt"
                (( big )) && echo "$host $uuid" >> "$dist/eval_gpus.txt"
                log "worker started: $host $label $uuid"
            else
                log "ssh failed: $host $uuid"; pending=1
            fi
        elif [[ "$line" == *不合格* || "$line" == *失敗* ]]; then
            grep -q "^$host $label " "$dist/rejected.txt" 2>/dev/null \
                || { echo "$host $label: $line" >> "$dist/rejected.txt"; log "not used: $host $label ($line)"; }
        else
            pending=1
        fi
    done < "$dist/candidates.txt"
    (( pending )) || { log "all candidates decided"; break; }
    sleep 120
done
