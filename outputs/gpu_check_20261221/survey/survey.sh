#!/bin/bash
# 読み取りのみの調査（12/21 GPU 入れ替え後）。~/gpu_survey_20261026/survey.sh の GPU 部分と同じ項目
export LANG=C LC_ALL=C
echo "### HOST $(hostname) $(date '+%F %T')"
echo "### GPU"; nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,uuid,pci.bus_id,driver_version,compute_cap --format=csv 2>&1
echo "### APPS"; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>&1 | while IFS=, read u p m; do p=$(echo $p); echo "$u,$p,$m,$(ps -o user= -p $p 2>/dev/null)"; done
echo "### SMI_HEAD"; nvidia-smi 2>&1 | sed -n 3p
echo "### CONDA"; ls -l /mnt/cggfs01disk/takei/miniconda3/envs/mysketch_env/bin/python 2>&1 | cut -c1-80
