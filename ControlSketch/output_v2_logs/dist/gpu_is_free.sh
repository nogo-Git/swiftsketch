#!/usr/bin/env bash
# gpu_is_free.sh UUID: exit 0 when this host's GPU UUID has no compute process and < 1 GiB used.
# (Queries every GPU: nvidia-smi -i <UUID> fails on hosts with a broken GPU.)
row=$(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits 2>/dev/null | grep "^$1, ") || exit 1
used=${row##*, }
[[ "$used" =~ ^[0-9]+$ ]] || exit 1
apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$1")
(( used < 1024 && apps == 0 ))
