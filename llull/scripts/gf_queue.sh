#!/usr/bin/env bash
# Job queue: each line of /root/gf_queue.txt = TAG|OV_JSON|EXTRA_ARGS. Picks a GPU with no compute process.
# Allowed GPUs (nvidia-smi index, PCI order) in ALLOW, e.g. ALLOW="0 3".
set -uo pipefail
Q=/root/gf_queue.txt; DONE=/root/gf_queue.done; ALLOW="${ALLOW:-0 3}"
touch $DONE
free_gpu() {
  for g in $ALLOW; do
    bus=$(nvidia-smi -i $g --query-gpu=pci.bus_id --format=csv,noheader)
    used=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    n=$(nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader | grep -ci "$bus")
    [ "$n" -eq 0 ] && [ "$used" -lt 2000 ] && [ ! -e /root/gf_claim_$g ] && { echo $g; return; }
  done
}
while true; do
  job=$(grep -v -x -F -f $DONE $Q | grep -v '^#' | grep -v '^$' | head -1)
  [ -z "$job" ] && { echo "queue empty $(date -u +%T)"; sleep 120; continue; }
  g=$(free_gpu)
  [ -z "$g" ] && { sleep 60; continue; }
  echo "$job" >> $DONE
  TAG=$(echo "$job" | cut -d'|' -f1); OV=$(echo "$job" | cut -d'|' -f2); EX=$(echo "$job" | cut -d'|' -f3); CD=$(echo "$job" | cut -d"|" -f4); [ -z "$CD" ] && CD=ours2
  touch /root/gf_claim_$g
  echo "$(date -u +%T) launch $TAG on gpu $g"
  ( TAG=$TAG OV="$OV" EXTRA="$EX" CODE=$CD GPU=$g bash /root/gf_run_trial.sh > /dev/null 2>&1; rm -f /root/gf_claim_$g ) &
  sleep 30
done
