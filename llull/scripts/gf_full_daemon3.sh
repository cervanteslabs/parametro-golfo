#!/usr/bin/env bash
# Keeps all 4 GPUs busy with full Minigolfo runs. Queue lines: TAG|OV_JSON|ROWS|BATCH|MICRO|CODE|EXTRA
# A GPU is free when it has no /root/gf_claim_N and uses < 3 GB. Launched runs go to tmux windows of session golfo.
Q=/root/gf_full_queue.txt; D=/root/gf_full_done.txt; L=/workspace/logs/gf_full_daemon.log
touch $Q $D
while :; do
  for g in 0 1 2 3; do
    [ -f /root/gf_claim_$g ] && continue
    hm=$(date -u +%H%M); if [ "$hm" -ge 0115 ] && [ "$hm" -lt 1200 ]; then echo "$(date -u +%T) gpu $g free after 01:15 UTC cutoff: no new full run" >> $L; continue; fi
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g | tr -d ' ')
    [ "${used:-99999}" -lt 3000 ] || continue
    line=$(grep -v -x -F -f $D $Q | grep -v '^#' | grep . | head -1)
    if [ -z "$line" ]; then line=$(grep -v -x -F -f $D /root/gf_full_fallback.txt 2>/dev/null | grep -v '^#' | grep . | head -1); [ -n "$line" ] && echo "$(date -u +%T) main queue empty -> FALLBACK" >> $L; fi
    if [ -z "$line" ]; then echo "$(date -u +%T) gpu $g free, queue EMPTY" >> $L; continue; fi
    echo "$line" >> $D
    IFS="|" read -r TAG OV ROWS BATCH MICRO CODE EXTRA <<< "$line"; SEED=${TAG##*_s}
    touch /root/gf_claim_$g
    tmux new-window -d -t golfo -n "${TAG:0:12}" "TAG=$TAG OV='$OV' GPU=$g SEED=$SEED ROWS=$ROWS BATCH=$BATCH MICRO=$MICRO CODE=$CODE EXTRA='$EXTRA' bash /root/gf_run_v2c.sh"
    echo "$(date -u +%T) launch $TAG on gpu $g" >> $L
    sleep 20
  done
  sleep 60
done
