#!/usr/bin/env bash
# Frees disk: for ablation runs (not submission candidates), delete a checkpoint's weights once its official eval exists.
# Usage: bash gf_disk_guard.sh TAG [TAG...]
while :; do
  for t in "$@"; do
    for c in 010 025 050 075 100; do
      w=/workspace/runs/$t/ck_$c/model.safetensors
      if [ -f $w ] && grep -q "ck_$c" /workspace/eval_${t}_ck$c/tabla_bpb.md 2>/dev/null; then
        rm -f $w; echo "$(date -u +%T) freed $t ck_$c"
      fi
    done
  done
  sleep 120
done
