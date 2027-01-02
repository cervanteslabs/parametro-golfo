#!/usr/bin/env bash
# Evaluate each checkpoint of one run as soon as it lands (same GPU). No upload, no deletion.
# Usage: bash gf_ck_eval.sh RUN TAG GPU
set -uo pipefail
RUN=$1; TAG=$2; GPU=$3; W=/workspace
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
. $W/.venv/bin/activate
for c in 010 025 050 075 100; do
  ck=$RUN/ck_$c
  while :; do
    if [ -f $ck/tokenizer_config.json ] && [ -f $ck/model.safetensors ]; then
      s1=$(stat -c %s $ck/model.safetensors); sleep 60; s2=$(stat -c %s $ck/model.safetensors); [ "$s1" = "$s2" ] && break
    else sleep 30; fi
    [ -f $W/logs/$TAG.dead ] && { echo "EVAL $TAG stop: run died"; exit 1; }
  done
  ( cd $W/pg && python evals/bpb_heldout/tools/evaluar_ejecucion.py $RUN --salida $W/eval_${TAG}_ck$c --cortes ck_$c \
      --model-args-extra trust_remote_code=True,dtype=float32 --batch-size 16 --device cuda:0 ) > $W/logs/eval_${TAG}_ck$c.log 2>&1
  echo "EVAL $TAG ck_$c rc=$? $(grep ck_$c $W/eval_${TAG}_ck$c/tabla_bpb.md 2>/dev/null | cut -d"|" -f2-8) $(date -u +%T)"
done
echo "=== EVAL_DONE $TAG $(date -u +%T)"
