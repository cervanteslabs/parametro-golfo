#!/usr/bin/env bash
# Per-checkpoint pipeline for one llull seed: as each ck_XXX lands, evaluate it (same GPU), upload it to HF, verify, then drop local weights (disk is 75 GB).
# Usage: bash gf_ck_pipeline.sh RUN TAG REPO GPU SEED OV
set -uo pipefail
RUN=$1; TAG=$2; REPO=$3; GPU=$4; SEED=$5; OV=$6; W=/workspace
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
. $W/.venv/bin/activate
for c in 010 025 050 075 100; do
  ck=$RUN/ck_$c
  while :; do
    if [ -f $ck/tokenizer_config.json ] && [ -f $ck/model.safetensors ]; then
      s1=$(stat -c %s $ck/model.safetensors); sleep 60; s2=$(stat -c %s $ck/model.safetensors)
      [ "$s1" = "$s2" ] && break
    else sleep 30; fi
  done
  echo "PIPE $TAG ck_$c ready $(date -u +%T)"
  ( cd $W/pg && python evals/bpb_heldout/tools/evaluar_ejecucion.py $RUN --salida $W/eval_${TAG}_ck$c --cortes ck_$c \
      --model-args-extra trust_remote_code=True,dtype=float32 --batch-size 16 --device cuda:0 ) > $W/logs/eval_${TAG}_ck$c.log 2>&1
  echo "PIPE $TAG ck_$c eval rc=$? $(grep ck_$c $W/eval_${TAG}_ck$c/tabla_bpb.md 2>/dev/null | cut -d"|" -f2-8)"
  while [ ! -f /root/llull_upload_ok ]; do sleep 30; done  # upload only once the final config is chosen
  for try in 1 2 3; do
    python /root/gf_hf_ck.py $ck $REPO ck_$c $SEED && ok=1 && break || { ok=0; sleep 60; }
  done
  if [ "$ok" = 1 ]; then rm -f $ck/model.safetensors; echo "PIPE $TAG ck_$c uploaded+verified, local weights removed $(date -u +%T)"
  else echo "PIPE $TAG ck_$c UPLOAD FAILED, weights kept"; fi
done
python /root/gf_hf_readme.py $RUN $REPO $TAG "$OV" $SEED
echo "=== PIPE_DONE $TAG $(date -u +%T)"
