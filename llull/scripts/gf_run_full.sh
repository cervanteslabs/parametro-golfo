#!/usr/bin/env bash
# Full run under the 500k-row rule. Usage: TAG=x OV='{}' GPU=1 [SEED=101 CODE=ours2 EXTRA=...] bash gf_run_full.sh
set -euo pipefail
W=/workspace; CODE="${CODE:-ours2}"
TAG=$TAG; OV="${OV:-{\}}"; GPU=$GPU; SEED="${SEED:-101}"; EXTRA="${EXTRA:-}"
RUN=$W/runs/$TAG
exec > >(tee -a $W/logs/$TAG.log) 2>&1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
. $W/.venv/bin/activate
echo "FULL $TAG code=$CODE gpu=$GPU seed=$SEED ov=$OV extra=$EXTRA start=$(date -u +%FT%T)"
cd $W/$CODE/experimentos/machado
python train_gen27.py --preset machado --out $RUN --cache-dir $W/cache --seed $SEED \
  --max-rows 1888000 --unique-rows 500000 --batch 128 --micro 64 --cuts 10,25,50,75,100 --save-branch-pct 75 \
  --eval-proxy --global-rw-norm --smooth-ramp --cfg-override "$OV" $EXTRA
cd $W/pg
python evals/bpb_heldout/tools/evaluar_ejecucion.py $RUN --salida $W/eval_$TAG \
  --model-args-extra trust_remote_code=True,dtype=float32 --batch-size 16 --device cuda:0
cat $W/eval_$TAG/tabla_bpb.md
echo "=== FULL_DONE $TAG end=$(date -u +%FT%T)"
