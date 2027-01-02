#!/usr/bin/env bash
# llull full Minigolfo run on l1 (alberti-v3 code + our patches), official eval, then upload to HF (approved by Grigory 2026-12-30).
# Usage: OV='{...}' GPU=0 SEED=101 CUTS=10,25,50,75,100 bash gf_run_llull.sh
set -euo pipefail
W=/workspace; CODE=l1; SEED="${SEED:-101}"; GPU=$GPU; OV="${OV:-{\}}"; CUTS="${CUTS:-10,25,50,75,100}"; MICRO="${MICRO:-25}"
TAG="${TAG:-llull_s$SEED}"; RUN=$W/runs/$TAG; REPO="Greg3001/minigolfo-llull-s$SEED"
exec > >(tee -a $W/logs/$TAG.log) 2>&1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU GF_NO_RESUME=1
. $W/.venv/bin/activate
echo "LLULL $TAG gpu=$GPU seed=$SEED ov=$OV cuts=$CUTS start=$(date -u +%FT%T)"
nohup bash /root/gf_ck_pipeline.sh $RUN $TAG $REPO $GPU $SEED "$OV" > $W/logs/pipe_$TAG.log 2>&1 &
PIPE=$!
cd $W/$CODE/experimentos/alberti-v3
python train_gen27.py --preset alberti_v3 --out $RUN --cache-dir $W/cache --seed $SEED \
  --max-rows 500000 --batch 50 --micro $MICRO --cuts $CUTS \
  --global-rw-norm --smooth-ramp --cfg-override "$OV"
echo "=== LLULL_TRAIN_DONE $TAG $(date -u +%T)"
wait $PIPE
echo "=== LLULL_DONE $TAG end=$(date -u +%FT%T)"
