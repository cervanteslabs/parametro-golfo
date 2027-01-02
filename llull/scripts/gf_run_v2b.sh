#!/usr/bin/env bash
# Full Minigolfo run on machado-eco code (3 exact passes over rows 0..499999), per-checkpoint eval in parallel.
# Usage: TAG=v2_x OV={...} GPU=0 SEED=101 ROWS=750000 BATCH=64 MICRO=32 bash gf_run_v2b.sh
set -uo pipefail
W=/workspace; SEED="${SEED:-101}"; OV="${OV:-{\}}"; RUN=$W/runs/$TAG
exec > >(tee -a $W/logs/$TAG.log) 2>&1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU GF_NO_RESUME=1
. $W/.venv/bin/activate
echo "V2RUN $TAG gpu=$GPU seed=$SEED rows=${ROWS:-1500000} batch=${BATCH:-100} ov=$OV start=$(date -u +%FT%T)"
touch /root/gf_claim_$GPU
nohup bash /root/gf_ck_eval.sh $RUN $TAG $GPU > $W/logs/evalpipe_$TAG.log 2>&1 &
cd $W/eco/experimentos/machado-eco
python train_gen27.py --preset machado_eco --out $RUN --cache-dir $W/cache --seed $SEED \
  --max-rows ${ROWS:-1500000} --batch ${BATCH:-100} --micro ${MICRO:-50} --cuts 10,25,50,75,100 --wrap-rows 500000 \
  --global-rw-norm --eval-proxy --smooth-ramp --cfg-override "$OV" || touch $W/logs/$TAG.dead
echo "=== V2_TRAIN_END $TAG rc=$? $(date -u +%T)"
wait
rm -f /root/gf_claim_$GPU
echo "=== V2_DONE $TAG $(date -u +%T)"
