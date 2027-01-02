#!/usr/bin/env bash
# Full Minigolfo run on machado-eco code (3 exact passes over rows 0..499999), per-checkpoint eval in parallel.
# Usage: TAG=v2_x OV={...} GPU=0 SEED=101 ROWS=750000 BATCH=64 MICRO=32 bash gf_run_v2b.sh
set -uo pipefail
W=/workspace; SEED="${SEED:-101}"; OV="${OV:-{\}}"; RUN=$W/runs/$TAG
exec > >(tee -a $W/logs/$TAG.log) 2>&1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU GF_NO_RESUME=1
. $W/.venv/bin/activate
echo "V2RUN $TAG gpu=$GPU seed=$SEED code=${CODE:-eco} extra=${EXTRA:-} rows=${ROWS:-1500000} batch=${BATCH:-100} ov=$OV start=$(date -u +%FT%T)"
touch /root/gf_claim_$GPU
nohup bash /root/gf_ck_eval.sh $RUN $TAG $GPU > $W/logs/evalpipe_$TAG.log 2>&1 &
EP=$!
if [[ "${CODE:-eco}" == a4* ]]; then
  cd $W/$CODE/experimentos/alberti-v4
  python train_w7.py --preset ${PRESET:-alberti_v4_b} --out $RUN --cache-dir $W/cache --seed $SEED \
    --max-rows ${ROWS:-765000} --wrap-rows 500000 --batch ${BATCH:-64} --micro ${MICRO:-32} --cuts 10,25,50,75,100 \
    --eval-proxy ${EXTRA:-} || touch $W/logs/$TAG.dead
else
cd $W/${CODE:-eco}/experimentos/machado-eco
python train_gen27.py --preset machado_eco --out $RUN --cache-dir $W/cache --seed $SEED \
  --max-rows ${ROWS:-1500000} --batch ${BATCH:-100} --micro ${MICRO:-50} --cuts 10,25,50,75,100 --wrap-rows 500000 \
  --global-rw-norm --eval-proxy --smooth-ramp ${EXTRA:-} --cfg-override "$OV" || touch $W/logs/$TAG.dead
fi
echo "=== V2_TRAIN_END $TAG rc=$? $(date -u +%T)"
wait $EP
rm -f /root/gf_claim_$GPU
echo "=== V2_DONE $TAG $(date -u +%T)"
