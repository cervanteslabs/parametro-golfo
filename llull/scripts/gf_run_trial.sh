#!/usr/bin/env bash
# One trial on our code. Usage: TAG=x OV='{"k":v}' GPU=0 [SEED=101 ROWS=377600 EXTRA="--lang-alpha 0.7"] bash run_trial.sh
set -euo pipefail
W=/workspace; CODE="${CODE:-ours2}"
TAG=$TAG; OV="${OV:-{\}}"; GPU=$GPU; SEED="${SEED:-101}"; ROWS="${ROWS:-377600}"; EXTRA="${EXTRA:-}"
CUTS="${CUTS:-100}"; BRANCH="${BRANCH:-0}"
RUN=$W/runs/$TAG
exec > >(tee -a $W/logs/$TAG.log) 2>&1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU GF_NO_RESUME=1
. $W/.venv/bin/activate
echo "TRIAL $TAG code=$CODE gpu=$GPU seed=$SEED rows=$ROWS ov=$OV extra=$EXTRA start=$(date -u +%FT%T)"
cd $W/$CODE/experimentos/machado
python train_gen27.py --preset machado --out $RUN --cache-dir $W/cache --seed $SEED \
  --max-rows $ROWS --batch 128 --micro 64 --cuts $CUTS --save-branch-pct $BRANCH \
  --eval-proxy --global-rw-norm --smooth-ramp --cfg-override "$OV" $EXTRA
cd $W/pg
CORTES=""; [ "$CUTS" = 100 ] && CORTES="--cortes ck_100"
python evals/bpb_heldout/tools/evaluar_ejecucion.py $RUN --salida $W/eval_$TAG $CORTES \
  --model-args-extra trust_remote_code=True,dtype=float32 --batch-size 16 --device cuda:0
cat $W/eval_$TAG/tabla_bpb.md
UQ=$(echo "$EXTRA" | grep -o -- "--unique-rows [0-9]*" | cut -d" " -f2); [ -z "$UQ" ] && UQ=$ROWS
# memorization gap on CPU in background (seen vs reserved rows), then drop weights; GPU is released now
( CUDA_VISIBLE_DEVICES= nice -n 19 $W/.venv/bin/python -I /root/cpu/gap_check.py $RUN --unique-rows $UQ --n 96 --threads 6 --cuts ck_100 > $W/logs/gap_$TAG.json 2>&1;
  find $RUN -name "*.safetensors" -delete; rm -rf $RUN/branch_* ) &
disown
echo "=== TRIAL_DONE $TAG end=$(date -u +%FT%T)"
