#!/bin/bash
# E2: mezcla de seis rutas de expertos en ck_100 de moe128g-ns5-frases-compuerta (#296/#317).
# Idempotente: el onstart de la instancia lo relanza si se reinicia y sigue donde iba. No sube nada.
set -uo pipefail
exec >> /root/job.log 2>&1
echo "INICIO $(date -u +%FT%TZ)"
export DEBIAN_FRONTEND=noninteractive PYTHONUTF8=1 HF_HOME=/vol/hf HF_HUB_DISABLE_TELEMETRY=1
R=/root; V=$R/venv; EVAL=$R/parametro-golfo; C=$R/rutas; W=/vol/rutas; O=$W/eval
EVAL_REF=fdea74b2f32362f1c3244c7dcdab7341cc44031b
mkdir -p $W /vol/hf
if [ ! -f $R/ENTORNO_OK ]; then
  apt-get update -qq && apt-get install -y -qq python3.12-venv python3-dev git build-essential >/dev/null || { echo FALLO_APT; exit 1; }
  rm -rf $C $EVAL; mkdir -p $C && tar -xzf $R/code.tgz -C $C || { echo FALLO_TGZ; exit 1; }
  git clone -q https://github.com/cervanteslabs/parametro-golfo.git $EVAL && git -C $EVAL checkout -q $EVAL_REF || { echo FALLO_GIT_EVAL; exit 1; }
  python3 -m venv $V && . $V/bin/activate && pip install -q --upgrade pip
  pip install -q torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132 || { echo FALLO_TORCH; exit 1; }
  pip install -q transformers==4.57.6 'lm_eval[hf]==0.4.13' datasets==4.4.2 pyarrow==27.0.0 'safetensors>=0.4.5' \
    huggingface_hub==0.36.2 'accelerate>=1.2.0' numpy==2.3.5 || { echo FALLO_PIP; exit 1; }
  pip freeze > $R/pip_freeze.txt; nvidia-smi > $R/nvidia_smi.txt
  touch $R/ENTORNO_OK
fi
. $V/bin/activate
cd $C || { echo FALLO_C; exit 1; }
python -c "import torch;print('TORCH',torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))"
# 1) Empaquetar ck_100 (SHA-256 de los ficheros publicados) y comprobaciones con filas 0 y 1 de entreno.
if [ ! -f $W/COMPROBADO_OK ]; then
  WORK=$W python -u job_rutas.py > $W/job_rutas.log 2>&1 && touch $W/COMPROBADO_OK \
    || { echo "FALLO_JOB $(tail -5 $W/job_rutas.log | tr '\n' ' ')"; exit 1; }
fi
echo "COMPROBADO_OK $(tr -d '\n' < $W/comprobaciones.json | cut -c1-600)"
M=$W/run/ck_100
# 2) PR #149 con tokens aleatorios (futuro, lote y logsumexp).
[ -f $W/pr149_ck100.json ] || python /root/pr149.py $M $W/pr149_ck100.json > $W/pr149.log 2>&1
echo "PR149 $(tr -d '\n' < $W/pr149_ck100.json 2>/dev/null | cut -c1-300)"
grep -q '"ok": true' $W/pr149_ck100.json || { echo "FALLO_PR149"; exit 1; }
# 3) Examen oficial, una sola vez: lm-eval 0.4.13, FP32, prefix_token_id=1, lote 2 (como la #296).
dst=$O/ck_100
if [ ! -f $dst/BPB.txt ]; then
  rm -rf $dst; mkdir -p $dst
  ( cd $EVAL && python -m lm_eval --model hf \
      --model_args pretrained=$M,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
      --tasks spanislm_bpb_heldout --include_path $EVAL/evals/bpb_heldout/tasks \
      --batch_size 2 --output_path $dst > $dst/lm_eval.log 2>&1 ) || { echo "EVAL_FALLO $(tail -3 $dst/lm_eval.log | tr '\n' ' ')"; exit 1; }
  res=$(find $dst -name 'results_*.json' | head -1)
  ( cd $EVAL && python evals/bpb_heldout/tools/bpb_ponderado.py "$res" ) > $dst/BPB.tmp 2>&1 && mv $dst/BPB.tmp $dst/BPB.txt \
    || { echo "BPB_FALLO"; exit 1; }
fi
echo "EVAL_OK ck_100 $(tr '\n' ' ' < $dst/BPB.txt) $(date -u +%FT%TZ)"
( cd $M && sha256sum config.json modeling_w7ngj.py > $W/sha256_ck100.txt )
echo "FIN $(date -u +%FT%TZ)"
touch $R/TERMINADO
