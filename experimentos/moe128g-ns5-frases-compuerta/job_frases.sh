#!/bin/bash
# Receta de la PR #284 (frases, pares BPE y compuerta; CalvoSeko, Apache-2.0) sobre nuestra red:
# moe128g-ns5-memoria-conjunta (#286) en ck_010..ck_075 y su ck_100 interpolado (#287).
# Idempotente: el onstart de la instancia lo relanza si se reinicia y sigue donde iba.
set -uo pipefail
exec >> /root/job.log 2>&1
echo "INICIO $(date -u +%FT%TZ)"
export DEBIAN_FRONTEND=noninteractive PYTHONUTF8=1 HF_HOME=/vol/hf HF_HUB_DISABLE_TELEMETRY=1
R=/root; V=$R/venv; EVAL=$R/parametro-golfo; FR=$R/fr; W=/vol/fr; M=$W/modelos; F=$W/fits; O=$W/eval
EVAL_REF=fdea74b2f32362f1c3244c7dcdab7341cc44031b
mkdir -p $W /vol/hf
if [ ! -f $R/ENTORNO_OK ]; then
  apt-get update -qq && apt-get install -y -qq python3.12-venv python3-dev git build-essential >/dev/null || { echo FALLO_APT; exit 1; }
  rm -rf $FR $EVAL; mkdir -p $FR && tar -xzf $R/code.tgz -C $FR || { echo FALLO_TGZ; exit 1; }
  git clone -q https://github.com/cervanteslabs/parametro-golfo.git $EVAL && git -C $EVAL checkout -q $EVAL_REF || { echo FALLO_GIT_EVAL; exit 1; }
  python3 -m venv $V && . $V/bin/activate && pip install -q --upgrade pip
  pip install -q torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132 || { echo FALLO_TORCH; exit 1; }
  pip install -q transformers==4.57.6 'lm_eval[hf]==0.4.13' datasets==4.4.2 pyarrow==27.0.0 'safetensors>=0.4.5' \
    huggingface_hub==0.36.2 'accelerate>=1.2.0' numpy==2.3.5 || { echo FALLO_PIP; exit 1; }
  pip freeze > $R/pip_freeze.txt; nvidia-smi > $R/nvidia_smi.txt
  touch $R/ENTORNO_OK
fi
. $V/bin/activate
cd $FR || { echo FALLO_FR; exit 1; }
python -c "import torch;print('TORCH',torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))"
# 1) Exportaciones de dos ficheros: nuestra red (primer fichero, del repo público) y el índice de frases,
#    reconstruido en GPU desde la primera partición oficial. rebuild.py exige que el índice dé el SHA-256 de la #284.
if [ ! -f $W/REBUILD_OK ]; then
  python kit/rebuild.py --cut all --out $M > $W/rebuild.log 2>&1 && touch $W/REBUILD_OK \
    || { echo "FALLO_REBUILD $(tail -5 $W/rebuild.log | tr '\n' ' ')"; exit 1; }
fi
echo "REBUILD_OK $(grep -c Verified $W/rebuild.log) cortes $(date -u +%FT%TZ)"
# 2) Compuerta: fit_gate.py de la #284 sobre nuestros ck_025 y ck_050 congelados (semilla 101,
#    filas 191.232–192.255 y 382.464–383.487, en orden). Luego se fija en ck_050, ck_075 y ck_100.
if [ ! -f $W/FIT_OK ]; then
  rm -rf $F
  python fit_gate.py --kit kit --models $M --out $F > $W/fit.log 2>&1 && touch $W/FIT_OK \
    || { echo "FALLO_FIT $(tail -5 $W/fit.log | tr '\n' ' ')"; exit 1; }
fi
echo "FIT_OK $(grep 'EMA max abs' $W/fit.log | tr '\n' ' ') $(date -u +%FT%TZ)"
if [ ! -f $W/COMPUERTA_OK ]; then
  python fijar_compuerta.py kit $F $M > $W/fijar.log 2>&1 \
    && python -c "
from pathlib import Path
from verify_release import check_package, check_model, check_fits
check_package(Path('kit'))
for c in ('ck_010','ck_025','ck_050','ck_075','ck_100'): check_model(Path('kit'), c, Path('$M'))
check_fits(Path('kit'), Path('$F'))
print('KIT_Y_MODELOS_OK')" >> $W/fijar.log 2>&1 && touch $W/COMPUERTA_OK \
    || { echo "FALLO_COMPUERTA $(tail -5 $W/fijar.log | tr '\n' ' ')"; exit 1; }
fi
echo "COMPUERTA_OK $(tr '\n' ' ' < $W/fijar.log | cut -c1-400)"
# 3) Examen oficial: lm-eval 0.4.13, FP32, prefix_token_id=1, lote 2 (como la #284). ck_100 primero.
for c in ck_100 ck_075 ck_050 ck_025 ck_010; do
  dst=$O/$c
  [ -f $dst/BPB.txt ] && { echo "EVAL_YA $c $(tr '\n' ' ' < $dst/BPB.txt)"; continue; }
  rm -rf $dst; mkdir -p $dst
  ( cd $EVAL && python -m lm_eval --model hf \
      --model_args pretrained=$M/$c,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
      --tasks spanislm_bpb_heldout --include_path $EVAL/evals/bpb_heldout/tasks \
      --batch_size 2 --output_path $dst > $dst/lm_eval.log 2>&1 ) || { echo "EVAL_FALLO $c $(tail -3 $dst/lm_eval.log | tr '\n' ' ')"; exit 1; }
  res=$(find $dst -name 'results_*.json' | head -1)
  ( cd $EVAL && python evals/bpb_heldout/tools/bpb_ponderado.py "$res" ) > $dst/BPB.tmp 2>&1 && mv $dst/BPB.tmp $dst/BPB.txt \
    || { echo "BPB_FALLO $c"; exit 1; }
  echo "EVAL_OK $c $(tr '\n' ' ' < $dst/BPB.txt) $(date -u +%FT%TZ)"
done
# 4) Comprobaciones en ck_100: PR #149 con tokens aleatorios y causalidad/normalización en filas de entreno (nunca el examen).
[ -f $W/pr149_ck100.json ] || python /root/pr149.py $M/ck_100 $W/pr149_ck100.json > $W/pr149.log 2>&1
echo "PR149 $(tr -d '\n' < $W/pr149_ck100.json 2>/dev/null | cut -c1-300)"
[ -f $W/comprueba_ck100.json ] || python comprueba_frases.py $M/ck_100 $W/comprueba_ck100.json > $W/comprueba.log 2>&1
echo "COMPRUEBA $(tr -d '\n' < $W/comprueba_ck100.json 2>/dev/null | cut -c1-400)"
( cd $M && sha256sum */config.json > $W/sha256_configs.txt )
echo "FIN $(date -u +%FT%TZ)"
touch $R/TERMINADO
