#!/bin/bash
# E3 sobre picaro-v8 (Mindcraft/picaro-v8@ae0d9b43): piloto de frases32 en ck_050 con filas de entreno y, según la regla
# prerregistrada (preregistro_e3.md), un examen por configuración: x0 = V8 tal cual (debe dar 0,936021), e3, e3_1p,
# x1 = V8 de una pasada, y ck_010..ck_075 de V8 tal cual. Nada se sube desde aquí.
# Idempotente: si la instancia se reinicia, el onstart lo relanza y se salta lo ya hecho.
set -uo pipefail
source /root/job.env
exec >> /root/job.log 2>&1
echo "INICIO $(date -u +%FT%TZ) $NAME"
export DEBIAN_FRONTEND=noninteractive PYTHONUTF8=1 HF_HUB_DISABLE_TELEMETRY=1
R=/root; V=$R/venv; EVAL=$R/parametro-golfo; C=$R/code; W=/vol
EVAL_REF=fdea74b2f32362f1c3244c7dcdab7341cc44031b
mkdir -p $W/eval $W/var $W/mod
export HF_HOME=$W/hf
if [ ! -f $R/ENTORNO_OK ]; then
  apt-get update -qq && apt-get install -y -qq python3.12-venv python3-dev git build-essential >/dev/null || { echo FALLO_APT; exit 1; }
  rm -rf $C $EVAL; mkdir -p $C && tar -xzf $R/code.tgz -C $C || { echo FALLO_TGZ; exit 1; }
  git clone -q https://github.com/cervanteslabs/parametro-golfo.git $EVAL && git -C $EVAL checkout -q $EVAL_REF || { echo FALLO_GIT_EVAL; exit 1; }
  python3 -m venv $V && . $V/bin/activate && pip install -q --upgrade pip
  pip install -q torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132 || { echo FALLO_TORCH; exit 1; }
  pip install -q transformers==4.57.6 'lm_eval[hf]==0.4.13' datasets==4.4.2 'pyarrow>=17.0.0' 'safetensors>=0.4.5' \
    'huggingface_hub>=0.28.0' 'accelerate>=1.2.0' 'numpy>=1.26.0' || { echo FALLO_PIP; exit 1; }
  pip freeze > $R/pip_freeze.txt; nvidia-smi > $R/nvidia_smi.txt; free -g > $R/free.txt
  touch $R/ENTORNO_OK
fi
. $V/bin/activate
python -c "import torch;print('TORCH',torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))"

# 1) Descarga de V8 y del fichero de entreno, con SHA-256.
if [ ! -f $W/DESCARGA_OK ]; then
  python $C/descarga_v8.py $W/v8 > $W/descarga.log 2>&1 && touch $W/DESCARGA_OK \
    || { echo "FALLO_DESCARGA $(tail -3 $W/descarga.log | tr '\n' ' ' | cut -c1-400)"; exit 1; }
fi
echo "DESCARGA_OK $(grep -c ' ok$' $W/descarga.log) safetensors ok $(date -u +%FT%TZ)"

# 2) Piloto en ck_050 (filas de entreno [380.096, 380.176), índice [0, 379.200)).
if [ ! -f $W/piloto.json ]; then
  python $C/piloto_v8frases.py $W/v8/ck_050 $W/piloto.json > $W/piloto.log 2>&1 \
    || { echo "FALLO_PILOTO $(tail -6 $W/piloto.log | tr '\n' ' ' | cut -c1-700)"; exit 1; }
fi
echo "PILOTO_OK $(python -c "import json;d=json.load(open('$W/piloto.json'));print(json.dumps({k:d[k] for k in ('bpb_base','huecos_96','huecos_1024','decision','flops_piloto')}))")"
SIGUE=$(python -c "import json;print(int(json.load(open('$W/piloto.json'))['decision']['sigue']))")
H=$(python -c "import json;print(json.load(open('$W/piloto.json'))['decision']['huecos'])")
[ "$SIGUE" = 1 ] || H=0
echo "DECISION sigue=$SIGUE huecos=$H"

# 3) Variantes (enlaces a los shards de V8; solo cambian config.json y modeling_picaro_v8.py).
python $C/empaqueta_e3.py $W/v8/ck_100 $W/var/e3/ck_100 --inner6 1 --huecos $H || { echo FALLO_EMPAQUETA; exit 1; }
[ "$SIGUE" = 1 ] && { python $C/empaqueta_e3.py $W/v8/ck_100 $W/var/e3_1p/ck_100 --inner6 0 --huecos $H --una-pasada || { echo FALLO_EMPAQUETA; exit 1; }; }
python $C/empaqueta_e3.py $W/v8/ck_100 $W/var/x1/ck_100 --una-pasada --sin-parche || { echo FALLO_EMPAQUETA; exit 1; }
python $C/empaqueta_e3.py $W/v8/ck_100 $W/var/apagado/ck_100 --inner6 0 --huecos 0 || { echo FALLO_EMPAQUETA; exit 1; }

# 4) Identidad: el parche apagado da exactamente la salida de V8 (2 filas del tramo de calibración de V8).
# Criterio: no más diferencia que la de V8 contra sí mismo (dos ejecuciones), que no es 0 por las sumas atómicas.
if [ ! -f $W/identidad.txt ]; then
  { [ -f $W/id_v8.pt ] || HF_MODULES_CACHE=$W/mod/id_v8 python $C/identidad_e3.py $W/v8/ck_100 $W/id_v8.pt; } >> $W/identidad.log 2>&1 \
  && { [ -f $W/id_v8_bis.pt ] || HF_MODULES_CACHE=$W/mod/id_v8 python $C/identidad_e3.py $W/v8/ck_100 $W/id_v8_bis.pt; } >> $W/identidad.log 2>&1 \
  && { [ -f $W/id_apagado.pt ] || HF_MODULES_CACHE=$W/mod/id_apagado python $C/identidad_e3.py $W/var/apagado/ck_100 $W/id_apagado.pt; } >> $W/identidad.log 2>&1 \
  && python $C/compara_identidad.py $W/id_v8.pt $W/id_v8_bis.pt $W/id_apagado.pt > $W/identidad.tmp 2>&1 && mv $W/identidad.tmp $W/identidad.txt \
  || { echo "FALLO_IDENTIDAD $(tail -3 $W/identidad.log | tr '\n' ' ' | cut -c1-300) $(cat $W/identidad.tmp 2>/dev/null | cut -c1-400)"; exit 1; }
fi
echo "IDENTIDAD_OK $(cat $W/identidad.txt)"

# 5) PR #149 (causalidad, independencia del lote, normalización) sobre E3, con tokens aleatorios.
if [ ! -f $W/pr149_e3.json ]; then
  HF_MODULES_CACHE=$W/mod/pr149 python /root/pr149.py $W/var/e3/ck_100 $W/pr149_e3.json > $W/pr149_e3.log 2>&1
fi
# Criterio (cambiado a las 10:40 UTC, antes de cualquier examen; ver preregistro_e3.md): el futuro se compara con V8
# en la misma prueba, porque V8 sin tocar ya da ~1e-5 por el reparto de tokens por experto; lote y logsumexp, igual.
if [ ! -f $W/pr149_v8.json ]; then
  HF_MODULES_CACHE=$W/mod/x0 python /root/pr149.py $W/v8/ck_100 $W/pr149_v8.json > $W/pr149_v8.log 2>&1
fi
python $C/compara_pr149.py $W/pr149_e3.json $W/pr149_v8.json > $W/pr149_criterio.json 2>&1 \
  || { echo "FALLO_PR149 $(tail -3 $W/pr149_e3.log | tr '\n' ' ' | cut -c1-200) $(cut -c1-500 $W/pr149_criterio.json)"; exit 1; }
echo "PR149_OK $(cut -c1-700 $W/pr149_criterio.json)"

# 6) Un examen por configuración. Oficial: lm-eval 0.4.13, FP32, prefix_token_id=1, ventana 1000.
examen() {  # $1 = nombre, $2 = directorio del corte
  local dst=$W/eval/$1
  [ -f $dst/BPB.txt ] && return 0
  rm -rf $dst; mkdir -p $dst
  local b
  for b in $EVAL_BATCH 1; do
    ( cd $EVAL && HF_MODULES_CACHE=$W/mod/$1 python -m lm_eval --model hf \
        --model_args pretrained=$2,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
        --tasks spanislm_bpb_heldout --include_path $EVAL/evals/bpb_heldout/tasks \
        --batch_size $b --output_path $dst > $dst/lm_eval.log 2>&1 ) && break
    echo "EXAMEN_REINTENTO $1 batch=$b $(grep -m1 -E 'Error|error' $dst/lm_eval.log | cut -c1-200)"
    rm -rf $dst/*/ 2>/dev/null
    [ $b = 1 ] && { echo "EXAMEN_FALLO $1"; return 1; }
  done
  local res; res=$(find $dst -name 'results_*.json' | head -1)
  ( cd $EVAL && python evals/bpb_heldout/tools/bpb_ponderado.py "$res" ) > $dst/BPB.tmp 2>&1 && mv $dst/BPB.tmp $dst/BPB.txt \
    && echo "EXAMEN_OK $1 $(tr '\n' ' ' < $dst/BPB.txt | cut -c1-300) $(date -u +%FT%TZ)"
}
examen x0 $W/v8/ck_100
examen e3 $W/var/e3/ck_100
[ "$SIGUE" = 1 ] && examen e3_1p $W/var/e3_1p/ck_100
examen x1 $W/var/x1/ck_100
for c in ck_010 ck_025 ck_050 ck_075; do examen $c $W/v8/$c; done
( cd $W/var/e3/ck_100 && sha256sum config.json modeling_picaro_v8.py > $W/sha256_e3_ck100.txt )
echo "FIN $(date -u +%FT%TZ)"
touch $R/TERMINADO
