#!/bin/bash
# E5-A sobre Marea F (FranJAndreo/iberia-marea-rutas-foco-plus-f-s102@b435358c): 6 rutas «todas@0,5» en ck_100.
# Sigue preregistro_e5a.md: parche y variantes, medida de FLOPs (parada si C > 8,1e13), identidad, verify_hf.py,
# PR #149, x0 (el ck_100 publicado tal cual) y un único examen de e5a. Nada se sube desde aquí.
# Idempotente: si la instancia se reinicia, el onstart lo relanza y se salta lo ya hecho.
set -uo pipefail
source /root/job.env
exec >> /root/job.log 2>&1
echo "INICIO $(date -u +%FT%TZ) $NAME"
export DEBIAN_FRONTEND=noninteractive PYTHONUTF8=1 HF_HUB_DISABLE_TELEMETRY=1
R=/root; V=$R/venv; EVAL=$R/parametro-golfo; C=$R/code; W=${W:-/root/w}
EVAL_REF=fdea74b2f32362f1c3244c7dcdab7341cc44031b
mkdir -p $W/eval $W/var $W/mod
export HF_HOME=$W/hf
if [ ! -f $R/ENTORNO_OK ]; then
  apt-get update -qq && apt-get install -y -qq python3.12-venv python3-dev git build-essential >/dev/null || { echo FALLO_APT; exit 1; }
  rm -rf $C $EVAL; mkdir -p $C && tar -xzf $R/code.tgz -C $C || { echo FALLO_TGZ; exit 1; }
  git clone -q https://github.com/cervanteslabs/parametro-golfo.git $EVAL && git -C $EVAL checkout -q $EVAL_REF || { echo FALLO_GIT_EVAL; exit 1; }
  python3 -m venv $V && . $V/bin/activate && pip install -q --upgrade pip
  pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 || { echo FALLO_TORCH; exit 1; }
  pip install -q transformers==4.57.6 'lm_eval[hf]==0.4.13' datasets==4.4.2 'safetensors>=0.4.5' \
    'huggingface_hub>=0.28.0' 'accelerate>=1.2.0' 'numpy>=1.26.0' || { echo FALLO_PIP; exit 1; }
  pip freeze > $R/pip_freeze.txt; nvidia-smi > $R/nvidia_smi.txt; free -g > $R/free.txt
  touch $R/ENTORNO_OK
fi
. $V/bin/activate
python -c "import torch;print('TORCH',torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))"

# 1) Descarga de ck_100 con tamaños y SHA-256.
if [ ! -f $W/DESCARGA_OK ]; then
  python $C/descarga_marea.py $W/base ck_100 > $W/descarga.log 2>&1 && touch $W/DESCARGA_OK \
    || { echo "FALLO_DESCARGA $(tail -3 $W/descarga.log | tr '\n' ' ' | cut -c1-400)"; exit 1; }
fi
echo "DESCARGA_OK $(grep -c ' ok$' $W/descarga.log) ficheros ok $(date -u +%FT%TZ)"

# 2) Parche y variantes (enlaces a los shards; solo cambian config.json y modeling_marea.py).
python $C/e5_rutas.py $W/base/ck_100/modeling_marea.py $W/mod_e5/modeling_marea.py || { echo FALLO_PARCHE; exit 1; }
python $C/empaqueta_e5a.py $W/base/ck_100 $W/var/e5a/ck_100 $W/mod_e5/modeling_marea.py --rutas || { echo FALLO_EMPAQUETA; exit 1; }
python $C/empaqueta_e5a.py $W/base/ck_100 $W/var/apagado/ck_100 $W/mod_e5/modeling_marea.py || { echo FALLO_EMPAQUETA; exit 1; }
( cd $W/var/e5a/ck_100 && sha256sum config.json modeling_marea.py > $W/sha256_e5a_ck100.txt )
echo "VARIANTES_OK $(tr '\n' ' ' < $W/sha256_e5a_ck100.txt | cut -c1-200)"

# 3) Medida de FLOPs primero: proyecta C con las filas de todas las comprobaciones y para si pasa de 8,1e13.
if [ ! -f $W/cuentas.json ]; then
  [ -f $W/flops_publicado.json ] || HF_MODULES_CACHE=$W/mod/fl_pub python $C/flops_e5a.py $W/base/ck_100 $W/flops_publicado.json > $W/flops.log 2>&1
  [ -f $W/flops_e5a.json ] || HF_MODULES_CACHE=$W/mod/fl_e5a python $C/flops_e5a.py $W/var/e5a/ck_100 $W/flops_e5a.json >> $W/flops.log 2>&1
  python $C/cuentas_e5a.py $W/flops_publicado.json $W/flops_e5a.json > $W/cuentas.tmp 2>&1 && mv $W/cuentas.tmp $W/cuentas.json \
    || { echo "FALLO_CUENTAS $(tail -3 $W/flops.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-500 $W/cuentas.tmp 2>/dev/null)"; exit 1; }
fi
echo "CUENTAS_OK $(cut -c1-600 $W/cuentas.json)"

# 4) Identidad: el parche apagado da la salida publicada (0,0 exacto, o el criterio del prerregistro).
if [ ! -f $W/identidad.txt ]; then
  { [ -f $W/id_pub.pt ] || HF_MODULES_CACHE=$W/mod/id_pub python $C/identidad_e5a.py $W/base/ck_100 $W/id_pub.pt; } >> $W/identidad.log 2>&1 \
  && { [ -f $W/id_pub_bis.pt ] || HF_MODULES_CACHE=$W/mod/id_pub python $C/identidad_e5a.py $W/base/ck_100 $W/id_pub_bis.pt; } >> $W/identidad.log 2>&1 \
  && { [ -f $W/id_apagado.pt ] || HF_MODULES_CACHE=$W/mod/id_apagado python $C/identidad_e5a.py $W/var/apagado/ck_100 $W/id_apagado.pt; } >> $W/identidad.log 2>&1 \
  && python $C/compara_identidad_e5a.py $W/id_pub.pt $W/id_pub_bis.pt $W/id_apagado.pt > $W/identidad.tmp 2>&1 && mv $W/identidad.tmp $W/identidad.txt \
  || { echo "FALLO_IDENTIDAD $(tail -3 $W/identidad.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-400 $W/identidad.tmp 2>/dev/null)"; exit 1; }
fi
echo "IDENTIDAD_OK $(cat $W/identidad.txt)"

# 5) verify_hf.py de la #325 sobre e5a (sintético 4×128, sin --tokens), desde la raíz del clon oficial.
if [ ! -f $W/verify_e5a.json ]; then
  ( cd $EVAL && HF_MODULES_CACHE=$W/mod/verify python $C/verify_hf.py $W/var/e5a/ck_100 $W/verify_e5a.json \
      --model-code $W/mod_e5/modeling_marea.py > $W/verify.log 2>&1 ) \
    || { echo "FALLO_VERIFY $(tail -4 $W/verify.log | tr '\n' ' ' | cut -c1-500)"; rm -f $W/verify_e5a.json; exit 1; }
fi
echo "VERIFY_OK $(python -c "import json;d=json.load(open('$W/verify_e5a.json'));s=d['synthetic'];print({k:s[k] for k in s if k.endswith('diff') or k.endswith('err')})")"

# 6) PR #149 sobre e5a y sobre el publicado, en la misma prueba.
[ -f $W/pr149_e5a.json ] || HF_MODULES_CACHE=$W/mod/pr149_e5a python $C/pr149.py $W/var/e5a/ck_100 $W/pr149_e5a.json > $W/pr149.log 2>&1
[ -f $W/pr149_pub.json ] || HF_MODULES_CACHE=$W/mod/pr149_pub python $C/pr149.py $W/base/ck_100 $W/pr149_pub.json >> $W/pr149.log 2>&1
python $C/compara_pr149_e5a.py $W/pr149_e5a.json $W/pr149_pub.json > $W/pr149_criterio.json 2>&1 \
  || { echo "FALLO_PR149 $(tail -3 $W/pr149.log | tr '\n' ' ' | cut -c1-300) $(cut -c1-500 $W/pr149_criterio.json)"; exit 1; }
echo "PR149_OK $(cut -c1-600 $W/pr149_criterio.json)"

# 7) Exámenes: x0 y después e5a. Oficial: lm-eval 0.4.13, FP32, prefix_token_id=1, ventana 1000, lote 1.
examen() {  # $1 = nombre, $2 = directorio del corte
  local dst=$W/eval/$1
  [ -f $dst/BPB.txt ] && return 0
  rm -rf $dst; mkdir -p $dst
  ( cd $EVAL && HF_MODULES_CACHE=$W/mod/ex_$1 python -m lm_eval --model hf \
      --model_args pretrained=$2,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
      --tasks spanislm_bpb_heldout --include_path $EVAL/evals/bpb_heldout/tasks \
      --batch_size 1 --output_path $dst > $dst/lm_eval.log 2>&1 ) \
    || { echo "EXAMEN_FALLO $1 $(grep -m1 -E 'Error|error' $dst/lm_eval.log | cut -c1-200)"; return 1; }
  local res; res=$(find $dst -name 'results_*.json' | head -1)
  ( cd $EVAL && python evals/bpb_heldout/tools/bpb_ponderado.py "$res" ) > $dst/BPB.tmp 2>&1 && mv $dst/BPB.tmp $dst/BPB.txt \
    && echo "EXAMEN_OK $1 $(date -u +%FT%TZ)"
}
examen x0 $W/base/ck_100 || exit 1
X0=$(python -c "import json,glob;r=json.load(open(glob.glob('$W/eval/x0/**/results_*.json',recursive=True)[0]))['results'];b={l:r[f'spanislm_bpb_{l}']['bits_per_byte,none'] for l in ('es','ca','gl','eu')};print(repr(0.4*b['es']+0.2*(b['ca']+b['gl']+b['eu'])))")
python -c "import sys;sys.exit(0 if abs($X0-0.9340051761)<=1e-5 else 1)" \
  || { echo "X0_FUERA_DE_TOLERANCIA $X0 (se para: prerregistro, corregir el entorno y repetir x0 una vez)"; exit 1; }
echo "X0_EN_TOLERANCIA $X0"
examen e5a $W/var/e5a/ck_100 || exit 1
echo "FIN $(date -u +%FT%TZ)"
touch $R/TERMINADO
