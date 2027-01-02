#!/usr/bin/env bash
# Examen oficial (lm-eval 0.4.13, BPB heldout v1.2, FP32, prefijo 1, ventana 1000) de un paquete local, sin red
# (HF_HUB_OFFLINE=1: el shard ya está en la caché, como en el nodo). Uso: bash examinar.sh PAQUETE NOMBRE [LOTE]
set -euo pipefail
cd /root/gu_joint
PAQ=$1; NOM=$2; LOTE=${3:-4}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p /data/eval
rm -rf /data/eval/$NOM
( /usr/bin/time -v venv/bin/lm_eval --model hf \
    --model_args "pretrained=$PAQ,prefix_token_id=1,max_length=1000,trust_remote_code=True,dtype=float32" \
    --tasks spanislm_bpb_heldout --include_path bpb_heldout/tasks \
    --batch_size $LOTE --output_path /data/eval/$NOM --seed 0,1234,1234,1234 ) > /data/eval/$NOM.log 2>&1
venv/bin/python bpb_heldout/tools/bpb_ponderado.py /data/eval/$NOM | tail -4 | tee /data/eval/$NOM.bpb
echo "FIN examen $NOM"
