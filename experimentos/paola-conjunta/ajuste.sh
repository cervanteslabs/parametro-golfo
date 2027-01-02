#!/usr/bin/env bash
# Ajuste posterior de Iker (--ng-joint, interpolación 0,2 con ck_075, rutas6) sobre el entreno A, paquetes de los
# 5 cortes y montaje de la receta final de ck_100 (mezcla 0,05 con ck_075 + penalización de <bos>/<eos>).
set -euo pipefail
cd /root/gu_joint
export PYTHONPATH=/root/gu_joint/experimentos/gu PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
P=experimentos/gu/pg_posthoc
if [ ! -f /data/post1/posthoc_audit.json ]; then
  rm -rf /data/post1
  venv/bin/python $P/fit_posthoc_v9.py --device cuda --source /data/run1 --output /data/post1 \
    --shard datos/hf/data/train-00000-of-00004.parquet --cache /data/cache-posthoc \
    --interp-ck075-weight 0.2 --rutas rutas6 --table-device auto --ng-joint
fi
for C in ck_100 ck_075 ck_050 ck_025 ck_010; do
  [ -f /data/publico/$C/model.safetensors ] || { rm -rf /data/publico/$C; venv/bin/python $P/release.py /data/post1/$C /data/publico/$C; }
done
rm -rf /data/final/ck_100
venv/bin/python verda_post/montar_final.py /data/publico/ck_100 /data/publico/ck_075 /data/final/ck_100 verda_post/neorichi
echo "FIN ajuste"
