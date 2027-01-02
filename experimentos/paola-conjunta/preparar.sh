#!/usr/bin/env bash
# Máquina de ajuste y examen en Verda: entorno (torch 2.16 cu132 + lm-eval 0.4.13), shard oficial en la caché de HF
# (el paquete lo lee de ahí al verificar su prefijo) y enlazado en datos/hf para el ajuste.
set -euo pipefail
cd /root/gu_joint
mkdir -p /data datos/hf/data
if [ ! -x venv/bin/python ]; then
  apt-get -qq update && apt-get -qq install -y python3-venv python3-pip >/dev/null || true
  python3 -m venv venv
  venv/bin/pip -q install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
  venv/bin/pip -q install transformers==4.57.6 datasets==3.6.0 pyarrow==27.0.0 safetensors==0.8.0 accelerate \
    huggingface_hub numpy "lm_eval[hf]==0.4.13"
fi
venv/bin/python - <<'EOF'
import hashlib, os
from huggingface_hub import hf_hub_download
p = hf_hub_download("rubenfb23/parametro-golfo-train", "data/train-00000-of-00004.parquet", repo_type="dataset",
                    revision="afaac338583a34e7437504a26f2bfb12f7424285", token=False)
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
assert h == "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766", h
dst = "datos/hf/data/train-00000-of-00004.parquet"
if not os.path.exists(dst):
    os.symlink(os.path.realpath(p), dst)
print("shard OK", flush=True)
EOF
venv/bin/python -c "import torch, lm_eval; print(torch.__version__, torch.cuda.get_device_name(0), lm_eval.__version__, flush=True)"
echo "FIN preparar"
