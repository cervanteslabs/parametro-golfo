# Piloto de frases32 sobre ck_050 de picaro-v8 (= V6 al 50 %), SOLO con filas de entreno (nunca el examen).
# ck_050 ha visto las filas [0, 379.200) (50 % de 758.400); el índice de frases se construye con ese mismo prefijo y se
# consulta en las 80 filas [380.096, 380.176), que ni el modelo ni el índice han visto. Una sola pasada por fila.
# Regla prerregistrada (preregistro_e3.md): seguir si la mejor variante da Δ <= -0,25 mBPB con el IC95 por encima < 0;
# 1.024 huecos solo si mejora a 96 en al menos 0,05 mBPB.
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frases32 as f32  # noqa: E402

CK, SALIDA = Path(sys.argv[1]), Path(sys.argv[2])
Q0, NQ, N_IDX = 380_096, 80, 379_200
HUECOS = (96, 1024)
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda"

# Fichero de entreno fijado (revisión y SHA-256), el mismo que usa _rebuild_index.
from huggingface_hub import hf_hub_download, try_to_load_from_cache  # noqa: E402

fn = "data/train-00000-of-00004.parquet"
cached = try_to_load_from_cache(f32.DATA, fn, revision=f32.DREV, repo_type="dataset")
if not isinstance(cached, str):
    cached = hf_hub_download(f32.DATA, fn, revision=f32.DREV, repo_type="dataset", token=False)
f32.require(Path(cached), "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766")
pfile = pq.ParquetFile(cached)
rg = pfile.read_row_group(Q0 // 10_000, columns=["tokens", "lang"])
off = Q0 % 10_000
filas = rg.column("tokens").combine_chunks().values.to_numpy().reshape(-1, 1001)[off:off + NQ].astype(np.int64)
lenguas = rg.column("lang").to_pylist()[off:off + NQ]
log("filas de consulta", Q0, Q0 + NQ - 1, dict(zip(*np.unique(lenguas, return_counts=True))))

# Bytes por token (BPE a nivel de byte del tokenizador oficial); los especiales cuentan 0.
vocab = json.loads((CK / "tokenizer.json").read_text(encoding="utf-8"))
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
cs = bs[:]
n = 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n)
        n += 1
u2b = {chr(c): b for b, c in zip(bs, cs)}
nb = np.zeros(len(vocab["model"]["vocab"]), dtype=np.int64)
especiales = {t["id"] for t in vocab.get("added_tokens", [])}
for s, i in vocab["model"]["vocab"].items():
    nb[i] = 0 if i in especiales else sum(1 for ch in s if ch in u2b)

from transformers import AutoModelForCausalLM  # noqa: E402

model = AutoModelForCausalLM.from_pretrained(str(CK), trust_remote_code=True, torch_dtype=torch.float32).to(dev).eval()
log("modelo", type(model).__name__)

indice = f32._rebuild_index(N_IDX, CK / "tokenizer.json")
huella_piloto = f32._index_digest(indice)
indice.pop("invalid_bpe")
indice = {k: v.to(dev) for k, v in indice.items()}
log("índice", N_IDX, "filas; huella", huella_piloto[:16])

# FLOPs de la pasada del modelo, medidos con FlopCounterMode en la primera fila (como cuenta picaro-v8).
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

nll = {"base": [], **{h: [] for h in HUECOS}}
cobertura = {h: [] for h in HUECOS}
flops_fila = flops_frases = None
with torch.no_grad():
    for r in range(NQ):
        ids = torch.from_numpy(filas[r, :1000]).to(dev)[None]
        y = torch.from_numpy(filas[r, 1:1001]).to(dev)
        if r == 0:
            try:
                with FlopCounterMode(display=False) as fc:
                    lp = model(ids).logits.float()
                flops_fila = int(fc.get_total_flops())
            except Exception as e:  # sin contador: cota analítica 2·N_act·T + atención causal, anotada como tal
                log("FlopCounterMode falló:", repr(e)[:200])
                lp = model(ids).logits.float()
                flops_fila = int(2 * 68_012_375 * 1000 + 4 * 18 * 384 * 1000 * 1001 // 2)
        else:
            lp = model(ids).logits.float()
        lp = lp - lp.logsumexp(-1, keepdim=True)
        nll["base"].append((-lp[0].gather(1, y[:, None])[:, 0]).double().cpu().numpy())
        for h in HUECOS:
            if r == 0:
                try:
                    with FlopCounterMode(display=False) as fc:
                        lp2 = f32.frases32_mezcla(ids, lp, indice, slots=h, depth=32)
                    flops_frases = (flops_frases or 0) + int(fc.get_total_flops())
                except Exception as e:
                    log("FlopCounterMode falló en frases:", repr(e)[:200])
                    lp2 = f32.frases32_mezcla(ids, lp, indice, slots=h, depth=32)
                    flops_frases = (flops_frases or 0) + 4 * 1000 * 1000  # las dos matrices T×T de _change
            else:
                lp2 = f32.frases32_mezcla(ids, lp, indice, slots=h, depth=32)
            nll[h].append((-lp2[0].gather(1, y[:, None])[:, 0]).double().cpu().numpy())
            cnt = f32.lookup(ids, indice["corpus"], indice["offset"], indice["position"], slots=h, depth=32)[1]
            cobertura[h].append(float((cnt > 0).float().mean()))
        if r % 10 == 0:
            log("fila", r)

bytes_fila = np.array([nb[filas[r, 1:1001]].sum() for r in range(NQ)], dtype=np.float64)
base = np.array([x.sum() for x in nll["base"]])
rng = np.random.default_rng(0)
B = rng.integers(0, NQ, size=(10_000, NQ))
res = {
    "ck": str(CK), "filas": [Q0, Q0 + NQ], "indice_filas": [0, N_IDX], "huella_indice_piloto": huella_piloto,
    "tokens": int(NQ * 1000), "bytes": int(bytes_fila.sum()),
    "bpb_base": float(base.sum() / math.log(2) / bytes_fila.sum()),
    "flops_pasada_modelo_por_fila": flops_fila, "flops_frases_por_fila_ambas_variantes": flops_frases,
    "flops_piloto": int(NQ * (flops_fila + (flops_frases or 0))),
}
for h in HUECOS:
    d = np.array([x.sum() for x in nll[h]]) - base
    delta = 1000 * d.sum() / math.log(2) / bytes_fila.sum()
    boot = 1000 * d[B].sum(1) / math.log(2) / bytes_fila[B].sum(1)
    por = {}
    for lg in sorted(set(lenguas)):
        m = np.array([x == lg for x in lenguas])
        por[lg] = [int(m.sum()), round(float(1000 * d[m].sum() / math.log(2) / bytes_fila[m].sum()), 4)]
    res[f"huecos_{h}"] = {"delta_mbpb": round(float(delta), 4), "ic95": [round(float(np.percentile(boot, 2.5)), 4),
                          round(float(np.percentile(boot, 97.5)), 4)], "cobertura": round(float(np.mean(cobertura[h])), 4),
                          "por_lengua": por}
d96, d1k = res["huecos_96"]["delta_mbpb"], res["huecos_1024"]["delta_mbpb"]
h = 1024 if d1k <= d96 - 0.05 else 96
sigue = res[f"huecos_{h}"]["delta_mbpb"] <= -0.25 and res[f"huecos_{h}"]["ic95"][1] < 0
res["decision"] = {"huecos": h, "sigue": bool(sigue)}
SALIDA.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("PILOTO", json.dumps(res, ensure_ascii=False), flush=True)
