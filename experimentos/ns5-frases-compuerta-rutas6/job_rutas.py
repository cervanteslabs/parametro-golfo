"""ns5-frases-compuerta-rutas6: mezcla de seis rutas de expertos en ck_100 sobre moe128g-ns5-frases-compuerta (#296/#317).

Deriva de experimentos/ns5-compuerta-rutas/job.py de VictorUceda (PR #304, Apache-2.0): mismo parche de dos líneas
en _route_moe y mismo bloque final que mezcla pasadas completas en probabilidad. Cambios respecto a ese fichero:
- La red, el código y la configuración son los de ck_100 de neorichi/minigolfo-moe128g-ns5-frases-compuerta-s101
  (revisión e730d98d), es decir, nuestra compuerta reajustada (#296) en lugar de la heredada (#295).
- La receta es la mezcla «todas@0.5» del piloto publicado de la PR #304 (registro.txt): 0,5 · ruta normal (top-6)
  + 0,1 · cada una de las cinco rutas alternativas (6.º por 7.º; 6.º por 7.º si el margen < 0,5; top-7; top-8; top-5).
  En los dos paneles de entreno del piloto fue la mejor mezcla: −0,493 mBPB (IC95 [−0,572; −0,408] y [−0,574; −0,414]),
  frente a −0,406/−0,411 de la de tres rutas. Se fija aquí antes de puntuar; el examen se ejecuta una sola vez.
- No sube nada desde la máquina alquilada (las subidas se hacen desde el Mac) y no reconstruye los otros cortes.

Uso: WORK=/vol/rutas python -u job_rutas.py [--solo-empaquetar]
"""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

T0 = time.time()
W = Path(os.environ.get("WORK", "/vol/rutas"))
DATA = ("rubenfb23/parametro-golfo-train", "afaac338583a34e7437504a26f2bfb12f7424285")
RED = ("neorichi/minigolfo-moe128g-ns5-frases-compuerta-s101", "e730d98d034d2b80fa916c9af15153c9bb2427c3")
SHA = {
    "model.safetensors": "7d30c5b58a41259c00b7356a118dab0a16c998e8c7b921357336d00d0868f0f0",
    "config.json": "bde4916e668376e493ba51c4c26e70b856a14388a77082f58090956e75ae6e11",
    "modeling_w7ngj.py": "e9587927b7825229ec83d5e7165a6e3eb6353332ae065e963d60cc4e84ecf174",
    "tokenizer.json": "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55",
}
L1 = "        k = self.moe_topk\n"
L2 = "        _, top_idx = sel_scores.topk(k, dim=-1)  # [N, K]\n"
ADDON = '''

# =====================================================================================================================
# Mezcla de rutas de expertos (de ns5-compuerta-rutas, VictorUceda, PR #304; aquí con las seis rutas de su piloto).
# Sin parámetros nuevos. Salida = 0,5 · ruta normal + 0,1 · cada ruta alternativa, en probabilidad:
#   (None, inf): 6.º experto sustituido por el 7.º;  (None, 0.5): lo mismo solo si el margen 6.º-7.º < 0,5;
#   (7, None): 7 expertos;  (8, None): 8 expertos;  (5, None): 5 expertos (pesos renormalizados en cada ruta).
# Cada ruta es una pasada completa (red, memoria de n-gramas, frases, compuerta y pares BPE).
# =====================================================================================================================
_RUTA = {"k": None, "tau": None}
_RUTAS_EXTRA = ((None, float("inf")), (None, 0.5), (7, None), (8, None), (5, None))
_PESO_NORMAL = 0.5


def _RUTA_PICK(sel, k):
    v, idx = sel.topk(k + 1, dim=-1)
    top = idx[:, :k]
    if _RUTA["tau"] is None:
        return top
    cambia = (v[:, k - 1] - v[:, k]) < _RUTA["tau"]
    top = top.clone()
    top[:, k - 1] = torch.where(cambia, idx[:, k], top[:, k - 1])
    return top


_forward_una_ruta = Gen27W7NGJForCausalLM.forward


def _forward_mezcla(self, input_ids, labels=None, **_):
    if self.training or not getattr(self.config, "mezcla_rutas", True):
        return _forward_una_ruta(self, input_ids, labels)
    p = _forward_una_ruta(self, input_ids).logits.exp() * _PESO_NORMAL
    try:
        for k, tau in _RUTAS_EXTRA:
            _RUTA.update(k=k, tau=tau)
            p = p + _forward_una_ruta(self, input_ids).logits.exp() * ((1.0 - _PESO_NORMAL) / len(_RUTAS_EXTRA))
    finally:
        _RUTA.update(k=None, tau=None)
    lp = p.clamp_min(1e-35).log()
    lp = lp - lp.logsumexp(dim=-1, keepdim=True)
    loss = None
    if labels is not None:
        loss = F.nll_loss(lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
    return CausalLMOutput(loss=loss, logits=lp)


Gen27W7NGJForCausalLM.forward = _forward_mezcla
'''
RECETA = ("0,5 ruta normal (top-6) + 0,1 por cada alternativa: 6.º por 7.º; 6.º por 7.º con margen < 0,5; "
          "7 expertos; 8 expertos; 5 expertos (piloto «todas@0.5» de la PR #304)")


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def get(src, name, kind="model"):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(src[0], name, revision=src[1], repo_type=kind,
                                local_dir=W / "dl" / src[0].split("/")[1]))


def filas(n):
    """Las n primeras filas del dataset oficial (solo para una comprobación; se declaran)."""
    import numpy as np
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(get(DATA, "data/train-00000-of-00004.parquet", "dataset"))
    t = next(pf.iter_batches(batch_size=n, columns=["tokens"]))
    return np.asarray(t.to_pydict()["tokens"], dtype=np.int64)[:n]


def pack():
    out = W / "run" / "ck_100"
    if (out / "EMPAQUETADO_OK").exists():
        return out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    files = {n: get(RED, f"ck_100/{n}") for n in ("model.safetensors", "config.json", "modeling_w7ngj.py",
                                                   "tokenizer.json", "tokenizer_config.json")}
    for n, want in SHA.items():
        got = sha(files[n])
        assert got == want, (n, got)
    txt = files["modeling_w7ngj.py"].read_text(encoding="utf-8")
    assert txt.count(L1) == 1 and txt.count(L2) == 1, (txt.count(L1), txt.count(L2))
    txt = txt.replace(L1, '        k = _RUTA["k"] or self.moe_topk\n').replace(
        L2, "        top_idx = _RUTA_PICK(sel_scores, k)\n")
    (out / "modeling_w7ngj.py").write_text(txt.rstrip("\n") + "\n" + ADDON, encoding="utf-8")
    cfg = json.loads(files["config.json"].read_text(encoding="utf-8"))
    cfg["mezcla_rutas"] = True
    cfg["mezcla_rutas_receta"] = RECETA
    cfg["origen_red_compuerta"] = {"repo": RED[0], "revision": RED[1], "sha256_pesos": SHA["model.safetensors"],
                                   "sha256_config": SHA["config.json"], "sha256_codigo": SHA["modeling_w7ngj.py"]}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(files["model.safetensors"], out / "model.safetensors")
    shutil.copyfile(files["tokenizer.json"], out / "tokenizer.json")
    shutil.copyfile(files["tokenizer_config.json"], out / "tokenizer_config.json")
    (out / "EMPAQUETADO_OK").write_text("ok\n")
    log("empaquetado", json.dumps({n: sha(out / n) for n in ("config.json", "modeling_w7ngj.py")}))
    return out


def check(out, x_train):
    """Carga estricta; normalización y causalidad con tokens aleatorios; mezcla ≠ una ruta; nll en filas vistas."""
    import torch
    from transformers import AutoModelForCausalLM
    m, info = AutoModelForCausalLM.from_pretrained(str(out), local_files_only=True, trust_remote_code=True,
                                                   dtype=torch.float32, output_loading_info=True)
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert not info.get(k), (k, info.get(k))
    m = m.eval().cuda()
    g = torch.Generator().manual_seed(0)
    x = torch.randint(5, 16384, (1, 1000), generator=g)
    x[0, 0] = 1
    y = x.clone()
    y[0, 600:] = torch.randint(5, 16384, (400,), generator=g)
    res = {}
    with torch.no_grad():
        t0 = time.time()
        a = m(input_ids=x.cuda()).logits.double()
        res["segundos_primera"] = round(time.time() - t0)
        t0 = time.time()
        b = m(input_ids=y.cuda()).logits.double()
        res["segundos_mezcla"] = round(time.time() - t0, 2)
        res.update(
            forma=list(a.shape), finito=bool(torch.isfinite(a).all()),
            suma1=(a.exp().sum(-1) - 1).abs().max().item(),
            causal=(a[:, :600].exp() - b[:, :600].exp()).abs().max().item(),
            despues=(a[:, 600:].exp() - b[:, 600:].exp()).abs().max().item(),
        )
        del a, b
        for row in x_train:
            ids = torch.from_numpy(row[None, :1000]).cuda()
            tgt = torch.from_numpy(row[None, 1:1001]).cuda()
            lp = m(input_ids=ids).logits
            res.setdefault("nll_mezcla", []).append(-lp.gather(-1, tgt[..., None]).mean().item())
            m.config.mezcla_rutas = False
            una = m(input_ids=ids).logits
            m.config.mezcla_rutas = True
            res.setdefault("nll_una_ruta", []).append(-una.gather(-1, tgt[..., None]).mean().item())
            res["dif_mezcla"] = max(res.get("dif_mezcla", 0.0), (lp.exp() - una.exp()).abs().max().item())
            res["suma1_fila"] = max(res.get("suma1_fila", 0.0), (lp.double().exp().sum(-1) - 1).abs().max().item())
    res["vram_max_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    log("comprobaciones", json.dumps(res))
    ok = (res["forma"] == [1, 1000, 16384] and res["finito"] and 1e-6 < res["dif_mezcla"] < 1.0
          and res["suma1"] < 1e-4 and res["suma1_fila"] < 1e-4 and res["causal"] < 1e-5 and res["despues"] > 1e-3)
    res["ok"] = bool(ok)
    return res


def main():
    W.mkdir(parents=True, exist_ok=True)
    out = pack()
    if "--solo-empaquetar" in sys.argv:
        return
    dst = W / "comprobaciones.json"
    if not dst.exists():
        res = check(out, filas(2))
        dst.write_text(json.dumps(res, indent=2) + "\n")
        assert res["ok"], res
    log("LISTO", out)


if __name__ == "__main__":
    main()
