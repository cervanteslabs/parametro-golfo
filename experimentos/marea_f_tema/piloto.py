"""Compara el lector en el prefijo de desarrollo sin usar el examen para elegirlo."""
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
import zlib
from pathlib import Path
from construir import (SRC, PREFIJOS, ORIGEN, MOD, corpus, descargar, sha, montar, json_disco)

T0 = time.monotonic()
W = Path(os.environ.get("DIRECTORIO_TEMA", "/w")).resolve()
REPO = "b45d95879006522b8662e36d9284fd56b4f3bf5f"
HARNESS = "8c73b5dbd733e6421554ec93541971fd6f033f63f70f976be1054d328c0c22e8"
TOOLS = Path("evals/bpb_heldout/tools")
N = 384
PESOS = {"es": .4, "ca": .2, "gl": .2, "eu": .2}
REFERENCIA = 0.9340051760801457


def log(*args):
    print(f"[{time.monotonic()-T0:6.1f}s]", *args, flush=True)


def exportar(nombre, path):
    """Solo JSON de métricas, sin muestras de texto ni credenciales."""
    data = path.read_bytes()
    blob = base64.b64encode(zlib.compress(data, 9)).decode()
    for i in range(0, len(blob), 900):
        print("METRICA", nombre, sha(path), i // 900, blob[i:i+900], flush=True)


def preparar_arnes(tar_bytes, dst):
    h = hashlib.sha256()
    archivos = {}
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        for member in tar:
            f = member.name.partition("/")[2]
            if member.isfile() and f.startswith(("evals/bpb_heldout/", "tokenizer/spanislm-16k-baseline/")):
                if f in archivos or ".." in Path(f).parts:
                    raise ValueError(f)
                archivos[f] = tar.extractfile(member).read()
    for f, data in sorted(archivos.items()):
        h.update(f.encode() + b"\0" + hashlib.sha256(data).digest())
    if h.hexdigest() != HARNESS:
        raise ValueError(("evaluador distinto", len(archivos), h.hexdigest()))
    for f, data in archivos.items():
        (dst / f).parent.mkdir(parents=True, exist_ok=True)
        (dst / f).write_bytes(data)


def estimar(bits, numbytes, lang, fuente):
    """Diferencia de BPB e intervalo pareado por fila, estratificado por lengua y fuente."""
    import numpy as np
    rng = np.random.default_rng(20270101)
    def media(i):
        d = {l: float(bits[i & (lang == l)].sum()/numbytes[i & (lang == l)].sum()) for l in PESOS}
        d["total"] = sum(d[l]*w for l, w in PESOS.items())
        return d
    r = np.arange(len(bits))
    assert all((lang[:N//2] == l).any() and (lang[N//2:] == l).any() for l in PESOS)
    res = media(r >= 0)
    res["mitades"] = [media(i)["total"] for i in (r < N//2, r >= N//2)]
    boot = np.zeros(10000)
    for l,w in PESOS.items():
        g = []
        for f in np.unique(fuente):
            ii = np.flatnonzero((lang == l) & (fuente == f))
            if len(ii):
                g.append(rng.choice(ii, size=(len(boot), len(ii))))
        jj = np.concatenate(g, axis=1)
        boot += w * bits[jj].sum(1) / numbytes[jj].sum(1)
    res["ic95"] = np.quantile(boot, [.025, .975]).tolist()
    return res


def favorable(d):
    return d["ic95"][1] < 0 and max(d["mitades"]) < 0 and sum(d[k] < 0 for k in PESOS) >= 3


def cargar(path):
    import torch
    from transformers import AutoModelForCausalLM
    m, info = AutoModelForCausalLM.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=True,
        dtype=torch.float32, output_loading_info=True)
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert not info.get(k), (k, info[k][:4])
    return m.eval().cuda()


def piloto(x, lang, fuente):
    import numpy as np
    import torch
    from construir import indice
    from tema import IndiceTema, TemaMixin
    n = PREFIJOS["ck_050"]
    path = descargar("ck_050", W/"base")
    for f, h in ORIGEN.items():
        if f.startswith("ck_050/") and sha(path.parent/f) != h:
            raise ValueError(f"SHA256 erróneo de {f}")
    m = cargar(path)
    assert m.config.memory_rows == n
    log("INDICE_PREFIJO", n)
    cache = IndiceTema(*indice(x[:n]).values())

    class Diagnostico:
        def _indice(self):
            return cache
    lector = Diagnostico()
    tok = json.loads((path/"tokenizer.json").read_text())["model"]["vocab"]
    lens = np.array([len(s) if i > 1 else 0 for s,i in sorted(tok.items(), key=lambda p:p[1])])
    assert len(lens) == 16384
    panel = x[n:n+N]
    by = lens[panel[:, 1:]].sum(-1)
    assert (by > 0).all()
    log("INICIO_COMPARACION", n, n+N)
    datos = []
    with torch.inference_mode():
        for i,row in enumerate(panel):
            z = torch.tensor(row.astype(np.int64), device="cuda")
            t, y = z[:-1], z[1:, None]
            raw = m(input_ids=t[None]).logits[0].float()
            ajustada = TemaMixin._tematizar(lector, t, raw, True)
            top = raw.topk(96).indices[..., :32]
            assert torch.isfinite(ajustada).all()
            if i < 3:
                assert ajustada.logsumexp(-1).abs().max() < 1e-4
                cola = TemaMixin._tematizar(lector, t, raw, False)
                assert torch.equal(cola.gather(1, top), raw.gather(1, top))
                assert (cola.exp().gather(1,top).sum(1) - ajustada.exp().gather(1,top).sum(1)).abs().max() < 1e-5
                d = (ajustada - cola).gather(1, y).flatten()
                assert (d[~(top == y).any(1)].abs() < 1e-5).all()
            antes = raw.gather(1, y).flatten().double()
            despues = ajustada.gather(1, y).flatten().double()
            es_top = (top == y).any(1)
            cambio = (antes - despues) / np.log(2)
            datos.append([float(-antes.sum()/np.log(2)), float(cambio[es_top].sum()),
                          float(cambio[~es_top].sum())])
            if not (i+1) % 32:
                log("PROGRESO", i+1, N)
    vals = np.array(datos)
    assert np.isfinite(vals).all()
    def resumen(bits):
        return estimar(bits, by, lang[n:n+N], fuente[n:n+N])
    ref, head, tail = vals.T
    r = {"inicio": n, "fin": n+N, "n_por_idioma": {l: int((lang[n:n+N] == l).sum()) for l in PESOS},
         "base": resumen(ref), "cabeza": resumen(head), "cola": resumen(tail),
         "ambas": resumen(head+tail)}
    # La cola es la hipótesis principal. La cabeza se añade únicamente si
    # también pasa el criterio por sí sola y la combinación lo mantiene.
    r["usar_cabeza"] = bool(favorable(r["cabeza"]) and favorable(r["ambas"]))
    r["seguir"] = bool(favorable(r["cola"]))
    r["segundos_hasta_piloto"] = time.monotonic() - T0
    r["vram_piloto_bytes"] = int(torch.cuda.max_memory_allocated())
    json_disco(W/"piloto.json", r)
    exportar("piloto", W/"piloto.json")
    log("PILOTO", json.dumps(r))
    return r


def comprobar(model_path):
    import torch
    from tokenizers import Tokenizer
    m = cargar(model_path)
    assert m.config.tema_filas == m.config.memory_rows == 500000
    tok = Tokenizer.from_file(str(model_path/"tokenizer.json"))
    a = [1] + tok.encode(" ".join(f"Hoxe hai {i} libros, bihar {i+1}." for i in range(160))).ids
    b = [1] + tok.encode(" ".join(f"El dia {i} la pluja va continuar a casa." for i in range(160))).ids
    ids = torch.tensor([a[:1000], a[:600] + b[600:1000]], device="cuda")
    assert ids.shape == (2, 1000)
    with torch.inference_mode():
        out = m(ids).logits
        single = m(ids[:1]).logits
        tiny = m(ids[:1, :1]).logits
        corta = m(ids[:1, :451]).logits
        # La clase publicada hereda primero TemaMixin y después Marea F.
        padre = type(m).__bases__[1]
        ref = padre.forward(m, ids[:1]).logits
        top = ref.topk(96).indices[..., :32]
        def dif(x, y):
            return float((x-y).abs().max())
        stats = {"futuro": dif(out[0,:600], out[1,:600]),
                 "lote": dif(single[0], out[0]),
                 "prefijo": dif(single[:, :451], corta),
                 "normaliza": float(out.logsumexp(-1).abs().max()),
                 "masa32": dif(single.exp().gather(2,top).sum(2), ref.exp().gather(2,top).sum(2)),
                 "cambio": dif(single.exp(), ref.exp()),
                 "cambio_sufijo": dif(out[0,600:].exp(), out[1,600:].exp()),
                 "T1": list(tiny.shape), "vram_bytes_prueba": torch.cuda.max_memory_allocated(),
                 "parametros_red": sum(p.numel() for p in m.parameters()),
                 "elementos": sum(p.numel() for p in m.state_dict().values()),
                 "elementos_tema": sum(v.numel() for k,v in m.state_dict().items() if k.startswith("tema_"))}
        log("COMPROBACIONES", json.dumps(stats))
        assert torch.isfinite(out).all() and torch.isfinite(tiny).all()
        assert stats["T1"] == [1,1,16384] and min(stats["cambio"],stats["cambio_sufijo"]) > 1e-7
        assert max(stats[k] for k in ("futuro","lote","prefijo","normaliza","masa32")) < 1e-4
        json_disco(W/"controles.json", stats)
        exportar("controles", W/"controles.json")


def evaluar(repo, nombre):
    output = W / ("eval_" + nombre)
    log("INICIO", nombre)
    subprocess.run([sys.executable, repo / TOOLS / "evaluar_ejecucion.py", W / nombre,
                    "--salida", output, "--cortes", "ck_100", "--device", "cuda", "--batch-size", "1",
                    "--log-samples", "--model-args-extra", "dtype=float32,trust_remote_code=True"],
                   env={**os.environ, "HF_MODULES_CACHE": str(W / ("modules_" + nombre))},
                   cwd=repo, check=True)
    path, = (output / "ck_100").rglob("results_*.json")
    exportar(nombre, path)
    result = json.loads(path.read_text())
    langs = {l: result["results"][f"spanislm_bpb_{l}"]["bits_per_byte,none"] for l in ("es","ca","gl","eu")}
    langs["ponderado"] = .4 * langs["es"] + .2 * (langs["ca"] + langs["gl"] + langs["eu"])
    log("BPB", nombre, json.dumps(langs))
    return output / "ck_100", langs


def main():
    if not __debug__:
        raise RuntimeError("se requieren las comprobaciones")
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_PROGRESS_BARS="1", OMP_NUM_THREADS="4")
    log("INICIO_PILOTO", sha(Path(__file__)), sha(SRC/"tema.py"), sys.version)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lm_eval[hf]==0.4.13",
                    "transformers==4.57.6", "datasets<4.5", "safetensors", "pyarrow",
                    "huggingface_hub>=0.36,<1", "numpy"], check=True)
    repo = W / "repo"
    url = f"https://codeload.github.com/cervanteslabs/parametro-golfo/tar.gz/{REPO}"
    with urllib.request.urlopen(url, timeout=90) as r:
        preparar_arnes(r.read(), repo)
    for script in ("tokenizer/spanislm-16k-baseline/verify.py", TOOLS / "verify_bpb_heldout.py"):
        subprocess.run([sys.executable, repo / script], cwd=repo, check=True)
    import gc
    import torch
    log("GPU", torch.cuda.get_device_name(0))
    x, lang, fuente = corpus()
    r = piloto(x, lang, fuente)
    if not r["seguir"]:
        log("FIN_SIN_EXAMEN", "El efecto fuera de las 32 primeras no se confirmó.")
        return
    gc.collect()
    torch.cuda.empty_cache()
    log("DESCARGA_FINAL")
    orig = descargar("ck_100", W/"base")
    adapt = W/"modelo"/"ck_100"
    hashes = montar(orig, adapt, x, r["usar_cabeza"])
    del x
    gc.collect()
    json_disco(W/"huellas.json", hashes)
    exportar("huellas", W/"huellas.json")
    log("ARTEFACTOS", json.dumps(hashes))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run([sys.executable, __file__, "--comprobar", adapt], check=True)
    _, la = evaluar(repo, "modelo")
    log("FIN_EXAMEN", la["ponderado"], "delta_frente_326", la["ponderado"] - REFERENCIA)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--comprobar":
        comprobar(Path(sys.argv[2]))
    else:
        main()
