"""Construye el índice del prefijo, sin acceso a los documentos de evaluación."""
import hashlib
import json
import os
from pathlib import Path
import shutil

SRC = Path(__file__).resolve().parent
BASE = "FranJAndreo/iberia-marea-rutas-foco-plus-f-s102"
REV = "b435358c420ada878e314948208da28d922bf8e0"
DATA = "rubenfb23/parametro-golfo-train"
DREV = "afaac338583a34e7437504a26f2bfb12f7424285"
ARCHIVO = "data/train-00000-of-00004.parquet"
PARQUET = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
ORIGEN = json.loads((SRC / "origen.json").read_text())
MOD = "modeling_marea.py"
INDEX = "model.safetensors.index.json"
PREFIJOS = {"ck_050": 371040, "ck_100": 500000}
V = 16384


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(1 << 24), b""):
            h.update(data)
    return h.hexdigest()


def corpus():
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    import numpy as np
    path = hf_hub_download(DATA, ARCHIVO, revision=DREV, repo_type="dataset", token=False)
    if sha(path) != PARQUET:
        raise ValueError("Corpus distinto del fijado")
    pf = pq.ParquetFile(path)
    if pf.metadata.num_rows != 500000:
        raise ValueError(pf.metadata.num_rows)
    x = np.empty((500000, 1001), dtype=np.uint16)
    lang, fuente = [], []
    for b in pf.iter_batches(batch_size=4000, columns=["tokens", "lang", "source"]):
        start = len(lang)
        data = b.column("tokens").flatten().to_numpy().reshape(b.num_rows, 1001)
        if data.max() >= V or data.min() < 0:
            raise ValueError("Token fuera del vocabulario")
        x[start:start+b.num_rows] = data
        lang.extend(b.column("lang").to_pylist())
        fuente.extend(b.column("source").to_pylist())
    if len(lang) != len(x):
        raise ValueError("Faltan filas")
    return x, np.array(lang), np.array(fuente)


def descargar(corte, root):
    from huggingface_hub import snapshot_download
    files = [f for f in ORIGEN if f.startswith(corte+"/")]
    snapshot_download(BASE, revision=REV, allow_patterns=files, token=False,
                      local_dir=root, max_workers=3)
    return root / corte


def indice(x):
    """Una clave por posición, ordenada en cada fila. No se guarda el texto ordenado."""
    import numpy as np
    n = len(x)
    if x.shape != (n, 1001) or not 32 <= n <= 500000 or x.max() >= V or x.min() < 0:
        raise ValueError(x.shape)
    pares = np.empty((n, 1001), dtype=np.int32)
    df = np.zeros(V, dtype=np.int32)
    freq = np.zeros(V, dtype=np.int64)
    bloques = []
    for i in range(0, n, 2048):
        a = x[i:i+2048].astype(np.int32)
        a[a <= 1] = 0
        p = pares[i:i+len(a)]
        np.left_shift(a, 14, out=p)
        p[:, :-1] |= a[:, 1:]
        p[a == 0] = 0
        p.sort(axis=1)
        words = p >> 14
        freq += np.bincount(words.ravel(), minlength=V)
        ini = np.flatnonzero(np.concatenate((
            np.ones((len(a), 1), dtype=bool), words[:, 1:] != words[:, :-1]), axis=1))
        v = words.ravel()[ini]
        count = np.diff(np.append(ini, words.size))
        keep = v > 1
        v = v[keep].astype(np.uint16)
        df += np.bincount(v, minlength=V).astype(np.int32)
        packed = (((i+ini[keep]//1001) << 4) | np.minimum(count[keep], 15)).astype(np.int32)
        bloques.append((v, packed))
    freq[:2] = 0
    df[df > n//12] = 0
    fin = np.r_[np.int32(0), df.cumsum(dtype=np.int32)]
    post = np.empty(int(fin[-1]), dtype=np.int32)
    terms = np.empty_like(post, dtype=np.uint16)
    j = 0
    for v, packed in bloques:
        ok = df[v] > 0
        k = j + int(ok.sum())
        terms[j:k], post[j:k] = v[ok], packed[ok]
        j = k
    if j != len(post) or not freq.sum():
        raise ValueError("Índice inconsistente")
    del bloques
    post = post[np.argsort(terms, kind="stable")]
    return {"tema_pares": pares, "tema_fin": fin, "tema_post": post, "tema_freq": freq}


def json_disco(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def montar(orig, dst, x, cabeza, *, enlazar=True):
    """Conserva todos los pesos originales y añade un fichero de buffers enteros."""
    from safetensors.torch import save_file
    import torch
    corte = orig.name
    if len(x) != PREFIJOS[corte]:
        raise ValueError("Prefijo incorrecto")
    for f, h in ORIGEN.items():
        if f.startswith(corte+"/") and (enlazar or not f.endswith(".safetensors")):
            if sha(orig.parent / f) != h:
                raise ValueError(f"SHA256 erróneo de {f}")
    c = json.loads((orig/"config.json").read_text())
    if c["memory_rows"] != len(x) or c["vocab_size"] != V or c["max_position_embeddings"] != 1000:
        raise ValueError("Configuración incompatible")
    padre = {"ck_050": "IberiaMareaLector", "ck_100": "IberiaMareaRutas"}[corte]
    if c["architectures"] != [padre]:
        raise ValueError("Arquitectura de origen desconocida")
    dst.mkdir(parents=True, exist_ok=False)
    for f in ORIGEN:
        if f.startswith(corte+"/") and Path(f).name not in (MOD, INDEX, "config.json"):
            if not enlazar and f.endswith(".safetensors"):
                continue
            try:
                os.link(orig.parent / f, dst / Path(f).name)
            except OSError:
                shutil.copyfile(orig.parent / f, dst / Path(f).name)
    tablas = indice(x)
    nuevo = "tema.safetensors"
    save_file({k: torch.from_numpy(a) for k, a in tablas.items()}, str(dst/nuevo), metadata={"format":"pt"})
    index = json.loads((orig/INDEX).read_text())
    if set(tablas).intersection(index["weight_map"]):
        raise ValueError("Colisión con pesos de origen")
    index["weight_map"].update({k: nuevo for k in tablas})
    index["metadata"]["total_size"] += sum(a.nbytes for a in tablas.values())
    json_disco(dst/INDEX, index)
    c.update(architectures=["MareaTema"], tema_filas=len(x), tema_nnz=len(tablas["tema_post"]),
             tema_cabeza=bool(cabeza), tema_base=BASE, tema_revision=REV)
    c["auto_map"]["AutoModelForCausalLM"] = "modeling_marea.MareaTema"
    json_disco(dst/"config.json", c)
    final = (orig/MOD).read_bytes() + b"\n\n# Modificado por VictorUceda (Apache-2.0)\n"
    final += (SRC/"tema.py").read_bytes() + f"\n\nclass MareaTema(TemaMixin, {padre}):\n    pass\n".encode()
    compile(final, MOD, "exec")
    (dst/MOD).write_bytes(final)
    return {f: sha(dst/f) for f in (MOD, INDEX, "config.json", nuevo)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destino", type=Path)
    parser.add_argument("--solo-cola", action="store_true")
    args = parser.parse_args()
    tokens, _, _ = corpus()
    original = descargar("ck_100", args.destino/"original")
    print(montar(original, args.destino/"modelo"/"ck_100", tokens, not args.solo_cola))
