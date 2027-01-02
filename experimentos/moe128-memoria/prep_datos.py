"""Cache de tokens del dataset oficial (rubenfb23/parametro-golfo-train, revision afaac33): tokens.npy [filas, 1001].

Uso: python prep_datos.py CARPETA_PARQUET CARPETA_SALIDA
CARPETA_PARQUET es la carpeta data/ de la revision afaac338583a34e7437504a26f2bfb12f7424285 del dataset. Esta memoria solo
lee las filas 0-499.999 (primer fichero).
"""
import os
import sys

import numpy as np
import pyarrow.parquet as pq

snap, out = sys.argv[1], sys.argv[2]
toks, langs, wiki = [], [], []
lm = {"es": 0, "ca": 1, "gl": 2, "eu": 3}
for s in (0, 1):
    t = pq.read_table(os.path.join(snap, f"train-{s:05d}-of-00004.parquet"))
    a = t.column("tokens").combine_chunks().flatten().to_numpy().astype(np.uint16).reshape(-1, 1001)
    toks.append(a)
    langs.append(np.array([lm[str(x)] for x in t.column("lang").to_pylist()], dtype=np.int8))
    wiki.append(np.array(["wiki" in str(x).lower() for x in t.column("source").to_pylist()], dtype=np.uint8))
T = np.concatenate(toks)
mm = np.lib.format.open_memmap(os.path.join(out, "tokens.npy"), mode="w+", dtype=np.uint16, shape=T.shape)
mm[:] = T
mm.flush()
np.save(os.path.join(out, "lang.npy"), np.concatenate(langs))
np.save(os.path.join(out, "wiki.npy"), np.concatenate(wiki))
print("filas", T.shape)
