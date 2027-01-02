"""Acceso contiguo verificado por SHA-256 al corpus oficial y bootstrap pareado por bloques."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .vocab_v3 import ROOT, sha256_file

SEQ_LEN = 1000
DATA_DIR = ROOT / "datos/data"
CACHE_DIR_DEFAULT = ROOT / "resultados/frontera/cache"
LOCK_FILE = ROOT / "resultados/gb10/.entrenamiento.lock"

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD_SHAS = {
    0: "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766",
    1: "5245348d055dec3adbf7cadacd0bdfcdd2fb10540199445fef756f55de42087a",
    2: "b98679d00b9703affa381d80e31a738f94112782619ec86282370cdb29259db7",
    3: "05645d7d2afe9f467242ebf4f2cdf2cbb3f4788e9776c73b170ffc4c84ef1de9",
}

LANGS = ("es", "ca", "gl", "eu")
LANG_Q = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
LANG_P = {"es": 0.70, "ca": 0.10, "gl": 0.10, "eu": 0.10}


def ensure_shard_mmap(shard_idx: int, cache_dir: Path = CACHE_DIR_DEFAULT) -> tuple[np.memmap, np.ndarray, np.ndarray]:
    """Convierte el Parquet verificado por SHA-256 a mmap contiguo y valida la caché al reusar."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_p = cache_dir / f"shard_{shard_idx}.json"
    tok_p = cache_dir / f"shard_{shard_idx}_tokens.uint16"
    lang_p = cache_dir / f"shard_{shard_idx}_lang.int8"
    wiki_p = cache_dir / f"shard_{shard_idx}_wiki.uint8"

    if not (meta_p.is_file() and tok_p.is_file() and lang_p.is_file() and wiki_p.is_file()):
        pq_path = DATA_DIR / f"train-{shard_idx:05d}-of-00004.parquet"
        if not pq_path.is_file():
            raise FileNotFoundError(f"Falta el shard oficial {pq_path}")
        got_sha = sha256_file(pq_path)
        if shard_idx in SHARD_SHAS and got_sha != SHARD_SHAS[shard_idx]:
            raise ValueError(f"SHA-256 incorrecto en {pq_path}: {got_sha}")

        pf = pq.ParquetFile(pq_path)
        n = pf.metadata.num_rows
        toks = np.empty((n, SEQ_LEN + 1), dtype=np.uint16)
        lids = np.empty(n, dtype=np.int8)
        wiki = np.empty(n, dtype=np.uint8)
        lmap = {l: i for i, l in enumerate(LANGS)}
        offset = 0
        for batch in pf.iter_batches(batch_size=5000, columns=["tokens", "lang", "source"], use_threads=False):
            stop = offset + len(batch)
            col = batch.column(0)
            if not (col.value_lengths().to_numpy() == SEQ_LEN + 1).all():
                raise ValueError("Longitud de fila inesperada")
            vals = col.flatten().to_numpy()
            if vals.min() < 0 or vals.max() >= 16384:
                raise ValueError("Token ID fuera de rango")
            toks[offset:stop] = vals.reshape(len(batch), -1)
            lids[offset:stop] = [lmap[str(l).lower()] for l in batch.column(1).to_pylist()]
            wiki[offset:stop] = [1 if "wiki" in str(s).lower() else 0 for s in batch.column(2).to_pylist()]
            offset = stop
        if offset != n:
            raise ValueError("Lectura incompleta del shard")

        for arr, dst in ((toks, tok_p), (lids, lang_p), (wiki, wiki_p)):
            tmp = dst.with_suffix(".tmp")
            arr.tofile(tmp)
            tmp.replace(dst)
        tmp_m = meta_p.with_suffix(".tmp")
        tmp_m.write_text(json.dumps({"shard": shard_idx, "num_rows": n, "sha256": got_sha, "revision": REVISION}) + "\n")
        tmp_m.replace(meta_p)

    meta = json.loads(meta_p.read_text())
    n = int(meta["num_rows"])
    if shard_idx in SHARD_SHAS and meta.get("sha256") != SHARD_SHAS[shard_idx]:
        raise ValueError(f"Caché del shard {shard_idx} con SHA-256 distinto al oficial: {meta.get('sha256')}")
    if tok_p.stat().st_size != n * (SEQ_LEN + 1) * 2:
        raise ValueError(f"Longitud corrupta en caché {tok_p}")
    tok_mm = np.memmap(tok_p, dtype=np.uint16, mode="r", shape=(n, SEQ_LEN + 1))
    lids = np.fromfile(lang_p, dtype=np.int8)
    wiki = np.fromfile(wiki_p, dtype=np.uint8)
    return tok_mm, lids, wiki


class ContiguousCorpus:
    """Acceso contiguo sin barajar ni repetir a uno o más shards verificados."""

    def __init__(self, max_rows: int, cache_dir: Path = CACHE_DIR_DEFAULT):
        n_shards = (max_rows + 499_999) // 500_000
        self.segs: list[tuple[np.memmap, int, int]] = []
        l_parts, w_parts = [], []
        g0, rem = 0, max_rows
        for s in range(n_shards):
            mm, lids, wiki = ensure_shard_mmap(s, cache_dir)
            take = min(len(lids), rem)
            self.segs.append((mm, g0, take))
            l_parts.append(lids[:take])
            w_parts.append(wiki[:take])
            g0 += take
            rem -= take
        self.lids = np.concatenate(l_parts)
        self.wiki = np.concatenate(w_parts)
        self.total_rows = g0

    def slice_rows(self, start: int, end: int) -> np.ndarray:
        if len(self.segs) == 1:
            return np.asarray(self.segs[0][0][start:end], dtype=np.int64)
        parts = []
        for mm, g0, length in self.segs:
            g1 = g0 + length
            a, b = max(start, g0), min(end, g1)
            if a < b:
                parts.append(np.asarray(mm[a - g0 : b - g0], dtype=np.int64))
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def load_proxy(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def paired_block_bootstrap(
    cand: dict,
    ref: dict,
    lids: np.ndarray,
    wiki: np.ndarray,
    block_size: int = 100,
    replicates: int = 5000,
    seed: int = 20261230,
) -> dict:
    if cand["rows"] != ref["rows"]:
        raise ValueError(f"Franjas distintas: {cand['rows']} vs {ref['rows']}")
    nll_a = np.asarray(cand["row_nll_sums"], dtype=np.float64)
    nll_b = np.asarray(ref["row_nll_sums"], dtype=np.float64)
    byt = np.asarray(cand["row_byte_sums"], dtype=np.float64)
    if not np.allclose(byt, np.asarray(ref["row_byte_sums"], dtype=np.float64)):
        raise ValueError("Bytes por fila no coinciden entre candidato y referencia")

    n = len(byt)
    n_blocks = n // block_size
    n_use = n_blocks * block_size
    nll_a, nll_b, byt = nll_a[:n_use], nll_b[:n_use], byt[:n_use]
    lids_u, wiki_u = lids[:n_use], wiki[:n_use]

    ba = np.zeros((n_blocks, 4, 2), dtype=np.float64)
    bb = np.zeros((n_blocks, 4, 2), dtype=np.float64)
    by = np.zeros((n_blocks, 4, 2), dtype=np.float64)
    for b_i in range(n_blocks):
        sl = slice(b_i * block_size, (b_i + 1) * block_size)
        for li in range(4):
            for wi in (0, 1):
                m = (lids_u[sl] == li) & (wiki_u[sl] == wi)
                if m.any():
                    ba[b_i, li, wi] = nll_a[sl][m].sum()
                    bb[b_i, li, wi] = nll_b[sl][m].sum()
                    by[b_i, li, wi] = byt[sl][m].sum()

    ln2 = math.log(2.0)
    weights = np.array([LANG_Q[l] for l in LANGS], dtype=np.float64)

    def score_from_sums(sa, sb, sy):
        all_a = sa.sum(axis=-1) / (ln2 * np.maximum(1.0, sy.sum(axis=-1)))
        all_b = sb.sum(axis=-1) / (ln2 * np.maximum(1.0, sy.sum(axis=-1)))
        wk_a = sa[..., 1] / (ln2 * np.maximum(1.0, sy[..., 1]))
        wk_b = sb[..., 1] / (ln2 * np.maximum(1.0, sy[..., 1]))
        wb_a = sa[..., 0] / (ln2 * np.maximum(1.0, sy[..., 0]))
        wb_b = sb[..., 0] / (ln2 * np.maximum(1.0, sy[..., 0]))
        p80_a = 0.80 * wk_a + 0.20 * wb_a
        p80_b = 0.80 * wk_b + 0.20 * wb_b
        return (all_a - all_b) @ weights, (p80_a - p80_b) @ weights, all_a - all_b, p80_a - p80_b

    pt_all, pt_80w, pt_lang_all, pt_lang_80w = score_from_sums(ba.sum(0), bb.sum(0), by.sum(0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, size=(replicates, n_blocks))
    d_all, d_80w, _, _ = score_from_sums(ba[idx].sum(1), bb[idx].sum(1), by[idx].sum(1))

    return {
        "rows": cand["rows"],
        "block_size": block_size,
        "replicates": replicates,
        "delta_all_mbpb": round(float(pt_all * 1000.0), 4),
        "ic95_all_mbpb": [round(float(np.quantile(d_all, 0.025) * 1000.0), 4), round(float(np.quantile(d_all, 0.975) * 1000.0), 4)],
        "delta_80w_mbpb": round(float(pt_80w * 1000.0), 4),
        "ic95_80w_mbpb": [round(float(np.quantile(d_80w, 0.025) * 1000.0), 4), round(float(np.quantile(d_80w, 0.975) * 1000.0), 4)],
        "p_pos_all": round(float((d_all >= 0).mean()), 4),
        "p_pos_80w": round(float((d_80w >= 0).mean()), 4),
        "por_lengua_all_mbpb": {l: round(float(pt_lang_all[i] * 1000.0), 4) for i, l in enumerate(LANGS)},
        "por_lengua_80w_mbpb": {l: round(float(pt_lang_80w[i] * 1000.0), 4) for i, l in enumerate(LANGS)},
    }
