"""Mapas deterministas de vocabulario para Golfo-Titán v3 derivados exclusivamente del tokenizer.json oficial.

Incluye:
- Decodificación inversa exacta ByteLevel -> UTF-8 estricto -> NFKC + casefold + lstrip(' ').
- Tablas directas sin colisiones: canon (13.069), suf2 (999), suf3 (3.358), suf4 (7.163), pre3 (3.273).
- Descomposición FastText / Char-Ngram (k=2,3,4 sobre caracteres Unicode + borde '<'/'>') por token:
  devuelve `char_ngrams_idx` [V, MAX_NG] y `char_ngrams_mask` [V, MAX_NG] para suma determinista
  sin matmuls que comparte morfología entre los 16.384 tokens (crítico para EU/CA/GL).
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
OFFICIAL_TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
MAX_CHAR_NGRAMS = 12  # 12 n-gramas por token (196k elems = 0,03 % en modelos >550M; padding=0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _bytelevel_unicode_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_vocab_maps_v3(
    tok_path: Path = OFFICIAL_TOKENIZER,
    verify_sha: bool = True,
    max_ngrams: int = MAX_CHAR_NGRAMS,
    char_buckets: int = 16384,
) -> dict[str, object]:
    """Construye canon, suf2, suf3, suf4, pre3, char_ngrams (int32) y byte_lengths (float32).

    IDs 0 (<bos>) y 1 (<eos>) reservados intactos en todas las tablas.
    En `char_ngrams`, 0 es padding (enmascarado a 0 en la suma); los n-gramas usan IDs [1, char_buckets-1].
    """
    if verify_sha and sha256_file(tok_path) != OFFICIAL_TOKENIZER_SHA256:
        raise ValueError(f"El tokenizador en {tok_path} no coincide con el SHA-256 oficial.")
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = raw["model"]["vocab"]
    vsize = len(vocab)
    u2b = _bytelevel_unicode_to_byte()

    maps: dict[str, dict[tuple[str, object], int]] = {
        "canon": {}, "suf2": {}, "suf3": {}, "suf4": {}, "pre3": {},
    }
    arrs = {k: np.zeros(vsize, dtype=np.int64) for k in maps}
    byte_lengths = np.zeros(vsize, dtype=np.float32)

    char_ng_map: dict[str, int] = {}
    char_idx = np.zeros((vsize, max_ngrams), dtype=np.int64)
    char_cnt = np.zeros(vsize, dtype=np.float32)

    incomplete_utf8 = 0
    for tok_str, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            for k in arrs:
                arrs[k][tid] = tid
            byte_lengths[tid] = 0.0
            continue
        raw_bytes = bytes(u2b[ch] for ch in tok_str)
        byte_lengths[tid] = float(len(raw_bytes))
        try:
            txt = raw_bytes.decode("utf-8", errors="strict")
            norm = unicodedata.normalize("NFKC", txt).casefold()
            has_sp = txt.startswith(" ")
            stripped = norm.lstrip(" ") or norm
            keys: dict[str, tuple[str, object]] = {
                "canon": ("T", stripped),
                "suf2": ("T", stripped[-2:]),
                "suf3": ("T", stripped[-3:]),
                "suf4": ("T", stripped[-4:]),
                "pre3": ("T", stripped[:3]),
            }
            # Extraer char n-gramas 2,3,4 con marcadores de borde '<' (inicio palabra si espacio) y '>'
            bordered = ("<" if has_sp else "^") + stripped + ">"
            ngs: list[str] = []
            for k_len in (3, 4, 2):
                for pos in range(max(0, len(bordered) - k_len + 1)):
                    ngs.append(bordered[pos : pos + k_len])
                    if len(ngs) >= max_ngrams:
                        break
                if len(ngs) >= max_ngrams:
                    break
            # Asignar ID determinista en [1, char_buckets-1] (sin colisión si total < char_buckets)
            for j, ng in enumerate(ngs):
                if ng not in char_ng_map:
                    # Hash determinista a [1, char_buckets-1] cuando se supera el tamaño de tabla
                    if len(char_ng_map) + 1 < char_buckets:
                        char_ng_map[ng] = len(char_ng_map) + 1
                    else:
                        h = int.from_bytes(hashlib.blake2b(ng.encode("utf-8"), digest_size=4).digest(), "little")
                        char_ng_map[ng] = 1 + (h % (char_buckets - 1))
                char_idx[tid, j] = char_ng_map[ng]
            char_cnt[tid] = float(len(ngs))
        except UnicodeDecodeError:
            incomplete_utf8 += 1
            bk: tuple[str, object] = ("B", raw_bytes)
            keys = {k: bk for k in maps}
            ng = f"__b_{raw_bytes.hex()}"
            if ng not in char_ng_map:
                char_ng_map[ng] = (len(char_ng_map) + 1) if (len(char_ng_map) + 1 < char_buckets) else (
                    1 + (int.from_bytes(hashlib.blake2b(raw_bytes, digest_size=4).digest(), "little") % (char_buckets - 1))
                )
            char_idx[tid, 0] = char_ng_map[ng]
            char_cnt[tid] = 1.0

        for k, key in keys.items():
            m = maps[k]
            if key not in m:
                m[key] = len(m) + 2
            arrs[k][tid] = m[key]

    return {
        "canon_table": torch.from_numpy(arrs["canon"]),
        "suf2_table": torch.from_numpy(arrs["suf2"]),
        "suf3_table": torch.from_numpy(arrs["suf3"]),
        "suf4_table": torch.from_numpy(arrs["suf4"]),
        "pre3_table": torch.from_numpy(arrs["pre3"]),
        "char_ng_table": torch.from_numpy(char_idx),
        "char_ng_inv_cnt": torch.from_numpy(1.0 / np.maximum(1.0, char_cnt)),
        "byte_lengths": byte_lengths,
        "num_canon": len(maps["canon"]) + 2,
        "num_suf2": len(maps["suf2"]) + 2,
        "num_suf3": len(maps["suf3"]) + 2,
        "num_suf4": len(maps["suf4"]) + 2,
        "num_pre3": len(maps["pre3"]) + 2,
        "num_char_ngrams": len(char_ng_map),
        "incomplete_utf8": incomplete_utf8,
    }
