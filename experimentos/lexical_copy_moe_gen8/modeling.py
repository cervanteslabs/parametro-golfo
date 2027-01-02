"""Arquitectura LexicalCopyMoE Gen-5 en PyTorch estandar (sin kernels privados).

Reproduce exactamente la matematica y contabilidad de parametros/FLOPs de
`lexical-copy-moe-gen5` (`gen5_m1_15ep_full_s101`):
- GQA causal intra-documento con `F.scaled_dot_product_attention`, Gated Attention, QK-Norm, XSA y Value Residual.
- `CausalCanonConv` (k=8) y skips U-Net por canal.
- MoE-48 top-3 + 1 experto compartido con puerta (`Spline-KAN7` C1), bucle estandar por experto.
- Memoria lexica causal `v6` (9 tablas coprimas 96d + RMSNorm + gates) + PLE rango 48 por capa.
- LagEmb, ROSA-0 y ROSA-mid.
- Puntero de copia multicapa de 4 cabezas (32 buckets, freq causal, null key, pred key, lex bonus).
- Rama de sufijos `v5_dirichlet` con regularizador de entropia opcional y calibracion logit (`calib_a/b`).
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_V6_DEFAULT_BUCKETS = (
    262139, 262133, 262127, 262121, 262111, 262109, 262099, 262079, 262069,
)


def _make_doc_ids(input_ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    return (input_ids == eos_token_id).cumsum(dim=1)


def _strip_diacritics(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_DECODER = {v: k for k, v in _gpt2_bytes_to_unicode().items()}


def _decode_bytelevel_piece(piece: str) -> str:
    try:
        raw = bytes(_BYTE_DECODER[ch] for ch in piece)
        return raw.decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return piece.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n")


def build_lexical_token_maps(
    tokenizer_dir: str | Path | None,
    vocab_size: int,
    eos_token_id: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    canon_map = torch.arange(vocab_size, dtype=torch.int32)
    suf_map = torch.arange(vocab_size, dtype=torch.int32)
    pref_map = torch.arange(vocab_size, dtype=torch.int32)
    suf4_map = torch.arange(vocab_size, dtype=torch.int32)
    if tokenizer_dir is None:
        return canon_map, suf_map, pref_map, suf4_map
    tok_json = Path(tokenizer_dir) / "tokenizer.json"
    if not tok_json.is_file():
        return canon_map, suf_map, pref_map, suf4_map

    data = json.loads(tok_json.read_text(encoding="utf-8"))
    id_to_piece: dict[int, str] = {}
    for piece, tid in data.get("model", {}).get("vocab", {}).items():
        if 0 <= int(tid) < vocab_size:
            id_to_piece[int(tid)] = str(piece)
    for added in data.get("added_tokens", []):
        tid = int(added["id"])
        if 0 <= tid < vocab_size:
            id_to_piece[tid] = str(added["content"])

    reserved_floor = min(11, vocab_size)
    usable = max(1, vocab_size - reserved_floor)
    canon_str_to_id: dict[str, int] = {}
    next_cid = reserved_floor
    for tid in range(vocab_size):
        piece = id_to_piece.get(tid, "")
        if tid < reserved_floor or tid == eos_token_id or (
            len(piece) >= 2 and piece.startswith("<") and piece.endswith(">")
        ):
            continue
        decoded = _decode_bytelevel_piece(piece)
        nfkc = unicodedata.normalize("NFKC", decoded).strip().lower()
        c_key = _strip_diacritics(nfkc) if nfkc else decoded.lower()
        if c_key not in canon_str_to_id:
            if next_cid < vocab_size:
                canon_str_to_id[c_key] = next_cid
                next_cid += 1
            else:
                h = int.from_bytes(
                    hashlib.blake2b(c_key.encode("utf-8"), digest_size=8).digest(), "little"
                )
                canon_str_to_id[c_key] = reserved_floor + (h % usable)
        canon_map[tid] = canon_str_to_id[c_key]
        src = c_key if c_key else (nfkc if nfkc else piece.lower())
        mh = int.from_bytes(hashlib.blake2b(src[-3:].encode("utf-8"), digest_size=8).digest(), "little")
        ph = int.from_bytes(hashlib.blake2b(b"p:" + src[:3].encode("utf-8"), digest_size=8).digest(), "little")
        m4h = int.from_bytes(hashlib.blake2b(b"s4:" + src[-4:].encode("utf-8"), digest_size=8).digest(), "little")
        suf_map[tid] = reserved_floor + (mh % usable)
        pref_map[tid] = reserved_floor + (ph % usable)
        suf4_map[tid] = reserved_floor + (m4h % usable)
    return canon_map, suf_map, pref_map, suf4_map


def _hash_pair(a: torch.Tensor, b: torch.Tensor, p_a: int, bucket: int, valid: torch.Tensor) -> torch.Tensor:
    x = a * p_a + b * 16777619
    h = ((x ^ (x >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF
    return torch.where(valid, h % bucket, torch.zeros_like(h))


def _compute_ngram_hashes_v6(
    input_ids: torch.Tensor,
    doc_ids: torch.Tensor,
    canon_id_map: torch.Tensor,
    morph_suf3_map: torch.Tensor,
    morph_pref3_map: torch.Tensor,
    morph_suf4_map: torch.Tensor,
    buckets: tuple[int, ...],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    B, T = input_ids.shape
    dev = input_ids.device
    t0 = input_ids.to(torch.int64)
    c0 = canon_id_map[t0].to(torch.int64)
    ms0 = morph_suf3_map[t0].to(torch.int64)
    mp0 = morph_pref3_map[t0].to(torch.int64)
    m4_0 = morph_suf4_map[t0].to(torch.int64)
    z = torch.zeros((B, 1), dtype=torch.int64, device=dev)
    t1 = torch.cat([z, t0[:, :-1]], dim=1) if T > 1 else z
    t2 = torch.cat([z, z, t0[:, :-2]], dim=1) if T > 2 else torch.zeros_like(t0)
    c1 = torch.cat([z, c0[:, :-1]], dim=1) if T > 1 else z
    c2 = torch.cat([z, z, c0[:, :-2]], dim=1) if T > 2 else torch.zeros_like(c0)
    c3 = torch.cat([z, z, z, c0[:, :-3]], dim=1) if T > 3 else torch.zeros_like(c0)
    ms1 = torch.cat([z, ms0[:, :-1]], dim=1) if T > 1 else z
    mp1 = torch.cat([z, mp0[:, :-1]], dim=1) if T > 1 else z
    m4_1 = torch.cat([z, m4_0[:, :-1]], dim=1) if T > 1 else z
    zd = torch.full((B, 1), -1, dtype=doc_ids.dtype, device=dev)
    d1 = torch.cat([zd, doc_ids[:, :-1]], dim=1) if T > 1 else zd
    d2 = torch.cat([zd, zd, doc_ids[:, :-2]], dim=1) if T > 2 else torch.full_like(doc_ids, -1)
    d3 = torch.cat([zd, zd, zd, doc_ids[:, :-3]], dim=1) if T > 3 else torch.full_like(doc_ids, -1)
    v2 = d1 == doc_ids
    v3 = (d2 == doc_ids) & v2
    v4 = (d3 == doc_ids) & v3
    i_r2 = _hash_pair(t1, t0, 131071, buckets[0], v2)
    xr3 = t2 * 65537 + t1 * 131071 + t0 * 16777619
    i_r3 = torch.where(v3, (((xr3 ^ (xr3 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[1], 0)
    i_c2 = _hash_pair(c1, c0, 131063, buckets[2], v2)
    xc3 = c2 * 65537 + c1 * 131059 + c0 * 16777619
    i_c3 = torch.where(v3, (((xc3 ^ (xc3 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[3], 0)
    xc4 = c3 * 32749 + c2 * 65521 + c1 * 131059 + c0 * 16777619
    i_c4 = torch.where(v4, (((xc4 ^ (xc4 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[4], 0)
    i_cs2 = _hash_pair(c2, c0, 131023, buckets[5], v3)
    i_ms2 = _hash_pair(ms1, ms0, 131041, buckets[6], v2)
    i_ps2 = _hash_pair(mp1, ms0, 131011, buckets[7], v2)
    i_m4 = _hash_pair(m4_1, m4_0, 130999, buckets[8], v2)
    return (
        [i_r2, i_r3, i_c2, i_c3, i_c4, i_cs2, i_ms2, i_ps2, i_m4],
        [v2, v3, v2, v3, v4, v3, v2, v2, v2],
    )


def _match_pack(
    input_ids: torch.Tensor, doc_ids: torch.Tensor, canon_id_map: torch.Tensor | None = None
) -> dict[str, torch.Tensor | None]:
    B, T = input_ids.shape
    dev = input_ids.device
    pos = torch.arange(T, device=dev)
    strict_past = pos.unsqueeze(1) > pos.unsqueeze(0)
    causal = (pos.unsqueeze(1) >= pos.unsqueeze(0)).unsqueeze(0)
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    allowed = causal & same_doc
    same_tok_doc = (input_ids.unsqueeze(2) == input_ids.unsqueeze(1)) & same_doc
    m1 = same_tok_doc & strict_past.unsqueeze(0)
    dp1 = torch.zeros((B, T), dtype=torch.bool, device=dev)
    if T > 1:
        dp1[:, 1:] = doc_ids[:, 1:] == doc_ids[:, :-1]
    dp2 = torch.zeros((B, T), dtype=torch.bool, device=dev)
    if T > 2:
        dp2[:, 2:] = doc_ids[:, 2:] == doc_ids[:, :-2]

    def _sh(pm: torch.Tensor) -> torch.Tensor:
        if T < 2:
            return torch.zeros_like(pm)
        return pm & F.pad(pm[:, :-1, :-1], (1, 0, 1, 0), value=False) & dp1.unsqueeze(2)

    m2 = _sh(m1)
    m3 = _sh(m2)
    m4 = _sh(m3)
    m5 = _sh(m4)
    m6 = _sh(m5)
    m_skip1 = (
        (m1 & F.pad(m1[:, :-2, :-2], (2, 0, 2, 0), value=False) & dp2.unsqueeze(2))
        if T > 2
        else torch.zeros_like(m1)
    )
    cm2 = cm3 = cm4 = None
    if canon_id_map is not None:
        cid = canon_id_map[input_ids.to(torch.int64)]
        cm1 = (cid.unsqueeze(2) == cid.unsqueeze(1)) & same_doc & strict_past.unsqueeze(0)
        cm2 = _sh(cm1)
        cm3 = _sh(cm2)
        cm4 = _sh(cm3)
    return {
        "pos": pos, "causal": causal, "allowed": allowed, "same_tok_doc": same_tok_doc,
        "m1": m1, "m2": m2, "m3": m3, "m4": m4, "m5": m5, "m6": m6, "m_skip1": m_skip1,
        "cm2": cm2, "cm3": cm3, "cm4": cm4,
    }


def _save_official_tokenizer(tokenizer_dir: str | Path, out_dir: Path) -> None:
    tok_src = Path(tokenizer_dir)
    for fname in ("tokenizer.json", "special_tokens_map.json"):
        src = tok_src / fname
        if src.is_file():
            shutil.copyfile(src, out_dir / fname)
    cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "clean_up_tokenization_spaces": False,
        "model_max_length": 1000,
    }
    (out_dir / "tokenizer_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(orig)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    c = cos.unsqueeze(1).to(q.dtype)
    s = sin.unsqueeze(1).to(q.dtype)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


def _apply_spline_kan7(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    cf = coeff.float()
    y = (
        cf[0] * xf + cf[1] * xf.square()
        + cf[2] * F.relu(xf + 3.0).square() + cf[3] * F.relu(xf + 2.0).square()
        + cf[4] * F.relu(xf + 1.0).square() + cf[5] * F.relu(xf).square()
        + cf[6] * F.relu(xf - 1.0).square() + cf[7] * F.relu(xf - 2.0).square()
        + cf[8] * F.relu(xf - 3.0).square()
    )
    return y.to(x.dtype)


def _apply_spline_kan5(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    cf = coeff.float()
    y = (
        cf[0] * xf + cf[1] * xf.square()
        + cf[2] * F.relu(xf + 2.0).square() + cf[3] * F.relu(xf + 1.0).square()
        + cf[4] * F.relu(xf).square() + cf[5] * F.relu(xf - 1.0).square()
        + cf[6] * F.relu(xf - 2.0).square()
    )
    return y.to(x.dtype)


def _apply_spline(x: torch.Tensor, coeff: torch.Tensor, act_kind: str) -> torch.Tensor:
    return _apply_spline_kan7(x, coeff) if act_kind == "splinekan7" else _apply_spline_kan5(x, coeff)


class CausalCanonConv(nn.Module):
    def __init__(self, d: int, k: int = 8) -> None:
        super().__init__()
        self.k = int(k)
        self.weight = nn.Parameter(torch.zeros(self.k - 1, d))

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor) -> torch.Tensor:
        out = x
        t = x.size(1)
        for lag in range(1, min(self.k, t)):
            same = (doc_ids[:, lag:] == doc_ids[:, :-lag]).unsqueeze(-1).to(x.dtype)
            shifted = F.pad(x[:, :-lag, :] * same, (0, 0, lag, 0))
            out = out + self.weight[lag - 1].to(x.dtype) * shifted
        return out


def _compute_engram_hashes(
    input_ids: torch.Tensor,
    doc_ids: torch.Tensor,
    canon_id_map: torch.Tensor,
    morph_suf3_map: torch.Tensor,
    morph_suf4_map: torch.Tensor,
    buckets: tuple[int, ...],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    B, T = input_ids.shape
    dev = input_ids.device
    t0 = input_ids.to(torch.int64)
    c0 = canon_id_map[t0].to(torch.int64)
    ms0 = morph_suf3_map[t0].to(torch.int64)
    m4_0 = morph_suf4_map[t0].to(torch.int64)
    z = torch.zeros((B, 1), dtype=torch.int64, device=dev)
    t1 = torch.cat([z, t0[:, :-1]], dim=1) if T > 1 else z
    t2 = torch.cat([z, z, t0[:, :-2]], dim=1) if T > 2 else torch.zeros_like(t0)
    c1 = torch.cat([z, c0[:, :-1]], dim=1) if T > 1 else z
    c2 = torch.cat([z, z, c0[:, :-2]], dim=1) if T > 2 else torch.zeros_like(c0)
    ms1 = torch.cat([z, ms0[:, :-1]], dim=1) if T > 1 else z
    m4_1 = torch.cat([z, m4_0[:, :-1]], dim=1) if T > 1 else z
    zd = torch.full((B, 1), -1, dtype=doc_ids.dtype, device=dev)
    d1 = torch.cat([zd, doc_ids[:, :-1]], dim=1) if T > 1 else zd
    d2 = torch.cat([zd, zd, doc_ids[:, :-2]], dim=1) if T > 2 else torch.full_like(doc_ids, -1)
    v2 = d1 == doc_ids
    v3 = (d2 == doc_ids) & v2
    i0 = _hash_pair(t1, t0, 131071, buckets[0], v2)
    x1 = t2 * 65537 + t1 * 131071 + t0 * 16777619
    i1 = torch.where(v3, (((x1 ^ (x1 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[1], 0)
    i2 = _hash_pair(c1, c0, 131063, buckets[2], v2)
    x3 = c2 * 65537 + c1 * 131059 + c0 * 16777619
    i3 = torch.where(v3, (((x3 ^ (x3 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[3], 0)
    i4 = _hash_pair(ms1, ms0, 131041, buckets[4], v2)
    i5 = _hash_pair(m4_1, m4_0, 130999, buckets[5], v2)
    return [i0, i1, i2, i3, i4, i5], [v2, v3, v2, v3, v2, v2]


class _EngramModule(nn.Module):
    def __init__(
        self,
        d: int,
        buckets: tuple[int, ...],
        engram_dim: int = 32,
        conv_k: int = 4,
        dropout: float = 0.10,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.n_tables = len(buckets)
        self.engram_dim = int(engram_dim)
        self.dropout = float(dropout)
        self.tables = nn.ModuleList([nn.Embedding(b, self.engram_dim) for b in buckets])
        self.norms = nn.ModuleList([RMSNorm(self.engram_dim, eps=eps) for _ in buckets])
        self.gate = nn.Linear(d, 1, bias=True)
        self.proj = nn.Linear(self.n_tables * self.engram_dim, d, bias=False)
        self.conv = CausalCanonConv(d, k=conv_k)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
        for tbl in self.tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        idxs: list[torch.Tensor],
        valids: list[torch.Tensor],
        doc_ids: torch.Tensor,
        drop_p: float | None = None,
    ) -> torch.Tensor:
        e = torch.cat(
            [self.norms[i](self.tables[i](idxs[i])) * valids[i].unsqueeze(-1).to(x.dtype) for i in range(self.n_tables)],
            dim=-1,
        )
        p = self.dropout if drop_p is None else float(drop_p)
        if self.training and p > 0.0:
            e = F.dropout(e, p=p, training=True)
        return x + self.conv(self.proj(e) * torch.sigmoid(self.gate(x)), doc_ids)


class _SplineFFN(nn.Module):
    def __init__(self, d: int, h: int, act_kind: str = "splinekan7") -> None:
        super().__init__()
        self.act_kind = act_kind
        n_k = 9 if act_kind == "splinekan7" else 7
        coeff = torch.zeros(n_k, h, dtype=torch.float32)
        coeff[5 if act_kind == "splinekan7" else 4].fill_(1.0)
        self.spline_coeff = nn.Parameter(coeff)
        self.w_up = nn.Linear(d, h, bias=False)
        self.w_down = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(_apply_spline(self.w_up(x), self.spline_coeff, self.act_kind))


class _ReferenceSplineMoE(nn.Module):
    """MoE Spline-KAN estandar en PyTorch (bucle limpio por experto)."""

    def __init__(self, cfg: "LexicalCopyMoEConfig") -> None:
        super().__init__()
        self.d = cfg.hidden_size
        self.n_experts = cfg.n_routed_experts
        self.top_k = cfg.num_experts_per_tok
        self.h = cfg.moe_intermediate_size
        self.shared_h = cfg.resolved_shared_intermediate_size()
        self.act_kind = cfg.ffn_act
        self.moe_aux_weight = float(cfg.moe_aux_weight)
        self.routed_scaling_factor = float(cfg.routed_scaling_factor)
        n_k = 9 if self.act_kind == "splinekan7" else 7
        self.gate_weight = nn.Parameter(torch.empty(self.n_experts, self.d))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_experts, dtype=torch.float32))
        self.register_buffer("step_expert_counts", torch.zeros(self.n_experts, dtype=torch.float32), persistent=False)
        self.w_up = nn.Parameter(torch.empty(self.n_experts, self.d, self.h))
        self.w_down = nn.Parameter(torch.empty(self.n_experts, self.h, self.d))
        coeff = torch.zeros(n_k, self.h, dtype=torch.float32)
        coeff[5 if self.act_kind == "splinekan7" else 4].fill_(1.0)
        self.spline_coeff = nn.Parameter(coeff)
        self.shared = _SplineFFN(self.d, self.shared_h, self.act_kind)
        self.shared_gate = nn.Linear(self.d, 1, bias=True) if cfg.moe_shared_gate else None
        self._last_aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, token_weights: torch.Tensor | None = None) -> torch.Tensor:
        orig = x.shape
        xf = x.reshape(-1, self.d)
        n_tok = xf.size(0)
        with torch.amp.autocast(x.device.type, enabled=False):
            logits = F.linear(xf.float(), self.gate_weight.float())
            scores = torch.sigmoid(logits)
            _, topk_idx = torch.topk(scores + self.e_score_correction_bias.float(), self.top_k, dim=-1)
            topk_w = scores.gather(1, topk_idx)
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scaling_factor

        flat_idx = topk_idx.reshape(-1)
        if self.training:
            counts = torch.bincount(flat_idx, minlength=self.n_experts)
            tw_flat = token_weights.reshape(-1).float() if token_weights is not None else None
            w_counts = None
            with torch.no_grad():
                if tw_flat is not None:
                    w_rep = tw_flat.unsqueeze(1).expand(-1, self.top_k).reshape(-1)
                    w_counts = torch.zeros(self.n_experts, device=x.device, dtype=torch.float32)
                    w_counts.scatter_add_(0, flat_idx, w_rep)
                    self.step_expert_counts.add_(w_counts)
                else:
                    self.step_expert_counts.add_(counts.float())
            if self.moe_aux_weight > 0.0:
                with torch.amp.autocast(x.device.type, enabled=False):
                    p_norm = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
                    if tw_flat is not None and w_counts is not None:
                        tw_sum = tw_flat.sum().clamp_min(1e-6)
                        mean_p = (p_norm * tw_flat.unsqueeze(1)).sum(dim=0) / tw_sum
                        f_frac = w_counts / (tw_sum * float(self.top_k))
                    else:
                        mean_p = p_norm.mean(dim=0)
                        f_frac = counts.detach().float() / float(max(1, n_tok * self.top_k))
                    self._last_aux_loss = float(self.n_experts) * (f_frac * mean_p).sum()
        else:
            self._last_aux_loss = None

        out = torch.zeros((n_tok, self.d), device=x.device, dtype=torch.float32)
        for ei in range(self.n_experts):
            mask = topk_idx == ei
            tok_i, slot_i = torch.where(mask)
            if tok_i.numel() == 0:
                continue
            xe = xf[tok_i]
            he = _apply_spline(torch.matmul(xe, self.w_up[ei].to(xe.dtype)), self.spline_coeff, self.act_kind)
            ye = torch.matmul(he, self.w_down[ei].to(he.dtype)).float()
            out.index_add_(0, tok_i, ye * topk_w[tok_i, slot_i].unsqueeze(-1))

        shared_out = self.shared(x)
        if self.shared_gate is not None:
            shared_out = shared_out * torch.sigmoid(self.shared_gate(x))
        return out.to(x.dtype).reshape(orig) + shared_out

    @torch.no_grad()
    def finalize_step(self, gamma: float, center_bias: bool = True) -> None:
        total_t = self.step_expert_counts.sum()
        if total_t.item() > 0 and gamma > 0.0:
            avg_t = total_t / float(self.n_experts)
            self.e_score_correction_bias.add_(torch.sign(avg_t - self.step_expert_counts), alpha=gamma)
        if center_bias:
            self.e_score_correction_bias.sub_(self.e_score_correction_bias.mean())
        self.step_expert_counts.zero_()


@dataclass
class LexicalCopyMoEConfig:
    vocab_size: int = 16384
    hidden_size: int = 512
    num_hidden_layers: int = 18
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 64
    first_k_dense_replace: int = 0
    dense_intermediate_size: int = 0
    n_routed_experts: int = 48
    num_experts_per_tok: int = 3
    moe_intermediate_size: int = 288
    n_shared_experts: int = 1
    shared_intermediate_size: int = 448
    ffn_act: str = "splinekan7"
    moe_aux_weight: float = 0.005
    moe_shared_gate: bool = True
    routed_scaling_factor: float = 1.0
    max_position_embeddings: int = 1000
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    eos_token_id: int = 1
    residual_init_scale: bool = True
    use_lexical_memory: bool = True
    lex_mode: str = "v6"
    bigram_buckets: int = 65536
    trigram_buckets: int = 65536
    lex_v3m_buckets: tuple[int, ...] = (131071, 131063, 131059, 131041)
    lex_v5_buckets: tuple[int, ...] = _V6_DEFAULT_BUCKETS[:8]
    lex_v6_buckets: tuple[int, ...] = _V6_DEFAULT_BUCKETS
    lexical_dim: int = 96
    lex_mid_inject: bool = False
    lex_ple_rank: int = 48
    lex_dropout: float = 0.0
    resid_dropout: float = 0.0
    engram_layers: tuple[int, ...] = ()
    engram_buckets: tuple[int, ...] = (65521, 65519, 65497, 65479, 65449, 65447)
    engram_dim: int = 32
    engram_conv_k: int = 4
    engram_dropout: float = 0.10
    use_morph_emb: bool = False
    morph_dim: int = 48
    use_readout_skip: bool = False
    use_lag_emb: bool = True
    use_xsa: bool = True
    use_rosa_layer0: bool = True
    use_rosa_mid: bool = True
    use_doc_mask: bool = True
    use_copy_head: bool = True
    copy_dim: int = 128
    copy_heads: int = 4
    copy_dist_buckets: int = 32
    copy_null_key: bool = True
    copy_freq_bias: bool = True
    copy_multilayer: bool = True
    copy_pred_key: bool = True
    copy_lex_bonus: bool = True
    use_suffix_branch: bool = True
    suffix_mode: str = "v5_dirichlet"
    suffix_entropy_weight: float = 0.005
    use_value_res: bool = True
    use_gated_attn: bool = True
    use_canon_conv: bool = True
    canon_kernel: int = 8
    use_unet_skips: bool = True
    untied_lm_head: bool = True
    z_loss_weight: float = 0.0001
    use_logit_calib: bool = True

    def resolved_dense_intermediate_size(self) -> int:
        return self.dense_intermediate_size

    def resolved_shared_intermediate_size(self) -> int:
        return self.shared_intermediate_size if self.shared_intermediate_size > 0 else self.moe_intermediate_size


class _DocGQAAttention(nn.Module):
    def __init__(self, cfg: LexicalCopyMoEConfig, has_v_res: bool) -> None:
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim
        self.use_xsa = cfg.use_xsa
        self.wqkv = nn.Linear(cfg.hidden_size, self.q_dim + 2 * self.kv_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.attn_gate = nn.Linear(cfg.hidden_size, self.q_dim, bias=True) if cfg.use_gated_attn else None
        self.v_res_alpha = nn.Parameter(torch.zeros(1)) if has_v_res else None
        self.o_proj = nn.Linear(self.q_dim, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask=None, v0=None, return_v=False):
        B, T, _ = x.shape
        q, k, v = self.wqkv(x).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = self.q_norm(q.view(B, T, self.n_heads, self.head_dim))
        k = self.k_norm(k.view(B, T, self.n_kv, self.head_dim))
        v = v.view(B, T, self.n_kv, self.head_dim)
        v_raw = v
        if v0 is not None and self.v_res_alpha is not None:
            v = v + self.v_res_alpha.to(v.dtype) * v0
        q, k, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            vt = vt.repeat_interleave(self.n_rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, vt, attn_mask=attn_mask, is_causal=(attn_mask is None))
        if self.use_xsa:
            vn = F.normalize(vt.float(), dim=-1, eps=1e-6).to(y.dtype)
            y = y - (y * vn).sum(dim=-1, keepdim=True) * vn
        y = y.transpose(1, 2).contiguous().view(B, T, self.q_dim)
        if self.attn_gate is not None:
            y = y * torch.sigmoid(self.attn_gate(x))
        out = self.o_proj(y)
        return (out, v_raw) if return_v else out


class _LexicalCopyMoEBlock(nn.Module):
    def __init__(self, cfg: LexicalCopyMoEConfig, has_v_res: bool) -> None:
        super().__init__()
        self.is_dense = False
        self.resid_dropout = float(cfg.resid_dropout)
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.canon_a = CausalCanonConv(cfg.hidden_size, cfg.canon_kernel) if cfg.use_canon_conv else None
        self.self_attn = _DocGQAAttention(cfg, has_v_res=has_v_res)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.canon_c = CausalCanonConv(cfg.hidden_size, cfg.canon_kernel) if cfg.use_canon_conv else None
        self.mlp = _ReferenceSplineMoE(cfg)

    def forward(self, x, cos, sin, doc_ids, attn_mask=None, v0=None, return_v=False, router_weights=None):
        h = self.input_layernorm(x)
        if self.canon_a is not None:
            h = self.canon_a(h, doc_ids)
        if return_v:
            attn_out, v_out = self.self_attn(h, cos, sin, attn_mask=attn_mask, v0=v0, return_v=True)
        else:
            attn_out = self.self_attn(h, cos, sin, attn_mask=attn_mask, v0=v0)
            v_out = None
        if self.training and self.resid_dropout > 0.0:
            attn_out = F.dropout(attn_out, p=self.resid_dropout, training=True)
        x = x + attn_out
        hm = self.post_attention_layernorm(x)
        if self.canon_c is not None:
            hm = self.canon_c(hm, doc_ids)
        mlp_out = self.mlp(hm, token_weights=router_weights)
        if self.training and self.resid_dropout > 0.0:
            mlp_out = F.dropout(mlp_out, p=self.resid_dropout, training=True)
        x = x + mlp_out
        return (x, v_out) if return_v else x


class LexicalCopyMoEModel(nn.Module):
    def __init__(self, cfg: LexicalCopyMoEConfig, tokenizer_dir: str | Path | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_size
        self.embed_tokens = nn.Embedding(cfg.vocab_size, d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False) if cfg.untied_lm_head else None

        self.lex_tables = nn.ModuleList([nn.Embedding(b, cfg.lexical_dim) for b in cfg.lex_v6_buckets])
        self.lex_norms = nn.ModuleList([RMSNorm(cfg.lexical_dim, eps=cfg.rms_norm_eps) for _ in range(9)])
        self.lex_gates = nn.Linear(d, 9, bias=True)
        in_lex = 9 * cfg.lexical_dim
        self.lexical_proj = nn.Linear(in_lex, d, bias=False)
        c_map, s3_map, p3_map, s4_map = build_lexical_token_maps(tokenizer_dir, cfg.vocab_size, cfg.eos_token_id)
        self.register_buffer("canon_id_map", c_map, persistent=True)
        self.register_buffer("morph_suf3_map", s3_map, persistent=True)
        self.register_buffer("morph_pref3_map", p3_map, persistent=True)
        self.register_buffer("morph_suf4_map", s4_map, persistent=True)

        ple_r = int(cfg.lex_ple_rank)
        self.lex_ple_down = nn.Linear(in_lex, ple_r, bias=False) if ple_r > 0 else None
        self.lex_ple_norm = RMSNorm(ple_r, eps=cfg.rms_norm_eps) if ple_r > 0 else None
        self.lex_ple_gates = nn.ModuleList([nn.Linear(d, ple_r, bias=True) for _ in range(cfg.num_hidden_layers - 1)]) if ple_r > 0 else None
        self.lex_ple_ups = nn.ModuleList([nn.Linear(ple_r, d, bias=False) for _ in range(cfg.num_hidden_layers - 1)]) if ple_r > 0 else None

        self.lag1_scale = nn.Parameter(torch.zeros(d)) if cfg.use_lag_emb else None
        self.lag2_scale = nn.Parameter(torch.zeros(d)) if cfg.use_lag_emb else None
        self.rosa0_norm = RMSNorm(d, eps=cfg.rms_norm_eps) if cfg.use_rosa_layer0 else None
        self.rosa0_gate = nn.Linear(d, 1, bias=True) if cfg.use_rosa_layer0 else None
        self.rosa_mid_norm = RMSNorm(d, eps=cfg.rms_norm_eps) if cfg.use_rosa_mid else None
        self.rosa_mid_gate = nn.Linear(d, 1, bias=True) if cfg.use_rosa_mid else None

        self.layers = nn.ModuleList([
            _LexicalCopyMoEBlock(cfg, has_v_res=(cfg.use_value_res and i > 0))
            for i in range(cfg.num_hidden_layers)
        ])
        self.unet_gates = nn.Parameter(torch.zeros(cfg.num_hidden_layers - cfg.num_hidden_layers // 2, d)) if cfg.use_unet_skips else None
        if cfg.engram_layers:
            self.engram_modules: nn.ModuleDict | None = nn.ModuleDict({
                str(li): _EngramModule(
                    d, cfg.engram_buckets, cfg.engram_dim, cfg.engram_conv_k, cfg.engram_dropout, cfg.rms_norm_eps
                )
                for li in cfg.engram_layers
            })
        else:
            self.engram_modules = None
        if cfg.use_morph_emb:
            self.morph_embs: nn.ModuleList | None = nn.ModuleList(
                [nn.Embedding(cfg.vocab_size, cfg.morph_dim) for _ in range(4)]
            )
            self.morph_norm: RMSNorm | None = RMSNorm(4 * cfg.morph_dim, eps=cfg.rms_norm_eps)
            self.morph_proj: nn.Linear | None = nn.Linear(4 * cfg.morph_dim, d, bias=False)
            self.morph_gate: nn.Linear | None = nn.Linear(d, 1, bias=True)
        else:
            self.morph_embs = self.morph_norm = self.morph_proj = self.morph_gate = None
        if cfg.use_readout_skip:
            self.readout_skip_layers: tuple[int, ...] = tuple(
                li for li in (5, 8, 12) if 0 <= li < cfg.num_hidden_layers
            )
            self.readout_skip_norms: nn.ModuleList | None = nn.ModuleList(
                [RMSNorm(d, eps=cfg.rms_norm_eps) for _ in self.readout_skip_layers]
            )
            self.readout_skip_alpha: nn.Parameter | None = nn.Parameter(
                torch.zeros(len(self.readout_skip_layers))
            )
        else:
            self.readout_skip_layers = ()
            self.readout_skip_norms = None
            self.register_parameter("readout_skip_alpha", None)
        self._lex_drop_p = float(cfg.lex_dropout)
        self._resid_drop_p = float(cfg.resid_dropout)
        self._engram_drop_p = float(cfg.engram_dropout)
        self.norm = RMSNorm(d, eps=cfg.rms_norm_eps)

        hc = cfg.copy_heads
        hd_c = cfg.copy_dim // hc
        self.copy_q = nn.Linear(d, 3 * hd_c, bias=False)
        self.copy_q_mid = nn.Linear(d, hd_c, bias=False)
        self.copy_k = nn.Linear(d, 2 * hd_c, bias=False)
        self.copy_k_mid = nn.Linear(d, 2 * hd_c, bias=False)
        self.copy_k_prev = nn.Linear(d, 2 * hd_c, bias=False)
        self.copy_k_mid_prev = nn.Linear(d, 2 * hd_c, bias=False)
        self.copy_mid_norm = RMSNorm(d, eps=cfg.rms_norm_eps)
        self.copy_q_norm = RMSNorm(hd_c, eps=cfg.rms_norm_eps)
        self.copy_k_norm = RMSNorm(hd_c, eps=cfg.rms_norm_eps)
        self.copy_temp_log = nn.Parameter(torch.zeros(hc))
        self.copy_dist_bias = nn.Parameter(torch.zeros(hc, cfg.copy_dist_buckets))
        self.copy_freq_scale = nn.Parameter(torch.zeros(hc))
        self.copy_null_logit = nn.Parameter(torch.full((hc,), -1.0))
        self.copy_lex_bias = nn.Parameter(torch.zeros(hc, 3))

        self.suffix5_discount_raw = nn.Parameter(torch.tensor([1.0, 0.2, -0.5, -1.2, -0.5]))
        self.suffix5_rec_raw = nn.Parameter(torch.full((5,), -0.4328))
        self.gate_proj = nn.Linear(d + 10, 1 + hc + 5, bias=True)
        self.calib_a_raw = nn.Parameter(torch.zeros(())) if cfg.use_logit_calib else None
        self.calib_b = nn.Parameter(torch.zeros(())) if cfg.use_logit_calib else None

        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        pos = torch.arange(cfg.max_position_embeddings, dtype=torch.float32)
        emb = torch.cat([torch.outer(pos, inv_freq), torch.outer(pos, inv_freq)], dim=-1)
        self.register_buffer("rope_cos", emb.cos().unsqueeze(0), persistent=False)
        self.register_buffer("rope_sin", emb.sin().unsqueeze(0), persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, _ReferenceSplineMoE):
                nn.init.normal_(m.gate_weight, mean=0.0, std=0.02)
                nn.init.normal_(m.w_up, mean=0.0, std=0.02)
                nn.init.normal_(m.w_down, mean=0.0, std=0.02)
        nn.init.normal_(self.lexical_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.lex_gates.weight)
        nn.init.constant_(self.lex_gates.bias, -1.5)
        if self.lex_ple_down is not None:
            nn.init.normal_(self.lex_ple_down.weight, mean=0.0, std=0.01)
            for gl, ul in zip(self.lex_ple_gates, self.lex_ple_ups, strict=True):
                nn.init.zeros_(gl.weight)
                nn.init.constant_(gl.bias, -2.0)
                nn.init.normal_(ul.weight, mean=0.0, std=0.01)
        for gate in (self.rosa0_gate, self.rosa_mid_gate):
            if gate is not None:
                nn.init.zeros_(gate.weight)
                nn.init.constant_(gate.bias, -2.0)
        if self.morph_gate is not None:
            nn.init.zeros_(self.morph_gate.weight)
            nn.init.constant_(self.morph_gate.bias, -2.0)
        if self.morph_proj is not None:
            nn.init.normal_(self.morph_proj.weight, mean=0.0, std=0.01)
        if self.engram_modules is not None:
            for em in self.engram_modules.values():
                nn.init.zeros_(em.gate.weight)
                nn.init.constant_(em.gate.bias, -2.0)
                nn.init.normal_(em.proj.weight, mean=0.0, std=0.01)
                for tbl in em.tables:
                    nn.init.normal_(tbl.weight, mean=0.0, std=0.02)
        for layer in self.layers:
            if layer.self_attn.attn_gate is not None:
                nn.init.zeros_(layer.self_attn.attn_gate.weight)
                nn.init.constant_(layer.self_attn.attn_gate.bias, 2.0)
            if layer.canon_a is not None:
                nn.init.zeros_(layer.canon_a.weight)
            if layer.canon_c is not None:
                nn.init.zeros_(layer.canon_c.weight)
            if layer.mlp.shared_gate is not None:
                nn.init.zeros_(layer.mlp.shared_gate.weight)
                nn.init.constant_(layer.mlp.shared_gate.bias, 2.0)
        nn.init.zeros_(self.gate_proj.weight)
        with torch.no_grad():
            self.gate_proj.bias.copy_(torch.tensor([1.5] + [-0.5] * self.cfg.copy_heads + [-1.5] * 5))
        if self.cfg.residual_init_scale:
            res_std = 0.02 / math.sqrt(2 * self.cfg.num_hidden_layers)
            for layer in self.layers:
                nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=res_std)
                nn.init.normal_(layer.mlp.w_down, mean=0.0, std=res_std)
                nn.init.normal_(layer.mlp.shared.w_down.weight, mean=0.0, std=res_std)

    def set_dropout_probs(self, lex_p: float, resid_p: float, engram_p: float | None = None) -> None:
        self._lex_drop_p = float(max(0.0, min(0.99, lex_p)))
        self._resid_drop_p = float(max(0.0, min(0.99, resid_p)))
        for layer in self.layers:
            layer.resid_dropout = self._resid_drop_p
        if engram_p is not None:
            self._engram_drop_p = float(max(0.0, min(0.99, engram_p)))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_and_flops_accounting(self, seq_len: int | None = None) -> dict[str, int]:
        cfg = self.cfg
        d = cfg.hidden_size
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        moe_h = cfg.moe_intermediate_size
        shared_h = cfg.resolved_shared_intermediate_size()
        e, k = cfg.n_routed_experts, cfg.num_experts_per_tok
        t = seq_len or cfg.max_position_embeddings
        n_spline_k = 9 if cfg.ffn_act == "splinekan7" else 7

        p_mat_active = cfg.vocab_size * d
        p_lookup_active = cfg.vocab_size * d if cfg.untied_lm_head else 0
        p_1d_active = d
        n_moe = 0
        n_spline_act = 0
        n_spline_param = 0
        for idx, _layer in enumerate(self.layers):
            p_mat_active += 2 * d * (q_dim + kv_dim)
            if cfg.use_gated_attn:
                p_mat_active += d * q_dim
                p_1d_active += q_dim
            p_1d_active += 2 * d + 2 * cfg.head_dim
            if cfg.use_canon_conv:
                p_mat_active += 2 * (cfg.canon_kernel - 1) * d
            n_moe += 1
            p_mat_active += e * d + 2 * d * (k * moe_h + shared_h)
            n_spline_act += k * moe_h + shared_h
            n_spline_param += moe_h + shared_h
            if cfg.moe_shared_gate:
                p_mat_active += d
                p_1d_active += 1
            if cfg.lex_ple_rank > 0 and idx >= 1:
                p_mat_active += 2 * d * cfg.lex_ple_rank
                p_1d_active += cfg.lex_ple_rank

        n_tabs = 9
        p_mat_active += n_tabs * cfg.lexical_dim * d + d * n_tabs
        p_lookup_active += n_tabs * cfg.lexical_dim
        p_1d_active += n_tabs * cfg.lexical_dim + n_tabs
        if cfg.lex_ple_rank > 0:
            p_mat_active += n_tabs * cfg.lexical_dim * cfg.lex_ple_rank
            p_1d_active += cfg.lex_ple_rank
        if cfg.use_lag_emb:
            p_1d_active += 2 * d
        if cfg.use_rosa_layer0:
            p_mat_active += d
            p_1d_active += d + 1
        if cfg.use_rosa_mid:
            p_mat_active += d
            p_1d_active += d + 1
        if cfg.engram_layers:
            n_et = len(cfg.engram_buckets)
            for _li in cfg.engram_layers:
                p_lookup_active += n_et * cfg.engram_dim
                p_1d_active += n_et * cfg.engram_dim + 1
                p_mat_active += d + (n_et * cfg.engram_dim * d) + (cfg.engram_conv_k - 1) * d
        if cfg.use_morph_emb:
            p_lookup_active += 4 * cfg.morph_dim
            p_1d_active += 4 * cfg.morph_dim + 1
            p_mat_active += 4 * cfg.morph_dim * d + d
        if cfg.use_readout_skip and self.readout_skip_layers:
            p_1d_active += len(self.readout_skip_layers) * (d + 1)

        hd_c = cfg.copy_dim // cfg.copy_heads
        p_mat_active += d * (8 * hd_c) + (d * (4 * hd_c) if cfg.copy_pred_key else 0)
        p_1d_active += d + 2 * hd_c + cfg.copy_heads * cfg.copy_dist_buckets + 3 * cfg.copy_heads + cfg.copy_heads * 3
        p_mat_active += self.gate_proj.in_features * self.gate_proj.out_features
        p_1d_active += self.gate_proj.out_features + 10
        if cfg.use_logit_calib:
            p_1d_active += 2
        if cfg.use_value_res:
            p_1d_active += cfg.num_hidden_layers - 1
        if self.unet_gates is not None:
            p_1d_active += self.unet_gates.numel()
        p_1d_active += n_spline_k * n_spline_param

        total = self.num_parameters()
        active = p_mat_active + p_lookup_active + p_1d_active
        router_reserve = n_moe * (6 * k * d + 512)
        spline_mult = 26 if cfg.ffn_act == "splinekan7" else 20
        spline_reserve = spline_mult * n_spline_act
        copy_attn_flops = 6 * cfg.copy_dim * t
        f_tri = (
            6 * p_mat_active
            + 6 * cfg.num_hidden_layers * q_dim * (t + 1)
            + router_reserve
            + spline_reserve
            + copy_attn_flops
        )
        return {
            "total_params": int(total),
            "active_params": int(active),
            "flops_6n_per_tok": int(6 * active),
            "flops_ftri_per_tok": int(f_tri),
        }

    def _copy_attn(self, h, h_mid, input_ids, doc_ids, mp):
        cfg = self.cfg
        B, T, _ = h.shape
        hc = cfg.copy_heads
        hd_c = cfg.copy_dim // hc
        qf = self.copy_q(h).view(B, T, 3, hd_c)
        qm = self.copy_q_mid(h_mid).view(B, T, 1, hd_c)
        qa = torch.cat([qf[:, :, :2], qm, qf[:, :, 2:3]], dim=2)
        kf = self.copy_k(h).view(B, T, 2, hd_c)
        km = self.copy_k_mid(h_mid).view(B, T, 2, hd_c)
        if T > 1:
            sp = F.pad(doc_ids[:, 1:] == doc_ids[:, :-1], (1, 0), value=False).view(B, T, 1, 1).to(kf.dtype)
            kf = kf + F.pad(self.copy_k_prev(h).view(B, T, 2, hd_c)[:, :-1], (0, 0, 0, 0, 1, 0)) * sp
            km = km + F.pad(self.copy_k_mid_prev(h_mid).view(B, T, 2, hd_c)[:, :-1], (0, 0, 0, 0, 1, 0)) * sp
        ka = torch.cat([kf, km], dim=2)
        qc = self.copy_q_norm(qa).transpose(1, 2).float()
        kc = self.copy_k_norm(ka).transpose(1, 2).float()
        sc = torch.matmul(qc, kc.transpose(-2, -1)) / math.sqrt(hd_c)
        sc = sc * self.copy_temp_log.float().exp().clamp(0.25, 4.0).view(1, hc, 1, 1)
        pos = mp["pos"]
        allowed = mp["allowed"]
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0)
        dist_idx = torch.floor(torch.log2(dist.float() + 1.0)).long().clamp(0, cfg.copy_dist_buckets - 1)
        sc = sc + self.copy_dist_bias.float()[:, dist_idx].unsqueeze(0)
        freq = torch.log1p((mp["same_tok_doc"] & mp["causal"]).sum(dim=-1).float()).view(B, 1, 1, T)
        sc = sc + self.copy_freq_scale.float().view(1, hc, 1, 1) * freq
        if T > 1:
            lb = self.copy_lex_bias.float()
            for oi, mk in enumerate(("m1", "m2", "m3")):
                ms = F.pad(mp[mk][:, :, :-1], (1, 0), value=False) & allowed
                sc = sc + lb[:, oi].view(1, hc, 1, 1) * ms.unsqueeze(1).float()
        sc = sc.masked_fill(~allowed.unsqueeze(1), float("-inf"))
        null_l = self.copy_null_logit.float().view(1, hc, 1, 1).expand(B, hc, T, 1)
        aw = torch.softmax(torch.cat([sc, null_l], dim=-1), dim=-1)
        return aw[..., :T], aw[..., T]

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        router_weights: torch.Tensor | None = None,
        z_loss_scale: float = 1.0,
    ) -> torch.Tensor:
        cfg = self.cfg
        B, T = input_ids.shape
        doc_ids = _make_doc_ids(input_ids, cfg.eos_token_id)
        mp = _match_pack(input_ids, doc_ids, self.canon_id_map)

        x_emb = self.embed_tokens(input_ids)
        x = x_emb
        if self.morph_embs is not None and self.morph_norm is not None and self.morph_proj is not None and self.morph_gate is not None:
            t_idx = input_ids.to(torch.int64)
            m_cat = torch.cat([
                self.morph_embs[0](self.canon_id_map[t_idx].to(torch.int64)),
                self.morph_embs[1](self.morph_pref3_map[t_idx].to(torch.int64)),
                self.morph_embs[2](self.morph_suf3_map[t_idx].to(torch.int64)),
                self.morph_embs[3](self.morph_suf4_map[t_idx].to(torch.int64)),
            ], dim=-1)
            x = x + self.morph_proj(self.morph_norm(m_cat)) * torch.sigmoid(self.morph_gate(x_emb))
        engram_h = None
        if self.engram_modules is not None:
            engram_h = _compute_engram_hashes(
                input_ids, doc_ids, self.canon_id_map, self.morph_suf3_map, self.morph_suf4_map, cfg.engram_buckets
            )
        if self.lag1_scale is not None and self.lag2_scale is not None:
            if T > 1:
                s1 = F.pad(doc_ids[:, 1:] == doc_ids[:, :-1], (1, 0), value=False)
                x = x + self.lag1_scale.to(x.dtype) * F.pad(x_emb[:, :-1], (0, 0, 1, 0)) * s1.unsqueeze(-1).to(x.dtype)
            if T > 2:
                s2 = F.pad(doc_ids[:, 2:] == doc_ids[:, :-2], (2, 0), value=False)
                x = x + self.lag2_scale.to(x.dtype) * F.pad(x_emb[:, :-2], (0, 0, 2, 0)) * s2.unsqueeze(-1).to(x.dtype)

        idxs, valids = _compute_ngram_hashes_v6(
            input_ids, doc_ids, self.canon_id_map, self.morph_suf3_map,
            self.morph_pref3_map, self.morph_suf4_map, cfg.lex_v6_buckets,
        )
        g_lex = torch.sigmoid(self.lex_gates(x_emb))
        lex_cat = torch.cat([
            self.lex_norms[i](self.lex_tables[i](idxs[i])) * valids[i].unsqueeze(-1).to(x.dtype) * g_lex[..., i : i + 1]
            for i in range(9)
        ], dim=-1)
        if self.training and self._lex_drop_p > 0.0:
            lex_cat = F.dropout(lex_cat, p=self._lex_drop_p, training=True)
        x = x + self.lexical_proj(lex_cat)
        u_ple = self.lex_ple_norm(self.lex_ple_down(lex_cat)) if self.lex_ple_down is not None else None

        if self.rosa0_norm is not None and T >= 2:
            mlen = mp["m2"].int() + mp["m3"].int() + mp["m4"].int() + mp["m5"].int() + mp["m6"].int()
            sc = torch.where(mp["m2"], mlen * (T + 1) + mp["pos"].view(1, 1, T), torch.zeros_like(mlen))
            bs, bj = sc.max(dim=-1)
            hr = bs > 0
            sn = torch.where(hr, (bj + 1).clamp_max(T - 1), mp["pos"].unsqueeze(0))
            x = x + self.rosa0_norm(self.embed_tokens(input_ids.gather(1, sn))) * torch.sigmoid(self.rosa0_gate(x)) * hr.unsqueeze(-1).to(x.dtype)

        attn_mask = None
        if cfg.use_doc_mask and not bool((doc_ids == doc_ids[:, :1]).all().item()):
            pos = mp["pos"]
            attn_mask = ((pos.unsqueeze(1) >= pos.unsqueeze(0)).unsqueeze(0) & (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1))).unsqueeze(1)

        cos, sin = self.rope_cos[:, :T, :], self.rope_sin[:, :T, :]
        v0 = h_mid = None
        n_layers = len(self.layers)
        half = n_layers // 2
        skips = []
        ro_sum = None
        for idx, layer in enumerate(self.layers):
            if idx == half:
                h_mid = self.copy_mid_norm(x)
                if self.rosa_mid_norm is not None and T >= 2:
                    mr = mp["m2"].int() + mp["m3"].int() + mp["m4"].int() + mp["m5"].int() + mp["m6"].int()
                    rs = mr * 2 + mp["m2"].int()
                    cs = (mp["cm2"].int() + mp["cm3"].int() + mp["cm4"].int()) * 2
                    bo, am = torch.maximum(rs, cs), mp["m2"] | mp["cm2"]
                    sc = torch.where(am, bo * (T + 1) + mp["pos"].view(1, 1, T), torch.zeros_like(bo))
                    bs, bj = sc.max(dim=-1)
                    hr = bs > 0
                    sn = torch.where(hr, (bj + 1).clamp_max(T - 1), mp["pos"].unsqueeze(0))
                    hc_vec = self.rosa_mid_norm(x).gather(1, sn.unsqueeze(-1).expand(B, T, x.size(-1)))
                    x = x + hc_vec * torch.sigmoid(self.rosa_mid_gate(x)) * hr.unsqueeze(-1).to(x.dtype)
            if idx >= 1 and u_ple is not None:
                x = x + self.lex_ple_ups[idx - 1](u_ple * torch.sigmoid(self.lex_ple_gates[idx - 1](x)))
            if self.unet_gates is not None and idx >= half:
                mirror = n_layers - 1 - idx
                if 0 <= mirror < len(skips):
                    x = x + self.unet_gates[idx - half].to(x.dtype) * skips[mirror]
            if cfg.use_value_res and idx == 0:
                x, v0 = layer(x, cos, sin, doc_ids, attn_mask=attn_mask, return_v=True, router_weights=router_weights)
            else:
                x = layer(x, cos, sin, doc_ids, attn_mask=attn_mask, v0=v0, router_weights=router_weights)
            if self.unet_gates is not None and idx < half:
                skips.append(x)
            if self.engram_modules is not None and str(idx) in self.engram_modules and engram_h is not None:
                x = self.engram_modules[str(idx)](x, engram_h[0], engram_h[1], doc_ids, drop_p=self._engram_drop_p)
            if self.readout_skip_norms is not None and idx in self.readout_skip_layers:
                rsi = self.readout_skip_layers.index(idx)
                ra = self.readout_skip_norms[rsi](x) * self.readout_skip_alpha[rsi].to(x.dtype)
                ro_sum = ra if ro_sum is None else (ro_sum + ra)

        h = self.norm(x)
        if ro_sum is not None:
            h = h + ro_sum
        logits_gen = F.linear(h, self.lm_head.weight).float()
        if self.calib_a_raw is not None:
            logits_gen = logits_gen + F.logsigmoid(0.5 * torch.tanh(self.calib_a_raw.float()) * logits_gen + self.calib_b.float())
        z_loss = None
        if self.training and cfg.z_loss_weight > 0.0 and targets is not None:
            lse = torch.logsumexp(logits_gen, dim=-1)
            vf = (targets != -100).float()
            z_loss = (lse.square() * vf).sum() / vf.sum().clamp_min(1.0)
        p_gen = F.softmax(logits_gen, dim=-1)

        ld = torch.log1p((mp["pos"].unsqueeze(1) - mp["pos"].unsqueeze(0)).clamp_min(0).float()).unsqueeze(0)
        D = F.softplus(self.suffix5_discount_raw.float()) + 1e-4
        alphas = F.softplus(self.suffix5_rec_raw.float())
        branches, feats_l, matched_l = [], [], []
        for k in range(5):
            wo = mp[f"m{k+1}"].float() if k < 4 else (mp["m_skip1"].float() + 2.0 * mp["m5"].float() + 2.0 * mp["m6"].float())
            wk = wo * torch.exp(-alphas[k] * ld)
            ct = wk.sum(dim=-1)
            dn = ct + D[k]
            mk = ct > 0
            branches.append((wk, dn, D[k] / dn))
            matched_l.append(mk)
            feats_l.extend([mk.float(), torch.log1p(ct)])

        hc = cfg.copy_heads
        g_logits = self.gate_proj(torch.cat([h, torch.stack(feats_l, dim=-1).to(h.dtype)], dim=-1)).float()
        matched_5 = torch.stack(matched_l, dim=-1)
        g_logits = torch.cat([
            g_logits[..., : 1 + hc],
            torch.where(matched_5, g_logits[..., 1 + hc : 1 + hc + 5], torch.full_like(g_logits[..., 1 + hc : 1 + hc + 5], float("-inf"))),
        ], dim=-1)
        log_pi = F.log_softmax(g_logits, dim=-1)
        pi = log_pi.exp()
        ac, pn = self._copy_attn(h, h_mid, input_ids, doc_ids, mp)
        pi_gen_eff = pi[..., 0] + (pi[..., 1 : 1 + hc] * pn.transpose(1, 2)).sum(dim=-1)
        for k, (_, _, pnk) in enumerate(branches):
            pi_gen_eff = pi_gen_eff + pi[..., 1 + hc + k] * pnk
        p_mix = pi_gen_eff.unsqueeze(-1) * p_gen
        ic = input_ids.unsqueeze(1).expand(B, T, T)
        for hi in range(hc):
            p_mix = p_mix.scatter_add(2, ic, pi[..., 1 + hi : 2 + hi] * ac[:, hi])
        if T >= 2:
            cont = torch.zeros((B, T), dtype=torch.int64, device=input_ids.device)
            cont[:, :-1] = input_ids[:, 1:]
            isuf = cont.unsqueeze(1).expand(B, T, T)
            for k, (wk, dn, _) in enumerate(branches):
                p_mix = p_mix.scatter_add(2, isuf, (pi[..., 1 + hc + k] / dn).unsqueeze(-1) * wk)
        log_p = torch.log(p_mix.clamp_min(1e-30))
        if targets is None:
            return log_p

        loss = F.cross_entropy(log_p.reshape(-1, cfg.vocab_size), targets.reshape(-1), ignore_index=-100)
        aux_losses = [l.mlp._last_aux_loss for l in self.layers if l.mlp._last_aux_loss is not None]
        if self.training and cfg.moe_aux_weight > 0.0 and aux_losses:
            loss = loss + cfg.moe_aux_weight * torch.stack(aux_losses).mean()
        if self.training and cfg.z_loss_weight > 0.0 and z_loss is not None:
            loss = loss + (cfg.z_loss_weight * float(z_loss_scale)) * z_loss
        if self.training and cfg.suffix_entropy_weight > 0.0:
            has_suf = matched_5.any(dim=-1)
            lp_s = log_pi[..., 1 + hc : 1 + hc + 5]
            safe_lp_s = torch.where(has_suf.unsqueeze(-1), lp_s, torch.zeros_like(lp_s))
            cond_lp = F.log_softmax(safe_lp_s, dim=-1)
            cond_p = torch.where(matched_5, cond_lp.exp(), torch.zeros_like(cond_lp))
            safe_clp = torch.where(matched_5, cond_lp, torch.zeros_like(cond_lp))
            ent_tok = -(cond_p * safe_clp).sum(dim=-1)
            ent_mask = ((targets != -100) & has_suf).float()
            loss = loss - cfg.suffix_entropy_weight * ((ent_tok * ent_mask).sum() / ent_mask.sum().clamp_min(1.0))
        return loss

    @torch.no_grad()
    def finalize_moe_step(self, gamma: float, center_bias: bool = True) -> None:
        for layer in self.layers:
            layer.mlp.finalize_step(gamma=gamma, center_bias=center_bias)

    def export_hf(self, out_dir: str | Path, tokenizer_dir: str | Path, dtype: torch.dtype = torch.bfloat16) -> None:
        from safetensors.torch import save_file

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        cfg = self.cfg
        hf_cfg = {
            "architectures": ["LexicalCopyMoEForCausalLM"],
            "model_type": "lexical_copy_moe",
            "auto_map": {
                "AutoConfig": "configuration_lexical_copy_moe.LexicalCopyMoEHFConfig",
                "AutoModelForCausalLM": "modeling_lexical_copy_moe.LexicalCopyMoEForCausalLM",
            },
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "first_k_dense_replace": cfg.first_k_dense_replace,
            "dense_intermediate_size": cfg.resolved_dense_intermediate_size(),
            "n_routed_experts": cfg.n_routed_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "n_shared_experts": cfg.n_shared_experts,
            "shared_intermediate_size": cfg.resolved_shared_intermediate_size(),
            "ffn_act": cfg.ffn_act,
            "moe_shared_gate": cfg.moe_shared_gate,
            "routed_scaling_factor": cfg.routed_scaling_factor,
            "max_position_embeddings": cfg.max_position_embeddings,
            "rope_theta": cfg.rope_theta,
            "rms_norm_eps": cfg.rms_norm_eps,
            "eos_token_id": cfg.eos_token_id,
            "use_lexical_memory": cfg.use_lexical_memory,
            "lex_mode": cfg.lex_mode,
            "bigram_buckets": cfg.bigram_buckets,
            "trigram_buckets": cfg.trigram_buckets,
            "lex_v3m_buckets": list(cfg.lex_v3m_buckets),
            "lex_v5_buckets": list(cfg.lex_v5_buckets),
            "lex_v6_buckets": list(cfg.lex_v6_buckets),
            "lexical_dim": cfg.lexical_dim,
            "lex_mid_inject": cfg.lex_mid_inject,
            "lex_ple_rank": cfg.lex_ple_rank,
            "use_lag_emb": cfg.use_lag_emb,
            "use_xsa": cfg.use_xsa,
            "use_rosa_layer0": cfg.use_rosa_layer0,
            "use_rosa_mid": cfg.use_rosa_mid,
            "use_doc_mask": cfg.use_doc_mask,
            "use_copy_head": cfg.use_copy_head,
            "copy_dim": cfg.copy_dim,
            "copy_heads": cfg.copy_heads,
            "copy_dist_buckets": cfg.copy_dist_buckets,
            "copy_null_key": cfg.copy_null_key,
            "copy_freq_bias": cfg.copy_freq_bias,
            "copy_multilayer": cfg.copy_multilayer,
            "copy_pred_key": cfg.copy_pred_key,
            "copy_lex_bonus": cfg.copy_lex_bonus,
            "use_suffix_branch": cfg.use_suffix_branch,
            "suffix_mode": cfg.suffix_mode,
            "use_value_res": cfg.use_value_res,
            "use_gated_attn": cfg.use_gated_attn,
            "use_canon_conv": cfg.use_canon_conv,
            "canon_kernel": cfg.canon_kernel,
            "use_unet_skips": cfg.use_unet_skips,
            "untied_lm_head": cfg.untied_lm_head,
            "use_logit_calib": cfg.use_logit_calib,
            "engram_layers": list(cfg.engram_layers),
            "engram_buckets": list(cfg.engram_buckets),
            "engram_dim": cfg.engram_dim,
            "engram_conv_k": cfg.engram_conv_k,
            "use_morph_emb": cfg.use_morph_emb,
            "morph_dim": cfg.morph_dim,
            "use_readout_skip": cfg.use_readout_skip,
            "tie_word_embeddings": not cfg.untied_lm_head,
            "torch_dtype": "float32",
        }
        (out_path / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")
        (out_path / "configuration_lexical_copy_moe.py").write_text(_EXPORT_CONFIG_PY, encoding="utf-8")
        (out_path / "modeling_lexical_copy_moe.py").write_text(_EXPORT_MODELING_PY, encoding="utf-8")
        keep_fp32 = (
            "e_score_correction_bias", "gate_weight", "norm", "spline_coeff", "canon_",
            "unet_gates", "copy_", "gate_proj", "suffix", "v_res_alpha", "lex_mid_gate",
            "lex_gates", "lex_ple_gate", "rosa", "shared_gate", "lag1_scale", "lag2_scale", "calib_",
            "readout_skip", "morph_gate", ".gate.",
        )
        state = {}
        for k, v in self.state_dict().items():
            if "step_expert_counts" in k or k in ("rope_cos", "rope_sin"):
                continue
            if k in ("canon_id_map", "morph_suf3_map", "morph_pref3_map", "morph_suf4_map"):
                state[k] = v.detach().cpu().to(torch.int32).contiguous()
            elif any(s in k for s in keep_fp32):
                state[k] = v.detach().cpu().to(torch.float32).contiguous()
            else:
                state[k] = v.detach().cpu().to(dtype).contiguous()
        save_file(state, str(out_path / "model.safetensors"), metadata={"format": "pt"})
        _save_official_tokenizer(tokenizer_dir, out_path)


_EXPORT_CONFIG_PY = '"""HuggingFace configuration for LexicalCopyMoE (standard PyTorch, self-contained)."""\n\nfrom transformers import PretrainedConfig\n\n\nclass LexicalCopyMoEHFConfig(PretrainedConfig):\n    model_type = "lexical_copy_moe"\n\n    def __init__(\n        self,\n        vocab_size=16384,\n        hidden_size=512,\n        num_hidden_layers=12,\n        num_attention_heads=8,\n        num_key_value_heads=2,\n        head_dim=64,\n        first_k_dense_replace=0,\n        dense_intermediate_size=1024,\n        n_routed_experts=32,\n        num_experts_per_tok=2,\n        moe_intermediate_size=512,\n        n_shared_experts=1,\n        shared_intermediate_size=512,\n        ffn_act="swiglu",\n        moe_shared_gate=False,\n        routed_scaling_factor=1.0,\n        max_position_embeddings=1000,\n        rope_theta=10000.0,\n        rms_norm_eps=1e-5,\n        eos_token_id=1,\n        use_lexical_memory=True,\n        lex_mode="v2",\n        bigram_buckets=65536,\n        trigram_buckets=65536,\n        lex_v3m_buckets=None,\n        lex_v5_buckets=None,\n        lex_v6_buckets=None,\n        lexical_dim=64,\n        lex_mid_inject=False,\n        lex_ple_rank=0,\n        use_lag_emb=False,\n        use_xsa=False,\n        use_memory_mosaics=False,\n        use_rosa_layer0=False,\n        use_rosa_mid=False,\n        use_doc_mask=True,\n        use_copy_head=True,\n        copy_dim=64,\n        copy_heads=1,\n        copy_dist_buckets=0,\n        copy_null_key=False,\n        copy_freq_bias=False,\n        copy_multilayer=False,\n        copy_pred_key=False,\n        copy_lex_bonus=False,\n        use_suffix_branch=True,\n        suffix_mode="v2",\n        use_value_res=False,\n        use_gated_attn=False,\n        use_canon_conv=False,\n        canon_kernel=4,\n        use_unet_skips=False,\n        untied_lm_head=False,\n        use_logit_calib=False,\n        copy_induction_head=False,\n        engram_layers=None,\n        engram_buckets=None,\n        engram_dim=32,\n        engram_conv_k=4,\n        use_morph_emb=False,\n        morph_dim=48,\n        use_readout_skip=False,\n        use_corpus_memory=False,\n        corpus_orders=None,\n        corpus_top_ks=None,\n        corpus_discounts=None,\n        corpus_use_bpe_mask=False,\n        corpus_bpe_penalty=0.0,\n        corpus_use_bayes_filter=False,\n        corpus_bayes_gamma=0.98,\n        corpus_bayes_shifts=None,\n        corpus_gate_hidden=64,\n        corpus_table_shapes=None,\n        tie_word_embeddings=True,\n        **kwargs,\n    ):\n        super().__init__(\n            eos_token_id=eos_token_id,\n            tie_word_embeddings=tie_word_embeddings,\n            **kwargs,\n        )\n        self.vocab_size = vocab_size\n        self.hidden_size = hidden_size\n        self.num_hidden_layers = num_hidden_layers\n        self.num_attention_heads = num_attention_heads\n        self.num_key_value_heads = num_key_value_heads\n        self.head_dim = head_dim\n        self.first_k_dense_replace = first_k_dense_replace\n        self.dense_intermediate_size = dense_intermediate_size\n        self.n_routed_experts = n_routed_experts\n        self.num_experts_per_tok = num_experts_per_tok\n        self.moe_intermediate_size = moe_intermediate_size\n        self.n_shared_experts = n_shared_experts\n        self.shared_intermediate_size = shared_intermediate_size\n        self.ffn_act = ffn_act\n        self.moe_shared_gate = moe_shared_gate\n        self.routed_scaling_factor = routed_scaling_factor\n        self.max_position_embeddings = max_position_embeddings\n        self.rope_theta = rope_theta\n        self.rms_norm_eps = rms_norm_eps\n        self.use_lexical_memory = use_lexical_memory\n        self.lex_mode = lex_mode\n        self.bigram_buckets = bigram_buckets\n        self.trigram_buckets = trigram_buckets\n        self.lex_v3m_buckets = list(lex_v3m_buckets) if lex_v3m_buckets is not None else [131071, 131063, 131059, 131041]\n        self.lex_v5_buckets = list(lex_v5_buckets) if lex_v5_buckets is not None else [262139, 262133, 262127, 262121, 262111, 262109, 262099, 262079]\n        self.lex_v6_buckets = list(lex_v6_buckets) if lex_v6_buckets is not None else [262139, 262133, 262127, 262121, 262111, 262109, 262099, 262079, 262069]\n        self.lexical_dim = lexical_dim\n        self.lex_mid_inject = lex_mid_inject\n        self.lex_ple_rank = lex_ple_rank\n        self.use_lag_emb = use_lag_emb\n        self.use_xsa = use_xsa\n        self.use_memory_mosaics = use_memory_mosaics\n        self.use_rosa_layer0 = use_rosa_layer0\n        self.use_rosa_mid = use_rosa_mid\n        self.use_doc_mask = use_doc_mask\n        self.use_copy_head = use_copy_head\n        self.copy_dim = copy_dim\n        self.copy_heads = copy_heads\n        self.copy_dist_buckets = copy_dist_buckets\n        self.copy_null_key = copy_null_key\n        self.copy_freq_bias = copy_freq_bias\n        self.copy_multilayer = copy_multilayer\n        self.copy_pred_key = copy_pred_key\n        self.copy_lex_bonus = copy_lex_bonus\n        self.use_suffix_branch = use_suffix_branch\n        self.suffix_mode = suffix_mode\n        self.use_value_res = use_value_res\n        self.use_gated_attn = use_gated_attn\n        self.use_canon_conv = use_canon_conv\n        self.canon_kernel = canon_kernel\n        self.use_unet_skips = use_unet_skips\n        self.untied_lm_head = untied_lm_head\n        self.use_logit_calib = use_logit_calib\n        self.copy_induction_head = copy_induction_head\n        self.engram_layers = list(engram_layers) if engram_layers is not None else []\n        self.engram_buckets = list(engram_buckets) if engram_buckets is not None else [65521, 65519, 65497, 65479, 65449, 65447]\n        self.engram_dim = engram_dim\n        self.engram_conv_k = engram_conv_k\n        self.use_morph_emb = use_morph_emb\n        self.morph_dim = morph_dim\n        self.use_readout_skip = use_readout_skip\n        self.use_corpus_memory = bool(use_corpus_memory)\n        self.corpus_orders = list(corpus_orders) if corpus_orders is not None else [3, 4, 5, 6, 7, 10, 16]\n        self.corpus_top_ks = list(corpus_top_ks) if corpus_top_ks is not None else [12, 8, 6, 4, 4, 2, 2]\n        self.corpus_discounts = list(corpus_discounts) if corpus_discounts is not None else [0.5] * len(self.corpus_orders)\n        self.corpus_use_bpe_mask = bool(corpus_use_bpe_mask)\n        self.corpus_bpe_penalty = float(corpus_bpe_penalty)\n        self.corpus_use_bayes_filter = bool(corpus_use_bayes_filter)\n        self.corpus_bayes_gamma = float(corpus_bayes_gamma)\n        self.corpus_bayes_shifts = list(corpus_bayes_shifts) if corpus_bayes_shifts is not None else [-1.5, -0.75, 0.0, 0.75, 1.5]\n        self.corpus_gate_hidden = int(corpus_gate_hidden)\n        self.corpus_table_shapes = dict(corpus_table_shapes) if corpus_table_shapes is not None else {}\n'

_EXPORT_MODELING_PY = '"""Minimal standard-PyTorch HuggingFace model for LexicalCopyMoE."""\n\nimport math\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom transformers import PreTrainedModel\nfrom transformers.modeling_outputs import CausalLMOutputWithPast\n\nfrom .configuration_lexical_copy_moe import LexicalCopyMoEHFConfig\n\n\nclass RMSNorm(nn.Module):\n    def __init__(self, dim, eps=1e-5):\n        super().__init__()\n        self.eps = eps\n        self.weight = nn.Parameter(torch.ones(dim))\n\n    def forward(self, x):\n        orig = x.dtype\n        xf = x.float()\n        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)\n        return (y * self.weight.float()).to(orig)\n\n\ndef _rotate_half(x):\n    x1, x2 = x.chunk(2, dim=-1)\n    return torch.cat((-x2, x1), dim=-1)\n\n\ndef _apply_rope(q, k, cos, sin):\n    c = cos.unsqueeze(1).to(q.dtype)\n    s = sin.unsqueeze(1).to(q.dtype)\n    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)\n\n\ndef _make_doc_ids(input_ids, eos_token_id):\n    return (input_ids == eos_token_id).cumsum(dim=1)\n\n\ndef _hash_pair(a, b, p_a, bucket, valid):\n    x = a * p_a + b * 16777619\n    h = ((x ^ (x >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF\n    return torch.where(valid, h % bucket, torch.zeros_like(h))\n\n\ndef _ngram_hashes(input_ids, doc_ids, bigram_buckets, trigram_buckets):\n    B, T = input_ids.shape\n    dev = input_ids.device\n    t0 = input_ids.to(torch.int64)\n    z = torch.zeros((B, 1), dtype=torch.int64, device=dev)\n    t1 = torch.cat([z, t0[:, :-1]], dim=1) if T > 1 else z\n    t2 = torch.cat([z, z, t0[:, :-2]], dim=1) if T > 2 else torch.zeros_like(t0)\n    zd = torch.full((B, 1), -1, dtype=doc_ids.dtype, device=dev)\n    d1 = torch.cat([zd, doc_ids[:, :-1]], dim=1) if T > 1 else zd\n    d2 = torch.cat([zd, zd, doc_ids[:, :-2]], dim=1) if T > 2 else torch.full_like(doc_ids, -1)\n    v2 = d1 == doc_ids\n    v3 = (d2 == doc_ids) & v2\n    i2 = _hash_pair(t1, t0, 131071, bigram_buckets, v2)\n    x3 = t2 * 65537 + t1 * 131071 + t0 * 16777619\n    h3 = ((x3 ^ (x3 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF\n    i3 = torch.where(v3, h3 % trigram_buckets, torch.zeros_like(h3))\n    return i2, v2, i3, v3\n\n\ndef _ngram_hashes_v3m(input_ids, doc_ids, canon_id_map, morph_suf3_map, buckets):\n    B, T = input_ids.shape\n    dev = input_ids.device\n    t0 = input_ids.to(torch.int64)\n    c0 = canon_id_map[t0].to(torch.int64)\n    m0 = morph_suf3_map[t0].to(torch.int64)\n    z = torch.zeros((B, 1), dtype=torch.int64, device=dev)\n    t1 = torch.cat([z, t0[:, :-1]], dim=1) if T > 1 else z\n    c1 = torch.cat([z, c0[:, :-1]], dim=1) if T > 1 else z\n    c2 = torch.cat([z, z, c0[:, :-2]], dim=1) if T > 2 else torch.zeros_like(c0)\n    m1 = torch.cat([z, m0[:, :-1]], dim=1) if T > 1 else z\n    zd = torch.full((B, 1), -1, dtype=doc_ids.dtype, device=dev)\n    d1 = torch.cat([zd, doc_ids[:, :-1]], dim=1) if T > 1 else zd\n    d2 = torch.cat([zd, zd, doc_ids[:, :-2]], dim=1) if T > 2 else torch.full_like(doc_ids, -1)\n    v2 = d1 == doc_ids\n    v3 = (d2 == doc_ids) & v2\n    ir2 = _hash_pair(t1, t0, 131071, buckets[0], v2)\n    ic2 = _hash_pair(c1, c0, 131063, buckets[1], v2)\n    xc3 = c2 * 65537 + c1 * 131059 + c0 * 16777619\n    ic3 = torch.where(v3, (((xc3 ^ (xc3 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[2], 0)\n    im2 = _hash_pair(m1, m0, 131041, buckets[3], v2)\n    return ir2, ic2, ic3, im2, v2, v3\n\n\ndef _ngram_hashes_v5(input_ids, doc_ids, canon_id_map, morph_suf3_map, morph_pref3_map, buckets):\n    B, T = input_ids.shape\n    dev = input_ids.device\n    t0 = input_ids.to(torch.int64)\n    c0 = canon_id_map[t0].to(torch.int64)\n    ms0 = morph_suf3_map[t0].to(torch.int64)\n    mp0 = morph_pref3_map[t0].to(torch.int64)\n    z = torch.zeros((B, 1), dtype=torch.int64, device=dev)\n    t1 = torch.cat([z, t0[:, :-1]], dim=1) if T > 1 else z\n    t2 = torch.cat([z, z, t0[:, :-2]], dim=1) if T > 2 else torch.zeros_like(t0)\n    c1 = torch.cat([z, c0[:, :-1]], dim=1) if T > 1 else z\n    c2 = torch.cat([z, z, c0[:, :-2]], dim=1) if T > 2 else torch.zeros_like(c0)\n    c3 = torch.cat([z, z, z, c0[:, :-3]], dim=1) if T > 3 else torch.zeros_like(c0)\n    ms1 = torch.cat([z, ms0[:, :-1]], dim=1) if T > 1 else z\n    mp1 = torch.cat([z, mp0[:, :-1]], dim=1) if T > 1 else z\n    zd = torch.full((B, 1), -1, dtype=doc_ids.dtype, device=dev)\n    d1 = torch.cat([zd, doc_ids[:, :-1]], dim=1) if T > 1 else zd\n    d2 = torch.cat([zd, zd, doc_ids[:, :-2]], dim=1) if T > 2 else torch.full_like(doc_ids, -1)\n    d3 = torch.cat([zd, zd, zd, doc_ids[:, :-3]], dim=1) if T > 3 else torch.full_like(doc_ids, -1)\n    v2 = d1 == doc_ids\n    v3 = (d2 == doc_ids) & v2\n    v4 = (d3 == doc_ids) & v3\n    ir2 = _hash_pair(t1, t0, 131071, buckets[0], v2)\n    xr3 = t2 * 65537 + t1 * 131071 + t0 * 16777619\n    ir3 = torch.where(v3, (((xr3 ^ (xr3 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[1], 0)\n    ic2 = _hash_pair(c1, c0, 131063, buckets[2], v2)\n    xc3 = c2 * 65537 + c1 * 131059 + c0 * 16777619\n    ic3 = torch.where(v3, (((xc3 ^ (xc3 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[3], 0)\n    xc4 = c3 * 32749 + c2 * 65521 + c1 * 131059 + c0 * 16777619\n    ic4 = torch.where(v4, (((xc4 ^ (xc4 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[4], 0)\n    ics2 = _hash_pair(c2, c0, 131023, buckets[5], v3)\n    ims2 = _hash_pair(ms1, ms0, 131041, buckets[6], v2)\n    ips2 = _hash_pair(mp1, ms0, 131011, buckets[7], v2)\n    return [ir2, ir3, ic2, ic3, ic4, ics2, ims2, ips2], [v2, v3, v2, v3, v4, v3, v2, v2]\n\n\ndef _ngram_hashes_v6(input_ids, doc_ids, canon_id_map, morph_suf3_map, morph_pref3_map, morph_suf4_map, buckets):\n    idxs, valids = _ngram_hashes_v5(input_ids, doc_ids, canon_id_map, morph_suf3_map, morph_pref3_map, buckets[:8])\n    B, T = input_ids.shape\n    dev = input_ids.device\n    t0 = input_ids.to(torch.int64)\n    m4_0 = morph_suf4_map[t0].to(torch.int64)\n    z = torch.zeros((B, 1), dtype=torch.int64, device=dev)\n    m4_1 = torch.cat([z, m4_0[:, :-1]], dim=1) if T > 1 else z\n    v2 = valids[0]\n    im4 = _hash_pair(m4_1, m4_0, 130999, buckets[8], v2)\n    idxs.append(im4)\n    valids.append(v2)\n    return idxs, valids\n\n\ndef _match_pack(input_ids, doc_ids, canon_id_map=None, need_canon=False, need_high_order=True):\n    B, T = input_ids.shape\n    dev = input_ids.device\n    pos = torch.arange(T, device=dev)\n    strict_past = pos.unsqueeze(1) > pos.unsqueeze(0)\n    causal = (pos.unsqueeze(1) >= pos.unsqueeze(0)).unsqueeze(0)\n    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)\n    allowed = causal & same_doc\n    same_tok_doc = (input_ids.unsqueeze(2) == input_ids.unsqueeze(1)) & same_doc\n    m1 = same_tok_doc & strict_past.unsqueeze(0)\n    dp1 = torch.zeros((B, T), dtype=torch.bool, device=dev)\n    if T > 1:\n        dp1[:, 1:] = doc_ids[:, 1:] == doc_ids[:, :-1]\n    dp2 = torch.zeros((B, T), dtype=torch.bool, device=dev)\n    if T > 2:\n        dp2[:, 2:] = doc_ids[:, 2:] == doc_ids[:, :-2]\n\n    def _sh(pm):\n        if T < 2:\n            return torch.zeros_like(pm)\n        return pm & F.pad(pm[:, :-1, :-1], (1, 0, 1, 0), value=False) & dp1.unsqueeze(2)\n\n    m2 = _sh(m1)\n    m3 = _sh(m2)\n    m4 = _sh(m3)\n    m5 = _sh(m4) if need_high_order else None\n    m6 = _sh(m5) if need_high_order else None\n    m_skip1 = (m1 & F.pad(m1[:, :-2, :-2], (2, 0, 2, 0), value=False) & dp2.unsqueeze(2)) if (need_high_order and T > 2) else (torch.zeros_like(m1) if need_high_order else None)\n    cm2 = cm3 = cm4 = None\n    if need_canon and canon_id_map is not None:\n        c = canon_id_map[input_ids.to(torch.int64)]\n        cm1 = (c.unsqueeze(2) == c.unsqueeze(1)) & same_doc & strict_past.unsqueeze(0)\n        cm2 = _sh(cm1)\n        cm3 = _sh(cm2)\n        cm4 = _sh(cm3)\n    return dict(pos=pos, causal=causal, allowed=allowed, same_tok_doc=same_tok_doc, m1=m1, m2=m2, m3=m3, m4=m4, m5=m5, m6=m6, m_skip1=m_skip1, cm2=cm2, cm3=cm3, cm4=cm4)\n\n\ndef _apply_spline_kan5(x, coeff):\n    xf = x.float()\n    cf = coeff.float()\n    y = (\n        cf[0] * xf + cf[1] * xf.square()\n        + cf[2] * F.relu(xf + 2.0).square() + cf[3] * F.relu(xf + 1.0).square()\n        + cf[4] * F.relu(xf).square() + cf[5] * F.relu(xf - 1.0).square()\n        + cf[6] * F.relu(xf - 2.0).square()\n    )\n    return y.to(x.dtype)\n\n\ndef _apply_spline_kan7(x, coeff):\n    xf = x.float()\n    cf = coeff.float()\n    y = (\n        cf[0] * xf + cf[1] * xf.square()\n        + cf[2] * F.relu(xf + 3.0).square() + cf[3] * F.relu(xf + 2.0).square()\n        + cf[4] * F.relu(xf + 1.0).square() + cf[5] * F.relu(xf).square()\n        + cf[6] * F.relu(xf - 1.0).square() + cf[7] * F.relu(xf - 2.0).square()\n        + cf[8] * F.relu(xf - 3.0).square()\n    )\n    return y.to(x.dtype)\n\n\ndef _apply_spline(x, coeff, act_kind):\n    return _apply_spline_kan7(x, coeff) if act_kind == "splinekan7" else _apply_spline_kan5(x, coeff)\n\n\nclass CausalCanonConv(nn.Module):\n    def __init__(self, d, k=4):\n        super().__init__()\n        self.k = int(k)\n        self.weight = nn.Parameter(torch.zeros(self.k - 1, d))\n\n    def forward(self, x, doc_ids):\n        T = x.size(1)\n        out = x\n        w = self.weight.to(x.dtype)\n        for s in range(1, self.k):\n            if T <= s:\n                break\n            x_prev = F.pad(x[:, :-s, :], (0, 0, s, 0))\n            same = F.pad(doc_ids[:, s:] == doc_ids[:, :-s], (s, 0), value=False)\n            out = out + w[s - 1] * x_prev * same.unsqueeze(-1).to(x.dtype)\n        return out\n\n\ndef _compute_engram_hashes(input_ids, doc_ids, canon_id_map, morph_suf3_map, morph_suf4_map, buckets):\n    B, T = input_ids.shape\n    dev = input_ids.device\n    t0 = input_ids.to(torch.int64)\n    c0 = canon_id_map[t0].to(torch.int64)\n    ms0 = morph_suf3_map[t0].to(torch.int64)\n    m4_0 = morph_suf4_map[t0].to(torch.int64)\n    z = torch.zeros((B, 1), dtype=torch.int64, device=dev)\n    t1 = torch.cat([z, t0[:, :-1]], dim=1) if T > 1 else z\n    t2 = torch.cat([z, z, t0[:, :-2]], dim=1) if T > 2 else torch.zeros_like(t0)\n    c1 = torch.cat([z, c0[:, :-1]], dim=1) if T > 1 else z\n    c2 = torch.cat([z, z, c0[:, :-2]], dim=1) if T > 2 else torch.zeros_like(c0)\n    ms1 = torch.cat([z, ms0[:, :-1]], dim=1) if T > 1 else z\n    m4_1 = torch.cat([z, m4_0[:, :-1]], dim=1) if T > 1 else z\n    zd = torch.full((B, 1), -1, dtype=doc_ids.dtype, device=dev)\n    d1 = torch.cat([zd, doc_ids[:, :-1]], dim=1) if T > 1 else zd\n    d2 = torch.cat([zd, zd, doc_ids[:, :-2]], dim=1) if T > 2 else torch.full_like(doc_ids, -1)\n    v2 = d1 == doc_ids\n    v3 = (d2 == doc_ids) & v2\n    i0 = _hash_pair(t1, t0, 131071, buckets[0], v2)\n    x1 = t2 * 65537 + t1 * 131071 + t0 * 16777619\n    i1 = torch.where(v3, (((x1 ^ (x1 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[1], 0)\n    i2 = _hash_pair(c1, c0, 131063, buckets[2], v2)\n    x3 = c2 * 65537 + c1 * 131059 + c0 * 16777619\n    i3 = torch.where(v3, (((x3 ^ (x3 >> 13)) * 1000003) & 0x7FFFFFFFFFFFFFFF) % buckets[3], 0)\n    i4 = _hash_pair(ms1, ms0, 131041, buckets[4], v2)\n    i5 = _hash_pair(m4_1, m4_0, 130999, buckets[5], v2)\n    return [i0, i1, i2, i3, i4, i5], [v2, v3, v2, v3, v2, v2]\n\n\nclass EngramModule(nn.Module):\n    def __init__(self, d, buckets, engram_dim=32, conv_k=4, eps=1e-5):\n        super().__init__()\n        self.n_tables = len(buckets)\n        self.tables = nn.ModuleList([nn.Embedding(b, engram_dim) for b in buckets])\n        self.norms = nn.ModuleList([RMSNorm(engram_dim, eps=eps) for _ in buckets])\n        self.gate = nn.Linear(d, 1, bias=True)\n        self.proj = nn.Linear(self.n_tables * engram_dim, d, bias=False)\n        self.conv = CausalCanonConv(d, k=conv_k)\n\n    def forward(self, x, idxs, valids, doc_ids):\n        e = torch.cat([self.norms[i](self.tables[i](idxs[i])) * valids[i].unsqueeze(-1).to(x.dtype) for i in range(self.n_tables)], dim=-1)\n        return x + self.conv(self.proj(e) * torch.sigmoid(self.gate(x)), doc_ids)\n\n\nclass SwiGLU(nn.Module):\n    def __init__(self, d, h):\n        super().__init__()\n        self.h = h\n        self.w_gate_up = nn.Linear(d, 2 * h, bias=False)\n        self.w_down = nn.Linear(h, d, bias=False)\n\n    def forward(self, x):\n        g, u = self.w_gate_up(x).split(self.h, dim=-1)\n        return self.w_down(F.silu(g) * u)\n\n\nclass SplineFFN(nn.Module):\n    def __init__(self, d, h, act_kind="splinekan5"):\n        super().__init__()\n        self.act_kind = act_kind\n        self.w_up = nn.Linear(d, h, bias=False)\n        self.w_down = nn.Linear(h, d, bias=False)\n        n_k = 9 if act_kind == "splinekan7" else 7\n        coeff = torch.zeros(n_k, h, dtype=torch.float32)\n        coeff[5 if act_kind == "splinekan7" else 4].fill_(1.0)\n        self.spline_coeff = nn.Parameter(coeff)\n\n    def forward(self, x):\n        return self.w_down(_apply_spline(self.w_up(x), self.spline_coeff, self.act_kind))\n\n\nclass ReferenceMoE(nn.Module):\n    def __init__(self, cfg):\n        super().__init__()\n        self.d = cfg.hidden_size\n        self.moe_h = cfg.moe_intermediate_size\n        self.n_experts = cfg.n_routed_experts\n        self.top_k = cfg.num_experts_per_tok\n        self.routed_scaling_factor = cfg.routed_scaling_factor\n        self.gate_weight = nn.Parameter(torch.empty(self.n_experts, self.d, dtype=torch.float32))\n        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_experts, dtype=torch.float32))\n        self.w_gate_up = nn.Parameter(torch.empty(self.n_experts, self.d, 2 * self.moe_h))\n        self.w_down = nn.Parameter(torch.empty(self.n_experts, self.moe_h, self.d))\n        self.shared = SwiGLU(self.d, self.moe_h * cfg.n_shared_experts)\n\n    def forward(self, x):\n        orig = x.shape\n        xf = x.reshape(-1, self.d).float()\n        scores = torch.sigmoid(F.linear(xf, self.gate_weight.float()))\n        topk_idx = torch.topk(scores + self.e_score_correction_bias.float().unsqueeze(0), k=self.top_k, dim=-1, sorted=False)[1]\n        topk_w = scores.gather(1, topk_idx)\n        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scaling_factor\n        out = torch.zeros_like(xf)\n        w_gu = self.w_gate_up.float()\n        w_dn = self.w_down.float()\n        for ei in range(self.n_experts):\n            tok_m, slot = torch.where(topk_idx == ei)\n            if tok_m.numel() == 0:\n                continue\n            gu = xf[tok_m] @ w_gu[ei]\n            g, u = gu.split(self.moe_h, dim=-1)\n            ye = (F.silu(g) * u) @ w_dn[ei]\n            out.index_add_(0, tok_m, ye * topk_w[tok_m, slot].unsqueeze(-1))\n        return out.to(x.dtype).reshape(orig) + self.shared(x)\n\n\nclass ReferenceSplineMoE(nn.Module):\n    def __init__(self, cfg):\n        super().__init__()\n        self.d = cfg.hidden_size\n        self.moe_h = cfg.moe_intermediate_size\n        self.n_experts = cfg.n_routed_experts\n        self.top_k = cfg.num_experts_per_tok\n        self.routed_scaling_factor = cfg.routed_scaling_factor\n        self.act_kind = getattr(cfg, "ffn_act", "splinekan5")\n        self.gate_weight = nn.Parameter(torch.empty(self.n_experts, self.d, dtype=torch.float32))\n        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_experts, dtype=torch.float32))\n        self.w_up = nn.Parameter(torch.empty(self.n_experts, self.d, self.moe_h))\n        self.w_down = nn.Parameter(torch.empty(self.n_experts, self.moe_h, self.d))\n        n_k = 9 if self.act_kind == "splinekan7" else 7\n        coeff = torch.zeros(n_k, self.moe_h, dtype=torch.float32)\n        coeff[5 if self.act_kind == "splinekan7" else 4].fill_(1.0)\n        self.spline_coeff = nn.Parameter(coeff)\n        shared_h = getattr(cfg, "shared_intermediate_size", 0) or (self.moe_h * cfg.n_shared_experts)\n        self.shared = SplineFFN(self.d, shared_h, act_kind=self.act_kind)\n        self.shared_gate = nn.Linear(self.d, 1, bias=True) if getattr(cfg, "moe_shared_gate", False) else None\n\n    def forward(self, x):\n        orig = x.shape\n        xf = x.reshape(-1, self.d).float()\n        scores = torch.sigmoid(F.linear(xf, self.gate_weight.float()))\n        topk_idx = torch.topk(scores + self.e_score_correction_bias.float().unsqueeze(0), k=self.top_k, dim=-1, sorted=False)[1]\n        topk_w = scores.gather(1, topk_idx)\n        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scaling_factor\n        out = torch.zeros_like(xf)\n        wu = self.w_up.float()\n        wd = self.w_down.float()\n        for ei in range(self.n_experts):\n            tok_m, slot = torch.where(topk_idx == ei)\n            if tok_m.numel() == 0:\n                continue\n            he = _apply_spline(xf[tok_m] @ wu[ei], self.spline_coeff, self.act_kind)\n            ye = he @ wd[ei]\n            out.index_add_(0, tok_m, ye * topk_w[tok_m, slot].unsqueeze(-1))\n        shared_out = self.shared(x)\n        if self.shared_gate is not None:\n            shared_out = shared_out * torch.sigmoid(self.shared_gate(x))\n        return out.to(x.dtype).reshape(orig) + shared_out\n\n\nclass Attention(nn.Module):\n    def __init__(self, cfg, has_v_res=False):\n        super().__init__()\n        self.n_q = cfg.num_attention_heads\n        self.n_kv = cfg.num_key_value_heads\n        self.head_dim = cfg.head_dim\n        self.q_dim = self.n_q * self.head_dim\n        self.kv_dim = self.n_kv * self.head_dim\n        self.use_xsa = getattr(cfg, "use_xsa", False)\n        self.use_memory_mosaics = getattr(cfg, "use_memory_mosaics", False)\n        self.wqkv = nn.Linear(cfg.hidden_size, self.q_dim + 2 * self.kv_dim, bias=False)\n        self.o_proj = nn.Linear(self.q_dim, cfg.hidden_size, bias=False)\n        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)\n        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)\n        self.attn_gate = nn.Linear(cfg.hidden_size, self.q_dim, bias=True) if getattr(cfg, "use_gated_attn", False) else None\n        if has_v_res:\n            self.v_res_alpha = nn.Parameter(torch.zeros(1))\n        else:\n            self.register_parameter("v_res_alpha", None)\n        if self.use_memory_mosaics:\n            self.mosaic_key_logit = nn.Parameter(torch.full((1,), -2.0))\n        else:\n            self.register_parameter("mosaic_key_logit", None)\n\n    def forward(self, x, cos, sin, attn_mask=None, v0=None, return_v=False, same_prev=None):\n        B, T, _ = x.shape\n        q, k, v = self.wqkv(x).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)\n        q = self.q_norm(q.view(B, T, self.n_q, self.head_dim)).transpose(1, 2)\n        k = self.k_norm(k.view(B, T, self.n_kv, self.head_dim)).transpose(1, 2)\n        v = v.view(B, T, self.n_kv, self.head_dim).transpose(1, 2)\n        if self.mosaic_key_logit is not None and T > 1:\n            k_last = k[:, -1:, :, :]\n            k_prev = F.pad(k_last[:, :, :-1, :], (0, 0, 1, 0))\n            alpha = torch.sigmoid(self.mosaic_key_logit).to(k.dtype)\n            if same_prev is not None:\n                alpha = alpha * same_prev.unsqueeze(1).unsqueeze(-1).to(k.dtype)\n            k_last_mix = (1.0 - alpha) * k_last + alpha * k_prev\n            k = torch.cat([k[:, :-1, :, :], k_last_mix], dim=1) if self.n_kv > 1 else k_last_mix\n        v_raw = v if return_v else None\n        if v0 is not None and self.v_res_alpha is not None:\n            v = v + self.v_res_alpha.to(v.dtype) * v0\n        q, k = _apply_rope(q, k, cos, sin)\n        if attn_mask is not None:\n            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=(self.n_kv != self.n_q))\n        else:\n            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.n_kv != self.n_q))\n        if self.use_xsa:\n            ve = v.repeat_interleave(self.n_q // self.n_kv, dim=1) if self.n_kv != self.n_q else v\n            u = F.normalize(ve.float(), dim=-1, eps=1e-6).to(y.dtype)\n            y = y - (y * u).sum(dim=-1, keepdim=True) * u\n        y = y.transpose(1, 2).contiguous().view(B, T, self.q_dim)\n        if self.attn_gate is not None:\n            y = y * torch.sigmoid(self.attn_gate(x))\n        out = self.o_proj(y)\n        return (out, v_raw) if return_v else out\n\n\nclass Block(nn.Module):\n    def __init__(self, cfg, is_dense, has_v_res=False):\n        super().__init__()\n        use_canon = getattr(cfg, "use_canon_conv", False)\n        ck = getattr(cfg, "canon_kernel", 4)\n        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)\n        self.canon_a = CausalCanonConv(cfg.hidden_size, ck) if use_canon else None\n        self.self_attn = Attention(cfg, has_v_res=has_v_res)\n        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)\n        self.canon_c = CausalCanonConv(cfg.hidden_size, ck) if use_canon else None\n        ffn_act = getattr(cfg, "ffn_act", "swiglu")\n        if is_dense:\n            self.mlp = SplineFFN(cfg.hidden_size, cfg.dense_intermediate_size, act_kind=ffn_act) if ffn_act in ("splinekan5", "splinekan7") else SwiGLU(cfg.hidden_size, cfg.dense_intermediate_size)\n        else:\n            self.mlp = ReferenceSplineMoE(cfg) if ffn_act in ("splinekan5", "splinekan7") else ReferenceMoE(cfg)\n\n    def forward(self, x, cos, sin, doc_ids=None, attn_mask=None, v0=None, return_v=False, same_prev=None):\n        h_a = self.input_layernorm(x)\n        if self.canon_a is not None and doc_ids is not None:\n            h_a = self.canon_a(h_a, doc_ids)\n        if return_v:\n            a, v_raw = self.self_attn(h_a, cos, sin, attn_mask=attn_mask, return_v=True, same_prev=same_prev)\n            x = x + a\n            h_c = self.post_attention_layernorm(x)\n            if self.canon_c is not None and doc_ids is not None:\n                h_c = self.canon_c(h_c, doc_ids)\n            return x + self.mlp(h_c), v_raw\n        x = x + self.self_attn(h_a, cos, sin, attn_mask=attn_mask, v0=v0, same_prev=same_prev)\n        h_c = self.post_attention_layernorm(x)\n        if self.canon_c is not None and doc_ids is not None:\n            h_c = self.canon_c(h_c, doc_ids)\n        return x + self.mlp(h_c)\n\n\nclass _HFCorpusMemory(nn.Module):\n    _MASK64 = (1 << 64) - 1\n    _MASK63 = (1 << 63) - 1\n    _GOLDEN_I64 = int(0x9E3779B97F4A7C15 - (1 << 64))\n    _MIX1_I64 = int(0xBF58476D1CE4E5B9 - (1 << 64))\n    _MIX2_I64 = int(0x94D049BB133111EB - (1 << 64))\n    _BASE_MUL_I64 = 1000003\n\n    def __init__(self, hidden_size, orders, top_ks, discounts, use_bpe_mask=False, bpe_penalty=0.0, use_bayes_filter=False, bayes_gamma=0.98, bayes_shifts=(-1.5, -0.75, 0.0, 0.75, 1.5), gate_hidden=64, vocab_size=16384, eos_token_id=1, table_shapes=None):\n        super().__init__()\n        self.orders = tuple(int(n) for n in orders)\n        self.n_orders = len(self.orders)\n        self.top_ks = tuple(int(k) for k in top_ks)\n        self.discounts = tuple(float(x) for x in discounts)\n        self.use_bpe_mask = bool(use_bpe_mask)\n        self.bpe_penalty = float(bpe_penalty)\n        self.use_bayes_filter = bool(use_bayes_filter)\n        self.bayes_gamma = float(bayes_gamma)\n        self.bayes_shifts = tuple(float(s) for s in bayes_shifts)\n        self.vocab_size = int(vocab_size)\n        self.eos_token_id = int(eos_token_id)\n        feat_dim = 2 + 4 * self.n_orders\n        self.gate_mlp = nn.Sequential(\n            nn.Linear(feat_dim, gate_hidden),\n            nn.SiLU(),\n            nn.Linear(gate_hidden, 1 + self.n_orders),\n        )\n        self.gate_h = nn.Linear(hidden_size, 1 + self.n_orders, bias=False)\n        self.register_buffer("_bayes_shifts", torch.tensor(self.bayes_shifts, dtype=torch.float32), persistent=False)\n        tshapes = table_shapes or {}\n        for n in self.orders:\n            m_n, e_n = tshapes.get(str(n), (0, 0))\n            m_n, e_n = int(m_n), int(e_n)\n            self.register_buffer(f"ng{n}_keys", torch.zeros((m_n,), dtype=torch.int64), persistent=True)\n            self.register_buffer(f"ng{n}_offsets", torch.zeros((m_n + 1,), dtype=torch.int32), persistent=True)\n            self.register_buffer(f"ng{n}_totals", torch.zeros((m_n,), dtype=torch.int32), persistent=True)\n            self.register_buffer(f"ng{n}_toks", torch.zeros((e_n,), dtype=torch.int16), persistent=True)\n            self.register_buffer(f"ng{n}_cnts", torch.zeros((e_n,), dtype=torch.int16), persistent=True)\n        if self.use_bpe_mask:\n            self.register_buffer("bpe_illegal_mask", torch.zeros((vocab_size, vocab_size // 8), dtype=torch.uint8), persistent=True)\n        else:\n            self.bpe_illegal_mask = None\n\n    @staticmethod\n    def _lshr(x, k):\n        return (x >> k) & ((1 << (64 - k)) - 1)\n\n    def _hash_contexts(self, input_ids, doc_ids, order):\n        B, T = input_ids.shape\n        c = order - 1\n        dev = input_ids.device\n        if T < c:\n            return torch.zeros((B, T), dtype=torch.int64, device=dev), torch.zeros((B, T), dtype=torch.bool, device=dev)\n        ids64 = input_ids.to(torch.int64)\n        hv = ((int(order) * self._GOLDEN_I64 + (1 << 63)) & self._MASK64) - (1 << 63)\n        h = torch.full((B, T), hv, dtype=torch.int64, device=dev)\n        valid = torch.ones((B, T), dtype=torch.bool, device=dev)\n        if c > 1:\n            valid[:, : c - 1] = False\n        ne = ids64 != self.eos_token_id\n        for k in range(c - 1, -1, -1):\n            if k == 0:\n                tok, sd = ids64, ne\n            else:\n                tok = F.pad(ids64[:, :-k], (k, 0), value=0)\n                sd = F.pad(ne[:, :-k], (k, 0), value=False) & (F.pad(doc_ids[:, :-k], (k, 0), value=-1) == doc_ids)\n            h = h * self._BASE_MUL_I64 + (tok + 1)\n            valid = valid & sd\n        z = h + self._GOLDEN_I64\n        z = (z ^ self._lshr(z, 30)) * self._MIX1_I64\n        z = (z ^ self._lshr(z, 27)) * self._MIX2_I64\n        z = z ^ self._lshr(z, 31)\n        return z & self._MASK63, valid\n\n    def _query(self, n, qh, qv, top_k, discount):\n        B, T = qh.shape\n        dev = qh.device\n        keys = getattr(self, f"ng{n}_keys")\n        M = keys.numel()\n        if M == 0 or not bool(qv.any().item()):\n            zbt = torch.zeros((B, T), dtype=torch.float32, device=dev)\n            return torch.zeros((B, T), dtype=torch.bool, device=dev), zbt, torch.zeros((B, T, top_k), dtype=torch.int64, device=dev), torch.zeros((B, T, top_k), dtype=torch.float32, device=dev), zbt\n        offsets = getattr(self, f"ng{n}_offsets")\n        totals = getattr(self, f"ng{n}_totals")\n        toks = getattr(self, f"ng{n}_toks")\n        cnts = getattr(self, f"ng{n}_cnts")\n        idx = torch.searchsorted(keys, qh)\n        ic = idx.clamp_max(M - 1)\n        matched = qv & (idx < M) & (keys[ic] == qh)\n        si = torch.where(matched, ic, torch.zeros_like(ic))\n        tot = torch.where(matched, totals[si].float(), torch.zeros((B, T), dtype=torch.float32, device=dev))\n        off0 = offsets[si].to(torch.int64)\n        off1 = offsets[si + 1].to(torch.int64)\n        slen = torch.where(matched, (off1 - off0).clamp(0, top_k), torch.zeros_like(off0))\n        r = torch.arange(top_k, device=dev, dtype=torch.int64).view(1, 1, top_k)\n        ins = r < slen.unsqueeze(-1)\n        ei = (off0.unsqueeze(-1) + r).clamp(0, max(int(toks.numel()) - 1, 0))\n        ct = torch.where(ins, toks[ei].to(torch.int64), torch.zeros((B, T, top_k), dtype=torch.int64, device=dev))\n        cr = torch.where(ins, cnts[ei].float(), torch.zeros((B, T, top_k), dtype=torch.float32, device=dev))\n        cp = torch.where(ins & (tot.unsqueeze(-1) > 0), (cr - discount).clamp_min(0.0) / tot.unsqueeze(-1).clamp_min(1.0), torch.zeros_like(cr))\n        sp = cp.sum(dim=-1)\n        return matched & (sp > 0), tot, ct, cp, cp.amax(dim=-1)\n\n    def mix(self, log_p_nn, h, input_ids, doc_ids):\n        lp = log_p_nn.float()\n        B, T, V = lp.shape\n        if self.use_bpe_mask and self.bpe_penalty > 0.0 and self.bpe_illegal_mask is not None:\n            prev = input_ids.to(torch.int64).clamp(0, self.vocab_size - 1)\n            pk = self.bpe_illegal_mask[prev]\n            sh = torch.arange(8, device=lp.device, dtype=torch.uint8)\n            ill = ((pk.unsqueeze(-1) >> sh) & 1).reshape(B, T, V).bool() & (input_ids != self.eos_token_id).unsqueeze(-1)\n            if bool(ill.any().item()):\n                lp = F.log_softmax(lp - ill.float() * self.bpe_penalty, dim=-1)\n        p_nn = torch.exp(lp)\n        feats = [-(p_nn * torch.log(p_nn.clamp_min(1e-30))).sum(dim=-1), p_nn.amax(dim=-1)]\n        ml, od = [], []\n        for oi, n in enumerate(self.orders):\n            qh, qv = self._hash_contexts(input_ids, doc_ids, n)\n            m, tot, ct, cp, mp = self._query(n, qh, qv, self.top_ks[oi], self.discounts[oi])\n            agree = (p_nn.gather(2, ct) * (cp > 0).float()).sum(dim=-1)\n            feats.extend([m.float(), torch.log1p(tot), mp, agree])\n            ml.append(m)\n            od.append((m, ct, cp))\n        ft = torch.stack(feats, dim=-1)\n        mt = torch.stack(ml, dim=-1)\n        g = self.gate_mlp(ft.to(self.gate_mlp[0].weight.dtype)).float() + self.gate_h(h.to(self.gate_h.weight.dtype)).float()\n        gl = torch.cat([g[..., :1], torch.where(mt, g[..., 1:], torch.full_like(g[..., 1:], float("-inf")))], dim=-1)\n        if self.use_bayes_filter:\n            KP1 = gl.size(-1)\n            dev = gl.device\n            shifts = self._bayes_shifts.to(dev)\n            S = shifts.numel()\n            p_obs = torch.zeros((B, T, KP1), dtype=torch.float32, device=dev)\n            if T >= 2:\n                xo = input_ids[:, 1:].to(torch.int64)\n                p_obs[:, 1:, 0] = p_nn[:, :-1].gather(2, xo.unsqueeze(-1)).squeeze(-1)\n                for oi, (m, ct, cp) in enumerate(od):\n                    hit_tok = (ct[:, :-1] == xo.unsqueeze(-1)) & m[:, :-1].unsqueeze(-1)\n                    sup_p = (cp[:, :-1] * hit_tok.float()).sum(dim=-1)\n                    leftover_p = (1.0 - cp[:, :-1].sum(dim=-1)) * p_obs[:, 1:, 0]\n                    p_obs[:, 1:, 1 + oi] = torch.where(m[:, :-1], sup_p + leftover_p, p_obs[:, 1:, 0])\n            sv = torch.zeros((1, 1, S, KP1), dtype=torch.float32, device=dev)\n            sv[:, :, :, 1:] = shifts.view(1, 1, S, 1)\n            pa = F.softmax(gl.unsqueeze(2) + sv, dim=-1)\n            lpr = torch.full((B, S), -math.log(S), dtype=torch.float32, device=dev)\n            lpo = lpr.clone()\n            ise = input_ids == self.eos_token_id\n            hm = mt.any(dim=-1)\n            pi = torch.empty((B, T, KP1), dtype=torch.float32, device=dev)\n            for t in range(T):\n                if t == 0:\n                    lpo = lpr\n                else:\n                    du = hm[:, t - 1] & (~ise[:, t - 1])\n                    pmo = (pa[:, t - 1] * p_obs[:, t].unsqueeze(1)).sum(dim=-1).clamp_min(1e-30)\n                    lpo = torch.where(du.unsqueeze(-1), F.log_softmax(self.bayes_gamma * lpo + torch.log(pmo), dim=-1), lpo)\n                    dr = ise[:, t]\n                    lpo = torch.where(dr.unsqueeze(-1), lpr, lpo)\n                pi[:, t] = (torch.exp(lpo).unsqueeze(-1) * pa[:, t]).sum(dim=1)\n        else:\n            pi = F.softmax(gl, dim=-1)\n        pne = pi[..., 0]\n        for oi, (_, _, cp) in enumerate(od):\n            pne = pne + pi[..., 1 + oi] * (1.0 - cp.sum(dim=-1))\n        pm = pne.unsqueeze(-1) * p_nn\n        for oi, (m, ct, cp) in enumerate(od):\n            pm = pm.scatter_add(2, ct, (pi[..., 1 + oi] * m.float()).unsqueeze(-1) * cp)\n        return torch.log(pm.clamp_min(1e-30))\n\n\nclass LexicalCopyMoEForCausalLM(PreTrainedModel):\n    config_class = LexicalCopyMoEHFConfig\n    _tied_weights_keys = []\n\n    def __init__(self, config):\n        super().__init__(config)\n        d = config.hidden_size\n        self.embed_tokens = nn.Embedding(config.vocab_size, d)\n        self.lm_head = nn.Linear(d, config.vocab_size, bias=False) if getattr(config, "untied_lm_head", False) else None\n        lex_mode = getattr(config, "lex_mode", "v2")\n        in_lex = 0\n        self.lex_norms = None\n        self.lex_gates = None\n        if config.use_lexical_memory:\n            if lex_mode == "v6":\n                self.lex_tables = nn.ModuleList([nn.Embedding(b, config.lexical_dim) for b in config.lex_v6_buckets])\n                self.lex_norms = nn.ModuleList([RMSNorm(config.lexical_dim, eps=config.rms_norm_eps) for _ in range(9)])\n                self.lex_gates = nn.Linear(d, 9, bias=True)\n                self.bigram_table = None\n                self.trigram_table = None\n                in_lex = 9 * config.lexical_dim\n                self.lexical_proj = nn.Linear(in_lex, d, bias=False)\n                self.register_buffer("canon_id_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)\n                self.register_buffer("morph_suf3_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)\n                self.register_buffer("morph_pref3_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)\n                self.register_buffer("morph_suf4_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)\n            elif lex_mode == "v5":\n                self.lex_tables = nn.ModuleList([nn.Embedding(b, config.lexical_dim) for b in config.lex_v5_buckets])\n                self.lex_norms = nn.ModuleList([RMSNorm(config.lexical_dim, eps=config.rms_norm_eps) for _ in range(8)])\n                self.lex_gates = nn.Linear(d, 8, bias=True)\n                self.bigram_table = None\n                self.trigram_table = None\n                in_lex = 8 * config.lexical_dim\n                self.lexical_proj = nn.Linear(in_lex, d, bias=False)\n                self.register_buffer("canon_id_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)\n                self.register_buffer("morph_suf3_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)\n                self.register_buffer("morph_pref3_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)\n            elif lex_mode == "v3m":\n                b0, b1, b2, b3 = config.lex_v3m_buckets\n                self.lex_tables = nn.ModuleList([\n                    nn.Embedding(b0, config.lexical_dim), nn.Embedding(b1, config.lexical_dim),\n                    nn.Embedding(b2, config.lexical_dim), nn.Embedding(b3, config.lexical_dim),\n                ])\n                self.bigram_table = None\n                self.trigram_table = None\n                in_lex = 4 * config.lexical_dim\n                self.lexical_proj = nn.Linear(in_lex, d, bias=False)\n                self.register_buffer("canon_id_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)\n                self.register_buffer("morph_suf3_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)\n            else:\n                self.lex_tables = None\n                self.bigram_table = nn.Embedding(config.bigram_buckets, config.lexical_dim)\n                self.trigram_table = nn.Embedding(config.trigram_buckets, config.lexical_dim)\n                in_lex = 2 * config.lexical_dim\n                self.lexical_proj = nn.Linear(in_lex, d, bias=False)\n            self.lex_mid_proj = nn.Linear(in_lex, d, bias=False) if getattr(config, "lex_mid_inject", False) else None\n            self.lex_mid_gate = nn.Linear(d, d, bias=True) if getattr(config, "lex_mid_inject", False) else None\n            ple_r = int(getattr(config, "lex_ple_rank", 0))\n            if ple_r > 0 and config.num_hidden_layers > 1:\n                self.lex_ple_down = nn.Linear(in_lex, ple_r, bias=False)\n                self.lex_ple_norm = RMSNorm(ple_r, eps=config.rms_norm_eps)\n                self.lex_ple_gates = nn.ModuleList([nn.Linear(d, ple_r, bias=True) for _ in range(config.num_hidden_layers - 1)])\n                self.lex_ple_ups = nn.ModuleList([nn.Linear(ple_r, d, bias=False) for _ in range(config.num_hidden_layers - 1)])\n            else:\n                self.lex_ple_down = None\n                self.lex_ple_norm = None\n                self.lex_ple_gates = None\n                self.lex_ple_ups = None\n        else:\n            self.lex_tables = self.bigram_table = self.trigram_table = self.lexical_proj = None\n            self.lex_mid_proj = self.lex_mid_gate = None\n            self.lex_ple_down = self.lex_ple_norm = self.lex_ple_gates = self.lex_ple_ups = None\n\n        if getattr(config, "use_lag_emb", False):\n            self.lag1_scale = nn.Parameter(torch.zeros(d))\n            self.lag2_scale = nn.Parameter(torch.zeros(d))\n        else:\n            self.register_parameter("lag1_scale", None)\n            self.register_parameter("lag2_scale", None)\n\n        self.rosa0_norm = RMSNorm(d, eps=config.rms_norm_eps) if getattr(config, "use_rosa_layer0", False) else None\n        self.rosa0_gate = nn.Linear(d, 1, bias=True) if getattr(config, "use_rosa_layer0", False) else None\n        self.rosa_mid_norm = RMSNorm(d, eps=config.rms_norm_eps) if getattr(config, "use_rosa_mid", False) else None\n        self.rosa_mid_gate = nn.Linear(d, 1, bias=True) if getattr(config, "use_rosa_mid", False) else None\n        if getattr(config, "use_rosa_mid", False) and not hasattr(self, "canon_id_map"):\n            self.register_buffer("canon_id_map", torch.arange(config.vocab_size, dtype=torch.int32), persistent=True)\n\n        self.layers = nn.ModuleList([\n            Block(config, i < config.first_k_dense_replace, has_v_res=(getattr(config, "use_value_res", False) and i > 0))\n            for i in range(config.num_hidden_layers)\n        ])\n        if getattr(config, "use_unet_skips", False) and config.num_hidden_layers >= 2:\n            self.unet_gates = nn.Parameter(torch.zeros(config.num_hidden_layers - config.num_hidden_layers // 2, d))\n        else:\n            self.register_parameter("unet_gates", None)\n\n        elayers = getattr(config, "engram_layers", None) or []\n        if elayers:\n            eb = getattr(config, "engram_buckets", [65521, 65519, 65497, 65479, 65449, 65447])\n            self.engram_modules = nn.ModuleDict({\n                str(li): EngramModule(d, eb, getattr(config, "engram_dim", 32), getattr(config, "engram_conv_k", 4), config.rms_norm_eps)\n                for li in elayers\n            })\n        else:\n            self.engram_modules = None\n        if getattr(config, "use_morph_emb", False):\n            md = getattr(config, "morph_dim", 48)\n            self.morph_embs = nn.ModuleList([nn.Embedding(config.vocab_size, md) for _ in range(4)])\n            self.morph_norm = RMSNorm(4 * md, eps=config.rms_norm_eps)\n            self.morph_proj = nn.Linear(4 * md, d, bias=False)\n            self.morph_gate = nn.Linear(d, 1, bias=True)\n        else:\n            self.morph_embs = self.morph_norm = self.morph_proj = self.morph_gate = None\n        if getattr(config, "use_readout_skip", False):\n            self.readout_skip_layers = tuple(li for li in (5, 8, 12) if 0 <= li < config.num_hidden_layers)\n            self.readout_skip_norms = nn.ModuleList([RMSNorm(d, eps=config.rms_norm_eps) for _ in self.readout_skip_layers])\n            self.readout_skip_alpha = nn.Parameter(torch.zeros(len(self.readout_skip_layers)))\n        else:\n            self.readout_skip_layers = ()\n            self.readout_skip_norms = None\n            self.register_parameter("readout_skip_alpha", None)\n\n        self.norm = RMSNorm(d, eps=config.rms_norm_eps)\n        hc = getattr(config, "copy_heads", 1)\n        copy_ml = getattr(config, "copy_multilayer", False)\n        copy_pk = getattr(config, "copy_pred_key", False)\n        copy_lb = getattr(config, "copy_lex_bonus", False)\n        self.copy_q_mid = self.copy_k_prev = self.copy_k_mid = self.copy_k_mid_prev = self.copy_mid_norm = None\n        if config.use_copy_head:\n            hd_c = config.copy_dim // hc\n            if copy_ml:\n                self.copy_q = nn.Linear(d, 3 * hd_c, bias=False)\n                self.copy_q_mid = nn.Linear(d, hd_c, bias=False)\n                self.copy_k = nn.Linear(d, 2 * hd_c, bias=False)\n                self.copy_k_mid = nn.Linear(d, 2 * hd_c, bias=False)\n                self.copy_mid_norm = RMSNorm(d, eps=config.rms_norm_eps)\n                if copy_pk:\n                    self.copy_k_prev = nn.Linear(d, 2 * hd_c, bias=False)\n                    self.copy_k_mid_prev = nn.Linear(d, 2 * hd_c, bias=False)\n            else:\n                self.copy_q = nn.Linear(d, config.copy_dim, bias=False)\n                self.copy_k = nn.Linear(d, config.copy_dim, bias=False)\n                if copy_pk:\n                    self.copy_k_prev = nn.Linear(d, config.copy_dim, bias=False)\n            self.copy_q_norm = RMSNorm(hd_c, eps=config.rms_norm_eps)\n            self.copy_k_norm = RMSNorm(hd_c, eps=config.rms_norm_eps)\n            has_adv = hc > 1 or getattr(config, "copy_dist_buckets", 0) > 0 or getattr(config, "copy_null_key", False) or getattr(config, "copy_freq_bias", False) or copy_lb\n            self.copy_temp_log = nn.Parameter(torch.zeros(hc)) if has_adv else None\n            self.copy_dist_bias = nn.Parameter(torch.zeros(hc, config.copy_dist_buckets)) if getattr(config, "copy_dist_buckets", 0) > 0 else None\n            self.copy_freq_scale = nn.Parameter(torch.zeros(hc)) if getattr(config, "copy_freq_bias", False) else None\n            self.copy_null_logit = nn.Parameter(torch.full((hc,), -1.0)) if getattr(config, "copy_null_key", False) else None\n            self.copy_lex_bias = nn.Parameter(torch.zeros(hc, 3)) if copy_lb else None\n        else:\n            self.copy_q = self.copy_k = self.copy_q_norm = self.copy_k_norm = None\n            self.copy_temp_log = self.copy_dist_bias = self.copy_freq_scale = self.copy_null_logit = self.copy_lex_bias = None\n\n        suf_mode = getattr(config, "suffix_mode", "v2")\n        if config.use_suffix_branch and suf_mode == "v5_dirichlet":\n            self.register_parameter("suffix_len_logits", None)\n            self.register_parameter("suffix_rec_raw", None)\n            self.suffix5_discount_raw = nn.Parameter(torch.tensor([1.0, 0.2, -0.5, -1.2, -0.5]))\n            self.suffix5_rec_raw = nn.Parameter(torch.full((5,), -0.4328))\n        elif config.use_suffix_branch:\n            self.suffix_len_logits = nn.Parameter(torch.tensor([0.0, 2.0, 4.0, 6.0]))\n            self.suffix_rec_raw = nn.Parameter(torch.tensor(-0.4328))\n            self.register_parameter("suffix5_discount_raw", None)\n            self.register_parameter("suffix5_rec_raw", None)\n        else:\n            self.register_parameter("suffix_len_logits", None)\n            self.register_parameter("suffix_rec_raw", None)\n            self.register_parameter("suffix5_discount_raw", None)\n            self.register_parameter("suffix5_rec_raw", None)\n\n        if config.use_copy_head or config.use_suffix_branch:\n            if config.use_suffix_branch and suf_mode == "v5_dirichlet":\n                gate_in = d + 10\n                gate_out = 1 + (hc if config.use_copy_head else 0) + 5\n            elif hc == 1:\n                gate_in = d + 2\n                gate_out = 3\n            else:\n                gate_in = d + 2\n                gate_out = 1 + hc\n            self.gate_proj = nn.Linear(gate_in, gate_out, bias=True)\n        else:\n            self.gate_proj = None\n\n        if getattr(config, "use_logit_calib", False):\n            self.calib_a_raw = nn.Parameter(torch.zeros(()))\n            self.calib_b = nn.Parameter(torch.zeros(()))\n        else:\n            self.register_parameter("calib_a_raw", None)\n            self.register_parameter("calib_b", None)\n\n        if getattr(config, "use_corpus_memory", False):\n            self.corpus_memory = _HFCorpusMemory(\n                hidden_size=d,\n                orders=tuple(getattr(config, "corpus_orders", [3, 4, 5, 6, 7, 10, 16])),\n                top_ks=tuple(getattr(config, "corpus_top_ks", [12, 8, 6, 4, 4, 2, 2])),\n                discounts=tuple(getattr(config, "corpus_discounts", [0.5] * len(getattr(config, "corpus_orders", [3, 4, 5, 6, 7, 10, 16])))),\n                use_bpe_mask=bool(getattr(config, "corpus_use_bpe_mask", False)),\n                bpe_penalty=float(getattr(config, "corpus_bpe_penalty", 0.0)),\n                use_bayes_filter=bool(getattr(config, "corpus_use_bayes_filter", False)),\n                bayes_gamma=float(getattr(config, "corpus_bayes_gamma", 0.98)),\n                bayes_shifts=tuple(getattr(config, "corpus_bayes_shifts", [-1.5, -0.75, 0.0, 0.75, 1.5])),\n                gate_hidden=int(getattr(config, "corpus_gate_hidden", 64)),\n                vocab_size=config.vocab_size,\n                eos_token_id=config.eos_token_id,\n                table_shapes=getattr(config, "corpus_table_shapes", None),\n            )\n        else:\n            self.corpus_memory = None\n\n        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim))\n        pos = torch.arange(config.max_position_embeddings, dtype=torch.float32)\n        freqs = torch.outer(pos, inv_freq)\n        emb = torch.cat([freqs, freqs], dim=-1)\n        self.register_buffer("rope_cos", emb.cos().unsqueeze(0), persistent=False)\n        self.register_buffer("rope_sin", emb.sin().unsqueeze(0), persistent=False)\n        self.post_init()\n\n    def get_input_embeddings(self):\n        return self.embed_tokens\n\n    def set_input_embeddings(self, value):\n        self.embed_tokens = value\n\n    def get_output_embeddings(self):\n        return self.lm_head\n\n    def _suffix_weights(self, mp):\n        m1, m2, m3, m4, pos = mp["m1"], mp["m2"], mp["m3"], mp["m4"], mp["pos"]\n        B, T, _ = m1.shape\n        dev = m1.device\n        if T < 2:\n            return torch.zeros((B, T, T), dtype=torch.float32, device=dev), torch.zeros((B, T), dtype=torch.bool, device=dev), torch.zeros((B, T), dtype=torch.float32, device=dev)\n        match_len = m1.long() + m2.long() + m3.long() + m4.long()\n        has_suf = m1.any(dim=-1)\n        max_len = match_len.amax(dim=-1).float()\n        w_table = torch.cat([torch.zeros((1,), dtype=torch.float32, device=dev), self.suffix_len_logits.float()], dim=0)\n        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0).float()\n        score = w_table[match_len] - F.softplus(self.suffix_rec_raw.float()) * torch.log1p(dist).unsqueeze(0)\n        score = score.masked_fill(~m1, -1e9)\n        safe = torch.where(has_suf.unsqueeze(-1), score, torch.zeros_like(score))\n        return torch.softmax(safe, dim=-1) * has_suf.unsqueeze(-1).float(), has_suf, max_len\n\n    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):\n        cfg = self.config\n        B, T = input_ids.shape\n        doc_ids = _make_doc_ids(input_ids, cfg.eos_token_id)\n        suf_mode = getattr(cfg, "suffix_mode", "v2")\n        need_mp = bool(getattr(cfg, "use_rosa_layer0", False) or getattr(cfg, "use_rosa_mid", False) or (cfg.use_copy_head and (getattr(cfg, "copy_lex_bonus", False) or getattr(cfg, "copy_freq_bias", False))) or cfg.use_suffix_branch)\n        mp = _match_pack(input_ids, doc_ids, getattr(self, "canon_id_map", None), getattr(cfg, "use_rosa_mid", False), bool(getattr(cfg, "use_rosa_layer0", False) or getattr(cfg, "use_rosa_mid", False) or (cfg.use_suffix_branch and suf_mode == "v5_dirichlet"))) if need_mp else None\n\n        x_emb = self.embed_tokens(input_ids)\n        x = x_emb\n\n        if self.morph_embs is not None and self.morph_norm is not None and self.morph_proj is not None and self.morph_gate is not None:\n            t_idx = input_ids.to(torch.int64)\n            m_cat = torch.cat([\n                self.morph_embs[0](self.canon_id_map[t_idx].to(torch.int64)),\n                self.morph_embs[1](self.morph_pref3_map[t_idx].to(torch.int64)),\n                self.morph_embs[2](self.morph_suf3_map[t_idx].to(torch.int64)),\n                self.morph_embs[3](self.morph_suf4_map[t_idx].to(torch.int64)),\n            ], dim=-1)\n            x = x + self.morph_proj(self.morph_norm(m_cat)) * torch.sigmoid(self.morph_gate(x_emb))\n\n        engram_h = None\n        if self.engram_modules is not None:\n            engram_h = _compute_engram_hashes(\n                input_ids, doc_ids, self.canon_id_map, self.morph_suf3_map, self.morph_suf4_map, cfg.engram_buckets\n            )\n        if self.lag1_scale is not None and self.lag2_scale is not None:\n            if T > 1:\n                s1 = F.pad(doc_ids[:, 1:] == doc_ids[:, :-1], (1, 0), value=False)\n                x = x + self.lag1_scale.to(x.dtype) * F.pad(x_emb[:, :-1], (0, 0, 1, 0)) * s1.unsqueeze(-1).to(x.dtype)\n            if T > 2:\n                s2 = F.pad(doc_ids[:, 2:] == doc_ids[:, :-2], (2, 0), value=False)\n                x = x + self.lag2_scale.to(x.dtype) * F.pad(x_emb[:, :-2], (0, 0, 2, 0)) * s2.unsqueeze(-1).to(x.dtype)\n\n        lex_cat = None\n        if cfg.use_lexical_memory:\n            if getattr(cfg, "lex_mode", "v2") == "v6" and self.lex_tables is not None:\n                idxs, valids = _ngram_hashes_v6(input_ids, doc_ids, self.canon_id_map, self.morph_suf3_map, self.morph_pref3_map, self.morph_suf4_map, cfg.lex_v6_buckets)\n                g_lex = torch.sigmoid(self.lex_gates(x_emb))\n                lex_cat = torch.cat([self.lex_norms[i](self.lex_tables[i](idxs[i])) * valids[i].unsqueeze(-1).to(x.dtype) * g_lex[..., i : i + 1] for i in range(9)], dim=-1)\n                x = x + self.lexical_proj(lex_cat)\n            elif getattr(cfg, "lex_mode", "v2") == "v5" and self.lex_tables is not None:\n                idxs, valids = _ngram_hashes_v5(input_ids, doc_ids, self.canon_id_map, self.morph_suf3_map, self.morph_pref3_map, cfg.lex_v5_buckets)\n                g_lex = torch.sigmoid(self.lex_gates(x_emb))\n                lex_cat = torch.cat([self.lex_norms[i](self.lex_tables[i](idxs[i])) * valids[i].unsqueeze(-1).to(x.dtype) * g_lex[..., i : i + 1] for i in range(8)], dim=-1)\n                x = x + self.lexical_proj(lex_cat)\n            elif self.lex_tables is not None:\n                ir2, ic2, ic3, im2, v2, v3 = _ngram_hashes_v3m(input_ids, doc_ids, self.canon_id_map, self.morph_suf3_map, cfg.lex_v3m_buckets)\n                v2d, v3d = v2.unsqueeze(-1).to(x.dtype), v3.unsqueeze(-1).to(x.dtype)\n                lex_cat = torch.cat([self.lex_tables[0](ir2) * v2d, self.lex_tables[1](ic2) * v2d, self.lex_tables[2](ic3) * v3d, self.lex_tables[3](im2) * v2d], dim=-1)\n                x = x + self.lexical_proj(lex_cat)\n            elif self.bigram_table is not None:\n                i2, v2, i3, v3 = _ngram_hashes(input_ids, doc_ids, cfg.bigram_buckets, cfg.trigram_buckets)\n                lex_cat = torch.cat([self.bigram_table(i2) * v2.unsqueeze(-1).to(x.dtype), self.trigram_table(i3) * v3.unsqueeze(-1).to(x.dtype)], dim=-1)\n                x = x + self.lexical_proj(lex_cat)\n\n        u_ple = self.lex_ple_norm(self.lex_ple_down(lex_cat)) if (self.lex_ple_down is not None and lex_cat is not None) else None\n        if self.rosa0_norm is not None and mp is not None and T >= 2:\n            mlen = mp["m2"].int() + mp["m3"].int() + mp["m4"].int() + mp["m5"].int() + mp["m6"].int()\n            sc = torch.where(mp["m2"], mlen * (T + 1) + mp["pos"].view(1, 1, T), torch.zeros_like(mlen))\n            bs, bj = sc.max(dim=-1)\n            hr = bs > 0\n            sn = torch.where(hr, (bj + 1).clamp_max(T - 1), mp["pos"].unsqueeze(0))\n            x = x + self.rosa0_norm(self.embed_tokens(input_ids.gather(1, sn))) * torch.sigmoid(self.rosa0_gate(x)) * hr.unsqueeze(-1).to(x.dtype)\n\n        attn_mask = None\n        if cfg.use_doc_mask and not bool((doc_ids == doc_ids[:, :1]).all().item()):\n            pos = torch.arange(T, device=input_ids.device)\n            attn_mask = ((pos.unsqueeze(1) >= pos.unsqueeze(0)).unsqueeze(0) & (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1))).unsqueeze(1)\n\n        cos, sin = self.rope_cos[:, :T, :], self.rope_sin[:, :T, :]\n        same_prev = F.pad(doc_ids[:, 1:] == doc_ids[:, :-1], (1, 0), value=False) if (getattr(cfg, "use_memory_mosaics", False) and T > 1) else None\n        v0 = h_mid = None\n        n_layers = len(self.layers)\n        half = n_layers // 2\n        skips = []\n        ro_sum = None\n        for idx, layer in enumerate(self.layers):\n            if idx == half:\n                if self.copy_mid_norm is not None:\n                    h_mid = self.copy_mid_norm(x)\n                if self.lex_mid_proj is not None and lex_cat is not None:\n                    x = x + self.lex_mid_proj(lex_cat) * torch.sigmoid(self.lex_mid_gate(x))\n                if self.rosa_mid_norm is not None and mp is not None and T >= 2:\n                    mr = mp["m2"].int() + mp["m3"].int() + mp["m4"].int() + mp["m5"].int() + mp["m6"].int()\n                    rs = mr * 2 + mp["m2"].int()\n                    if mp["cm2"] is not None:\n                        cs = (mp["cm2"].int() + mp["cm3"].int() + mp["cm4"].int()) * 2\n                        bo, am = torch.maximum(rs, cs), mp["m2"] | mp["cm2"]\n                    else:\n                        bo, am = rs, mp["m2"]\n                    sc = torch.where(am, bo * (T + 1) + mp["pos"].view(1, 1, T), torch.zeros_like(bo))\n                    bs, bj = sc.max(dim=-1)\n                    hr = bs > 0\n                    sn = torch.where(hr, (bj + 1).clamp_max(T - 1), mp["pos"].unsqueeze(0))\n                    hc_vec = self.rosa_mid_norm(x).gather(1, sn.unsqueeze(-1).expand(B, T, x.size(-1)))\n                    x = x + hc_vec * torch.sigmoid(self.rosa_mid_gate(x)) * hr.unsqueeze(-1).to(x.dtype)\n            if idx >= 1 and u_ple is not None:\n                x = x + self.lex_ple_ups[idx - 1](u_ple * torch.sigmoid(self.lex_ple_gates[idx - 1](x)))\n            if self.unet_gates is not None and idx >= half:\n                mirror = n_layers - 1 - idx\n                if 0 <= mirror < len(skips):\n                    x = x + self.unet_gates[idx - half].to(x.dtype) * skips[mirror]\n            if getattr(cfg, "use_value_res", False) and idx == 0:\n                x, v0 = layer(x, cos, sin, doc_ids=doc_ids, attn_mask=attn_mask, return_v=True, same_prev=same_prev)\n            else:\n                x = layer(x, cos, sin, doc_ids=doc_ids, attn_mask=attn_mask, v0=v0, same_prev=same_prev)\n            if self.unet_gates is not None and idx < half:\n                skips.append(x)\n            if self.engram_modules is not None and str(idx) in self.engram_modules and engram_h is not None:\n                x = self.engram_modules[str(idx)](x, engram_h[0], engram_h[1], doc_ids)\n            if self.readout_skip_norms is not None and idx in self.readout_skip_layers:\n                rsi = self.readout_skip_layers.index(idx)\n                ra = self.readout_skip_norms[rsi](x) * self.readout_skip_alpha[rsi].to(x.dtype)\n                ro_sum = ra if ro_sum is None else (ro_sum + ra)\n        h = self.norm(x)\n        if ro_sum is not None:\n            h = h + ro_sum\n        w_out = self.lm_head.weight if self.lm_head is not None else self.embed_tokens.weight\n        logits_gen = F.linear(h, w_out).float()\n        if self.calib_a_raw is not None:\n            logits_gen = logits_gen + F.logsigmoid(0.5 * torch.tanh(self.calib_a_raw.float()) * logits_gen + self.calib_b.float())\n\n        if not cfg.use_copy_head and not cfg.use_suffix_branch:\n            log_p = F.log_softmax(logits_gen, dim=-1)\n        else:\n            p_gen = F.softmax(logits_gen, dim=-1)\n            hc = getattr(cfg, "copy_heads", 1)\n            def _copy_attn():\n                hd_c = cfg.copy_dim // hc\n                if getattr(cfg, "copy_multilayer", False):\n                    qf = self.copy_q(h).view(B, T, 3, hd_c)\n                    qm = self.copy_q_mid(h_mid).view(B, T, 1, hd_c)\n                    qa = torch.cat([qf[:, :, :2], qm, qf[:, :, 2:3]], dim=2)\n                    kf = self.copy_k(h).view(B, T, 2, hd_c)\n                    km = self.copy_k_mid(h_mid).view(B, T, 2, hd_c)\n                    if self.copy_k_prev is not None and T > 1:\n                        sp = F.pad(doc_ids[:, 1:] == doc_ids[:, :-1], (1, 0), value=False).view(B, T, 1, 1).to(kf.dtype)\n                        kf = kf + F.pad(self.copy_k_prev(h).view(B, T, 2, hd_c)[:, :-1], (0, 0, 0, 0, 1, 0)) * sp\n                        km = km + F.pad(self.copy_k_mid_prev(h_mid).view(B, T, 2, hd_c)[:, :-1], (0, 0, 0, 0, 1, 0)) * sp\n                    ka = torch.cat([kf, km], dim=2)\n                else:\n                    qa = self.copy_q(h).view(B, T, hc, hd_c)\n                    ka = self.copy_k(h).view(B, T, hc, hd_c)\n                    if self.copy_k_prev is not None and T > 1:\n                        sp = F.pad(doc_ids[:, 1:] == doc_ids[:, :-1], (1, 0), value=False).view(B, T, 1, 1).to(ka.dtype)\n                        ka = ka + F.pad(self.copy_k_prev(h).view(B, T, hc, hd_c)[:, :-1], (0, 0, 0, 0, 1, 0)) * sp\n                qc = self.copy_q_norm(qa).transpose(1, 2).float()\n                kc = self.copy_k_norm(ka).transpose(1, 2).float()\n                sc = torch.matmul(qc, kc.transpose(-2, -1)) / math.sqrt(hd_c)\n                if self.copy_temp_log is not None:\n                    sc = sc * self.copy_temp_log.float().exp().clamp(0.25, 4.0).view(1, hc, 1, 1)\n                pos = mp["pos"] if mp is not None else torch.arange(T, device=input_ids.device)\n                causal = mp["causal"] if mp is not None else (pos.unsqueeze(1) >= pos.unsqueeze(0)).unsqueeze(0)\n                allowed = mp["allowed"] if mp is not None else (causal & (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)))\n                if self.copy_dist_bias is not None:\n                    dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0)\n                    sc = sc + self.copy_dist_bias.float()[:, torch.floor(torch.log2(dist.float() + 1.0)).long().clamp(0, cfg.copy_dist_buckets - 1)].unsqueeze(0)\n                if self.copy_freq_scale is not None:\n                    std_m = mp["same_tok_doc"] if mp is not None else ((input_ids.unsqueeze(2) == input_ids.unsqueeze(1)) & (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)))\n                    sc = sc + self.copy_freq_scale.float().view(1, hc, 1, 1) * torch.log1p((std_m & causal).sum(dim=-1).float()).view(B, 1, 1, T)\n                if self.copy_lex_bias is not None and T > 1:\n                    lb = self.copy_lex_bias.float()\n                    if getattr(cfg, "copy_induction_head", False) and hc >= 4:\n                        strict_p = (pos.unsqueeze(1) > pos.unsqueeze(0)).unsqueeze(0)\n                        sa_i = strict_p & (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1))\n                        sc3 = sc[:, :3]\n                        sci = sc[:, 3:4]\n                        for oi, mk in enumerate(("m1", "m2", "m3")):\n                            ms = F.pad(mp[mk][:, :, :-1], (1, 0), value=False) & allowed\n                            sc3 = sc3 + lb[:3, oi].view(1, 3, 1, 1) * ms.unsqueeze(1).float()\n                            mi = mp[mk] & sa_i\n                            sci = sci + lb[3:4, oi].view(1, 1, 1, 1) * mi.unsqueeze(1).float()\n                        sc = torch.cat([sc3, sci], dim=1)\n                    else:\n                        for oi, mk in enumerate(("m1", "m2", "m3")):\n                            ms = F.pad(mp[mk][:, :, :-1], (1, 0), value=False) & allowed\n                            sc = sc + lb[:, oi].view(1, hc, 1, 1) * ms.unsqueeze(1).float()\n                if getattr(cfg, "copy_induction_head", False) and hc >= 4:\n                    strict_p = (pos.unsqueeze(1) > pos.unsqueeze(0)).unsqueeze(0)\n                    ai = strict_p & (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1))\n                    ma = torch.cat([allowed.unsqueeze(1).expand(B, 3, T, T), ai.unsqueeze(1)], dim=1)\n                    sc = sc.masked_fill(~ma, float("-inf"))\n                else:\n                    sc = sc.masked_fill(~allowed.unsqueeze(1), float("-inf"))\n                if self.copy_null_logit is not None:\n                    aw = torch.softmax(torch.cat([sc, self.copy_null_logit.float().view(1, hc, 1, 1).expand(B, hc, T, 1)], dim=-1), dim=-1)\n                    return aw[..., :T], aw[..., T]\n                return torch.softmax(sc, dim=-1), None\n\n            if cfg.use_suffix_branch and suf_mode == "v5_dirichlet":\n                ld = torch.log1p((mp["pos"].unsqueeze(1) - mp["pos"].unsqueeze(0)).clamp_min(0).float()).unsqueeze(0)\n                D = F.softplus(self.suffix5_discount_raw.float()) + 1e-4\n                alphas = F.softplus(self.suffix5_rec_raw.float())\n                branches, feats_l, matched_l = [], [], []\n                for k in range(5):\n                    wo = mp[f"m{k+1}"].float() if k < 4 else (mp["m_skip1"].float() + 2.0 * mp["m5"].float() + 2.0 * mp["m6"].float())\n                    wk = wo * torch.exp(-alphas[k] * ld)\n                    ct = wk.sum(dim=-1)\n                    dn = ct + D[k]\n                    mk = ct > 0\n                    branches.append((wk, dn, D[k] / dn))\n                    matched_l.append(mk)\n                    feats_l.extend([mk.float(), torch.log1p(ct)])\n                chc = hc if cfg.use_copy_head else 0\n                g_logits = self.gate_proj(torch.cat([h, torch.stack(feats_l, dim=-1).to(h.dtype)], dim=-1)).float()\n                matched_5 = torch.stack(matched_l, dim=-1)\n                g_logits = torch.cat([\n                    g_logits[..., : 1 + chc],\n                    torch.where(matched_5, g_logits[..., 1 + chc : 1 + chc + 5], torch.full_like(g_logits[..., 1 + chc : 1 + chc + 5], float("-inf"))),\n                ], dim=-1)\n                pi = F.softmax(g_logits, dim=-1)\n                pi_gen_eff = pi[..., 0]\n                ac = None\n                if cfg.use_copy_head:\n                    ac, pn = _copy_attn()\n                    if pn is not None:\n                        pi_gen_eff = pi_gen_eff + (pi[..., 1 : 1 + chc] * torch.nan_to_num(pn, nan=1.0).transpose(1, 2)).sum(dim=-1)\n                for k, (_, _, pnk) in enumerate(branches):\n                    pi_gen_eff = pi_gen_eff + pi[..., 1 + chc + k] * pnk\n                p_mix = pi_gen_eff.unsqueeze(-1) * p_gen\n                if ac is not None:\n                    ic = input_ids.unsqueeze(1).expand(B, T, T)\n                    if getattr(cfg, "copy_induction_head", False) and chc >= 4 and T >= 2:\n                        for hi in range(3):\n                            p_mix = p_mix.scatter_add(2, ic, pi[..., 1 + hi : 2 + hi] * torch.nan_to_num(ac[:, hi], nan=0.0))\n                        cont_i = torch.zeros((B, T), dtype=torch.int64, device=input_ids.device)\n                        cont_i[:, :-1] = input_ids[:, 1:]\n                        p_mix = p_mix.scatter_add(2, cont_i.unsqueeze(1).expand(B, T, T), pi[..., 4:5] * torch.nan_to_num(ac[:, 3], nan=0.0))\n                    else:\n                        for hi in range(chc):\n                            p_mix = p_mix.scatter_add(2, ic, pi[..., 1 + hi : 2 + hi] * torch.nan_to_num(ac[:, hi], nan=0.0))\n                if T >= 2:\n                    cont = torch.zeros((B, T), dtype=torch.int64, device=input_ids.device)\n                    cont[:, :-1] = input_ids[:, 1:]\n                    isuf = cont.unsqueeze(1).expand(B, T, T)\n                    for k, (wk, dn, _) in enumerate(branches):\n                        p_mix = p_mix.scatter_add(2, isuf, (pi[..., 1 + chc + k] / dn).unsqueeze(-1) * wk)\n            else:\n                if cfg.use_suffix_branch:\n                    attn_suf, has_suf, max_len = self._suffix_weights(mp)\n                else:\n                    attn_suf, has_suf, max_len = None, torch.zeros((B, T), dtype=torch.bool, device=input_ids.device), torch.zeros((B, T), dtype=torch.float32, device=input_ids.device)\n                g_logits = self.gate_proj(torch.cat([h, torch.stack([has_suf.to(h.dtype), (max_len / 4.0).to(h.dtype)], dim=-1)], dim=-1)).float()\n                if hc == 1:\n                    if not cfg.use_copy_head:\n                        g_logits[..., 1] = float("-inf")\n                    if not cfg.use_suffix_branch:\n                        g_logits[..., 2] = float("-inf")\n                    else:\n                        g_logits[..., 2] = torch.where(has_suf, g_logits[..., 2], torch.full_like(g_logits[..., 2], float("-inf")))\n                pi = F.softmax(g_logits, dim=-1)\n                if cfg.use_copy_head:\n                    ac, pn = _copy_attn()\n                    pi_gen_eff = pi[..., 0] + (pi[..., 1 : 1 + hc] * torch.nan_to_num(pn, nan=1.0).transpose(1, 2)).sum(dim=-1) if pn is not None else pi[..., 0]\n                    p_mix = pi_gen_eff.unsqueeze(-1) * p_gen\n                    ic = input_ids.unsqueeze(1).expand(B, T, T)\n                    if getattr(cfg, "copy_induction_head", False) and hc >= 4 and T >= 2:\n                        for hi in range(3):\n                            p_mix = p_mix.scatter_add(2, ic, pi[..., 1 + hi : 2 + hi] * torch.nan_to_num(ac[:, hi], nan=0.0))\n                        cont_i = torch.zeros((B, T), dtype=torch.int64, device=input_ids.device)\n                        cont_i[:, :-1] = input_ids[:, 1:]\n                        p_mix = p_mix.scatter_add(2, cont_i.unsqueeze(1).expand(B, T, T), pi[..., 4:5] * torch.nan_to_num(ac[:, 3], nan=0.0))\n                    else:\n                        for hi in range(hc):\n                            p_mix = p_mix.scatter_add(2, ic, pi[..., 1 + hi : 2 + hi] * ac[:, hi])\n                else:\n                    p_mix = pi[..., 0:1] * p_gen\n                if cfg.use_suffix_branch and attn_suf is not None and T >= 2:\n                    cont = torch.zeros((B, T), dtype=torch.int64, device=input_ids.device)\n                    cont[:, :-1] = input_ids[:, 1:]\n                    p_mix = p_mix.scatter_add(2, cont.unsqueeze(1).expand(B, T, T), pi[..., 2:3] * attn_suf)\n            log_p = torch.log(p_mix.clamp_min(1e-30))\n\n        if self.corpus_memory is not None:\n            log_p = self.corpus_memory.mix(log_p, h, input_ids, doc_ids)\n\n        loss = None\n        if labels is not None:\n            loss = F.cross_entropy(log_p[:, :-1, :].reshape(-1, cfg.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100)\n        return CausalLMOutputWithPast(loss=loss, logits=log_p)\n'
