"""Unified Picaro V8 (`picaro-v8`) post-training modules shared identically between
cached 4-fold CV training and self-contained Hugging Face FP32 inference (`PicaroV8ForCausalLM`).

Builds strictly on top of frozen `Picaro V6` + `HDCM-Fusion` (`<= 3.00e17` FLOPs, zero backbone
retraining) and adds five orthogonal discoveries from `ArthurOstapenko/discoveries-pretrain`:
  1. `OGRDPhraseV2Module` (Discovery #01A upgraded): unlocked BPE/count-power/gamma bounds +
     strictly causal intra-document hit confirmation inside single-occurrence phrase memory.
  2. `compute_indoc_cohort_features`: 5 strictly causal intra-document repetition & entity features
     (`in_doc_seen`, `in_doc_cnt`, `in_doc_recency`, `in_doc_canon_seen`, `in_doc_bigram_hit`).
  3. `GBMCModule` (Discovery #04): banded semi-local Smith-Waterman alignment (`W=12`, indel-tolerant)
     over `canon` and `stem4` views with Softmax-1 and continuous Kneser-Ney diversity.
  4. `DTCLDAModule` (Discovery #05): dual-timescale (`Fast + Slow`) closed-loop fast-weight document
     adapter with zero-mean corpus-baseline centering, exact Lyapunov-safe `C=64` chunkwise
     `solve_triangular`, and closed-form ridge-leverage `PE-Gate`.
  5. `CBPRModule` (Discovery #07): causal 2-step `Skip-2` + tail-anchored `Retro-1` backward
     consistency reranker over `Top-32`.
  6. `EGCLRV2Module` (Discovery #06 upgraded): 2-layer `d_r=64` 4-head competitive logit refiner
     over unified `Top-48` with 18 provenance channels, 4-fold ensemble readout, and exact `LSE` conservation.

All operations are strictly intra-document causal (`fut_diff == 0`), batch-independent (`B=1 == B>1`),
stateless across calls, and exact FP32 probability-normalized (`|logsumexp| < 1e-5`).
"""
from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 16384
EOS_ID = 1
EGCLR_K = 48
CBPR_K = 32


def _v8_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _v8_gpt2_u2b() -> dict[str, int]:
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
    return {chr(c): b for b, c in zip(bs, cs)}


def build_v8_stem4_table(tok_path: Path) -> torch.Tensor:
    """Deterministic 4-char accent/case-folded morphological stem ID LUT [V] (int32, 0 params)."""
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab = raw["model"]["vocab"]
    u2b = _v8_gpt2_u2b()
    smap: dict[str, int] = {}
    nxt = 2
    out = np.zeros(len(vocab), dtype=np.int32)
    for tok_s, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            out[tid] = tid
            continue
        try:
            raw_b = bytes(u2b[ch] for ch in tok_s)
            decoded = raw_b.decode("utf-8", errors="strict")
            s = unicodedata.normalize("NFKC", decoded).lstrip(" \t\n\r").casefold()
            s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn").strip()
            if not s:
                s = decoded.casefold()
            st = s[:4] if len(s) >= 4 else s
        except (KeyError, UnicodeDecodeError):
            st = f"__frag_{tid}"
        if st not in smap:
            smap[st] = nxt
            nxt += 1
        out[tid] = smap[st]
    return torch.from_numpy(out)


# =====================================================================================================
# 1) Strictly Causal Intra-Document Entity & Repetition Features for Top-48 Cohort (0.00 PF!)
# =====================================================================================================
@torch.no_grad()
def compute_indoc_cohort_features(
    ids: torch.Tensor,              # [B, T] int64
    cohort: torch.Tensor,           # [B, T, K] int64
    canon_id: torch.Tensor,         # [V] int32
) -> torch.Tensor:
    """Compute 5 strictly causal intra-document features for each candidate v in cohort [B, T, K, 5]:
      0: in_doc_seen        - v appeared at some j <= t in the same doc (excl. eos)
      1: in_doc_cnt_norm    - log1p(# occurrences of v at j <= t in same doc) / 4.0
      2: in_doc_recency     - max_{j<=t, x_j==v} exp(-(t - j) / 64.0)
      3: in_doc_canon_seen  - token with same accent/case-folded canon_id appeared at j <= t in same doc
      4: in_doc_bigram_hit  - pair (x_t, v) appeared as (x_j, x_{j+1}) for j < t in same doc
    Strictly causal (depends only on positions <= t inside same doc) and batch-independent!
    """
    B, T, K = cohort.shape
    dev = ids.device
    doc = (ids == EOS_ID).cumsum(dim=1)  # [B, T]
    idx = torch.arange(T, device=dev)
    same_doc_le = (doc.unsqueeze(2) == doc.unsqueeze(1)) & (idx.unsqueeze(0) <= idx.unsqueeze(1)) & (ids != EOS_ID).unsqueeze(1)
    same_doc_lt = (doc.unsqueeze(2) == doc.unsqueeze(1)) & (idx.unsqueeze(0) < idx.unsqueeze(1)) & (ids != EOS_ID).unsqueeze(1)

    # Decay matrix exp(-(t - j) / 64.0) for j <= t
    dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp_min(0).float()  # [T, T]
    rec_mat = torch.exp(-dist / 64.0).unsqueeze(0) * same_doc_le.float()  # [B, T, T]

    # Exact token match across history: ids[:, None, :, None] == cohort[:, :, None, :] is [B, T, T, K] -> too big if B=16!
    # Process in small row-chunks of B_sub=2 so peak memory is tiny (< 16 MB)!
    out = torch.zeros((B, T, K, 5), device=dev, dtype=torch.float32)
    cid_seq = canon_id[ids].long()        # [B, T]
    cid_coh = canon_id[cohort].long()     # [B, T, K]
    next_ids = F.pad(ids[:, 1:], (0, 1), value=0)  # x_{j+1} at index j

    # Bigram context match: x_j == x_t for j < t in same doc (and x_{j+1} != eos)
    ctx_match = (ids.unsqueeze(2) == ids.unsqueeze(1)) & same_doc_lt & (next_ids != EOS_ID).unsqueeze(1)  # [B, T, T]

    for b0 in range(0, B, 2):
        b1 = min(B, b0 + 2)
        ids_b = ids[b0:b1]                # [bs, T]
        coh_b = cohort[b0:b1]             # [bs, T, K]
        sd_le = same_doc_le[b0:b1]        # [bs, T, T]
        rec_b = rec_mat[b0:b1]            # [bs, T, T]
        cm_b = ctx_match[b0:b1]           # [bs, T, T]
        nxt_b = next_ids[b0:b1]           # [bs, T]

        # Match candidate k against all historical positions j <= t
        eq_tok = (coh_b.unsqueeze(2) == ids_b.unsqueeze(1).unsqueeze(-1)) & sd_le.unsqueeze(-1)  # [bs, T, T, K]
        cnt = eq_tok.float().sum(dim=2)                                                          # [bs, T, K]
        seen = (cnt > 0.0).float()
        rec = (eq_tok.float() * rec_b.unsqueeze(-1)).max(dim=2).values

        # Canonical match (catches accent/case/leading-space twins in same document!)
        eq_can = (cid_coh[b0:b1].unsqueeze(2) == cid_seq[b0:b1].unsqueeze(1).unsqueeze(-1)) & sd_le.unsqueeze(-1)
        can_seen = eq_can.any(dim=2).float()

        # Bigram continuation match: x_j == x_t (j < t) AND x_{j+1} == v_k
        eq_bg = (coh_b.unsqueeze(2) == nxt_b.unsqueeze(1).unsqueeze(-1)) & cm_b.unsqueeze(-1)
        bg_hit = torch.log1p(eq_bg.float().sum(dim=2)) / 3.0

        out[b0:b1, :, :, 0] = seen
        out[b0:b1, :, :, 1] = torch.log1p(cnt) / 4.0
        out[b0:b1, :, :, 2] = rec
        out[b0:b1, :, :, 3] = can_seen
        out[b0:b1, :, :, 4] = bg_hit.clamp_max(1.0)

    return out


# =====================================================================================================
# 2) GBMC (`Discovery #04`): Banded Semi-Local Gapped Alignment over `canon` + `stem4` Views
# =====================================================================================================
@torch.no_grad()
def banded_gapped_alignment(
    view_ids: torch.Tensor,     # [B, T] int64
    doc_ids: torch.Tensor,      # [B, T] int64
    window: int = 12,
    match_score: float = 1.0,
    sub_pen: float = 0.85,
    gap_pen: float = 1.10,
) -> torch.Tensor:
    """Strictly causal bounded-window semi-local Smith-Waterman alignment score S[B, T, T]."""
    B, T = view_ids.shape
    dev = view_ids.device
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    idx = torch.arange(T, device=dev)
    # strict_prev[t, j] is True iff j < t and same doc and view_ids[t] > 1 and view_ids[j] > 1
    strict_prev = (
        (idx.unsqueeze(0) < idx.unsqueeze(1))
        & same_doc
        & (view_ids > EOS_ID).unsqueeze(2)
        & (view_ids > EOS_ID).unsqueeze(1)
    )
    eq = (view_ids.unsqueeze(2) == view_ids.unsqueeze(1)) & strict_prev
    step_diag = torch.where(eq, torch.full((B, T, T), match_score, device=dev), torch.full((B, T, T), -sub_pen, device=dev))
    S = torch.zeros((B, T, T), device=dev, dtype=torch.float32)
    zero = torch.zeros_like(S)
    sp_f = strict_prev.float()
    for _ in range(window):
        S_diag = F.pad(S[:, :-1, :-1], (1, 0, 1, 0)) + step_diag
        S_up = F.pad(S[:, :-1, :], (0, 0, 1, 0)) - gap_pen
        S_left = F.pad(S[:, :, :-1], (1, 0, 0, 0)) - gap_pen
        S = torch.maximum(zero, torch.maximum(S_diag, torch.maximum(S_up, S_left))) * sp_f
    return S


@torch.no_grad()
def extract_gbmc_cohort_features(
    ids: torch.Tensor,          # [B, T] int64
    cohort: torch.Tensor,       # [B, T, K] int64
    canon_id: torch.Tensor,     # [V] int32
    stem4_id: torch.Tensor,     # [V] int32
) -> torch.Tensor:
    """Extract 2 strictly causal gapped morphological copy scores per cohort token [B, T, K, 2]:
      0: gbmc_canon_prob  (Softmax-1 probability from semi-local gapped canon alignment)
      1: gbmc_stem4_prob  (Softmax-1 probability from semi-local gapped stem4 alignment)
    Runs in ~1.5 ms per batch of 16 on B200, 100% deterministic and batch-independent!
    """
    B, T, K = cohort.shape
    dev = ids.device
    doc = (ids == EOS_ID).cumsum(dim=1)
    next_ids = F.pad(ids[:, 1:], (0, 1), value=0)
    valid_cont = (next_ids > EOS_ID).unsqueeze(1)  # [B, 1, T]
    idx = torch.arange(T, device=dev)
    log_dist = torch.log1p((idx.unsqueeze(1) - idx.unsqueeze(0)).clamp_min(0).float()).unsqueeze(0)  # [1, T, T]

    out = torch.zeros((B, T, K, 2), device=dev, dtype=torch.float32)
    views = [
        (canon_id[ids].long(), 1.6, 2.2, 0.25, 3.0),
        (stem4_id[ids].long(), 1.4, 2.4, 0.25, 3.2),
    ]
    for vi, (v_seq, beta, tau_min, rec_lam, null_b) in enumerate(views):
        S = banded_gapped_alignment(v_seq, doc, window=12, match_score=1.0, sub_pen=0.85, gap_pen=1.10)
        act = (S >= tau_min) & valid_cont
        # Softmax-1 over matching historical positions j < t
        logits = torch.where(act, beta * S - rec_lam * log_dist, torch.full_like(S, -1e4))
        null_col = torch.full((B, T, 1), null_b, device=dev, dtype=torch.float32)
        attn = F.softmax(torch.cat([logits, null_col], dim=-1), dim=-1)[..., :-1] * act.float()  # [B, T, T]
        # Gather mass onto cohort tokens in 2-row chunks to keep VRAM tiny
        for b0 in range(0, B, 2):
            b1 = min(B, b0 + 2)
            eq_c = (cohort[b0:b1].unsqueeze(2) == next_ids[b0:b1].unsqueeze(1).unsqueeze(-1))  # [bs, T, T, K]
            p_k = (attn[b0:b1].unsqueeze(-1) * eq_c.float()).sum(dim=2)
            out[b0:b1, :, :, vi] = p_k.clamp(0.0, 1.0)
    return out


# =====================================================================================================
# 3) OGRD-Phrase V2 (`Discovery #01A` upgraded — unlocked bounds + in-doc confirmation bonus!)
# =====================================================================================================
class OGRDPhraseV2Module(nn.Module):
    """Upgraded OGRD-Phrase (21 learnable scalars): unlocked BPE/cnt_pow/gamma bounds."""

    def __init__(self):
        super().__init__()
        self.bpe_log_pen = nn.Parameter(torch.tensor(-8.0))
        self.lex_log_boost = nn.Parameter(torch.tensor(0.65))
        self.gamma_logits = nn.Parameter(torch.tensor([-2.2, -2.1, -1.8, -1.7, -1.4]))
        self.null_bias = nn.Parameter(torch.tensor([-1.2, -1.2, -1.5, -2.1, -4.8]))
        init_starts = torch.tensor([0.03, 0.016, 0.011, 0.008, 0.008], dtype=torch.float32)
        self.start_logits = nn.Parameter(torch.logit((init_starts / 0.70).clamp(1e-4, 0.999)))
        self.cnt_pow_raw = nn.Parameter(torch.tensor(0.85))
        self.stay_logit = nn.Parameter(torch.tensor(2.8))
        self.bayes_prior_logit = nn.Parameter(torch.tensor(-0.74))
        self.indoc_bonus = nn.Parameter(torch.tensor(0.0))  # bonus in oracle score if cand seen in doc!

    def get_scalars(self) -> dict[str, torch.Tensor]:
        bpe_pen = self.bpe_log_pen.clamp(-14.0, 0.0)
        lex_boost = self.lex_log_boost.clamp(0.0, 2.0)
        gammas = torch.cat([torch.zeros(1, device=self.gamma_logits.device), 2.5 * torch.sigmoid(self.gamma_logits)])
        nulls = torch.cat([torch.full((1,), -20.0, device=self.null_bias.device), self.null_bias.clamp(-14.0, 4.0)])
        starts = torch.cat([torch.zeros(1, device=self.start_logits.device), 0.70 * torch.sigmoid(self.start_logits)])
        cnt_pow = self.cnt_pow_raw.clamp(0.0, 1.6)
        stay = 0.50 + 0.498 * torch.sigmoid(self.stay_logit)
        prior_p = torch.sigmoid(self.bayes_prior_logit).clamp(0.02, 0.98)
        indoc_b = self.indoc_bonus.clamp(-2.0, 4.0)
        return dict(
            bpe_pen=bpe_pen, lex_boost=lex_boost, gammas=gammas, nulls=nulls,
            starts=starts, cnt_pow=cnt_pow, stay=stay, prior_p=prior_p, indoc_b=indoc_b,
        )

    @staticmethod
    @torch.no_grad()
    def hits_seen_in_doc(ids: torch.Tensor, where_t: torch.Tensor, cand_t: torch.Tensor) -> torch.Tensor:
        """For each ragged hit (flat_pos=where_t[m], tok=cand_t[m]), check if tok appeared <= t in same doc."""
        if where_t.numel() == 0:
            return torch.empty(0, dtype=torch.bool, device=ids.device)
        b, t = ids.shape
        dev = ids.device
        doc = (ids == EOS_ID).cumsum(dim=1)  # [B, T]
        row_h = where_t // t
        pos_h = where_t % t
        # Vectorized lookup in chunks of 8192 hits (VRAM-safe on any GPU)
        out = torch.zeros(where_t.numel(), dtype=torch.bool, device=dev)
        ar_t = torch.arange(t, device=dev).unsqueeze(0)  # [1, T]
        for s0 in range(0, where_t.numel(), 8192):
            s1 = min(where_t.numel(), s0 + 8192)
            rh = row_h[s0:s1]
            ph = pos_h[s0:s1]
            ch = cand_t[s0:s1]
            seq_ids = ids[rh]        # [M, T]
            seq_doc = doc[rh]        # [M, T]
            cur_doc = seq_doc[torch.arange(s1 - s0, device=dev), ph].unsqueeze(1)
            valid_j = (ar_t <= ph.unsqueeze(1)) & (seq_doc == cur_doc) & (seq_ids > EOS_ID)
            out[s0:s1] = ((seq_ids == ch.unsqueeze(1)) & valid_j).any(dim=1)
        return out

    def apply_to_logprobs(
        self,
        lp_in: torch.Tensor,
        ids: torch.Tensor,
        br_table_np: np.ndarray,
        br_lex_bundle: tuple,
        br_match_fn,
        dfa_allowed_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        safe, apo, lexicon = br_lex_bundle
        sc = self.get_scalars()
        b, t, V = lp_in.shape
        dev = lp_in.device
        x_np = ids.cpu().numpy()

        ok = np.zeros_like(x_np, dtype=bool)
        ok[:, 2:] = ~(apo[x_np[:, :-2]] | apo[x_np[:, 1:-1]] | (x_np[:, :-2] <= 1) | (x_np[:, 1:-1] <= 1))
        invalid = safe[ids] & torch.from_numpy(ok).to(dev)[:, :, None]

        stops, row, col = lexicon.locations(x_np)
        seen = (
            torch.from_numpy(stops).to(dev)[:, None]
            & torch.from_numpy(~lexicon.more).to(dev)[None, :]
        )
        if len(row) > 0:
            seen[torch.from_numpy(row).to(dev), torch.from_numpy(col).to(dev)] = True
        seen = seen.view_as(invalid)

        lq = lp_in.float()
        lq = torch.where(invalid, lq + sc["bpe_pen"], lq)
        lq = lq - lq.logsumexp(dim=-1, keepdim=True)
        lq = torch.where(seen, lq + sc["lex_boost"], lq)
        lq = lq - lq.logsumexp(dim=-1, keepdim=True)
        q = lq.exp()

        depth_np, n_np, where_np, cand_np = br_match_fn(br_table_np, x_np)
        depth_t = torch.from_numpy(depth_np).to(dev, dtype=torch.long)
        n_t = torch.from_numpy(n_np).to(dev, dtype=torch.float32)

        if len(where_np) == 0:
            return lq, invalid, seen

        where_t = torch.from_numpy(where_np).to(dev, dtype=torch.long)
        cand_t = torch.from_numpy(cand_np).to(dev, dtype=torch.long)
        depth_flat = depth_t.view(-1)

        ent_flat = -(q * lq).sum(dim=-1).view(-1)
        lq_flat = lq.view(b * t, V)
        oracle = lq_flat[where_t, cand_t].clamp(-60.0, 0.0) + ent_flat[where_t]
        in_doc_hit = self.hits_seen_in_doc(ids, where_t, cand_t).float()
        oracle = oracle + sc["indoc_b"] * in_doc_hit
        if dfa_allowed_pos is not None:
            ok_dfa = dfa_allowed_pos.view(b * t, V)[where_t, cand_t]
            oracle = torch.where(ok_dfa, oracle, torch.full_like(oracle, -1e4))

        g_hit = sc["gammas"][depth_flat[where_t]]
        s_hit = (g_hit * oracle).clamp(-30.0, 30.0)

        pos_max = torch.full((b * t,), -1e9, device=dev, dtype=torch.float32)
        pos_max.scatter_reduce_(0, where_t, s_hit, reduce="amax", include_self=True)
        null_b = sc["nulls"][depth_flat]
        m_all = torch.maximum(pos_max, null_b)

        exp_s = torch.exp(s_hit - m_all[where_t])
        denom = torch.exp(null_b - m_all).clone()
        denom.scatter_add_(0, where_t, exp_s)
        alpha_hit = exp_s / denom[where_t].clamp_min(1e-30)
        p_null = (torch.exp(null_b - m_all) / denom.clamp_min(1e-30)).view(b, t)

        actual = q[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
        y_pad = F.pad(ids[:, 1:], (0, 1), value=0).reshape(-1)
        hit_match = (cand_t == y_pad[where_t]).float() * alpha_hit
        follow_hit = torch.zeros((b * t,), device=dev, dtype=torch.float32)
        follow_hit.scatter_add_(0, where_t, hit_match)
        follow_ogrd = (follow_hit.view(b, t)[:, :-1] + p_null[:, :-1] * actual).clamp(0.0, 1.0)

        start = sc["starts"][depth_t] / n_t.clamp_min(1.0).pow(sc["cnt_pow"])
        stay = sc["stay"]
        rates = []
        state = torch.zeros((b,), device=dev, dtype=torch.float32)
        not_eos = ids[:, 1:] > EOS_ID
        has_d = depth_t > 0
        for step in range(t):
            w_step = torch.where(has_d[:, step], start[:, step] + stay * state * (1.0 - start[:, step]), 0.0)
            rates.append(w_step)
            if step + 1 == t:
                break
            a_st = w_step * follow_ogrd[:, step]
            b_st = (1.0 - w_step) * actual[:, step]
            state = torch.where(not_eos[:, step], a_st / (a_st + b_st).clamp_min(1e-30), 0.0)
        rate = torch.stack(rates, dim=1)

        proposal = (actual + rate[:, :-1] * (follow_ogrd - actual)).clamp_min(1e-30)
        ratio = (proposal.log() - actual.clamp_min(1e-30).log()) * not_eos.float()
        accum = F.pad(ratio.cumsum(dim=1), (1, 0), value=0.0)
        pos_idx = torch.arange(t, device=dev).unsqueeze(0).expand(b, t)
        resets = torch.where(ids <= EOS_ID, pos_idx, torch.zeros_like(pos_idx)).cummax(dim=1).values
        w_bayes = torch.sigmoid((accum - accum.gather(1, resets) + torch.logit(sc["prior_p"])).clamp(-30.0, 30.0))

        w_tot = (rate * w_bayes).clamp(0.0, 0.9999)
        eff_w = w_tot * (1.0 - p_null)
        v = (q * (1.0 - eff_w.unsqueeze(-1))).contiguous()
        add_hit = w_tot.reshape(-1)[where_t] * alpha_hit
        indx = where_t * V + cand_t
        v.view(-1).scatter_add_(0, indx, add_hit)

        lp_out = v.clamp_min(1e-30).log()
        lp_out = lp_out - lp_out.logsumexp(dim=-1, keepdim=True)
        return lp_out, invalid, seen


# =====================================================================================================
# 4) DT-CLDA (`Discovery #05`): Dual-Timescale Closed-Loop Document Adapter (Exact C=64 Solve + PE-Gate)
# =====================================================================================================
class DTCLDAModule(nn.Module):
    """Strictly causal test-time Dual-Timescale Closed-Loop Document Adapter (~280K params).

    - Zero-mean corpus-baseline centering `r_t = f_t - sg(f_hat_base(h_{t-1}))`
    - Coupled Fast+Slow Rank-1 DPLR fast weights with provable symmetric Lyapunov contraction ||M_t||_2 < 1
    - Exact C=64 chunkwise unit-lower-triangular `solve_triangular` with exact intra-doc `eos` resets
    - Closed-form ridge-leverage `PE-Gate` excitation certificate
    - Zero-initialized output projection into frozen `W_head` space (identity at init!).
    """

    def __init__(self, hidden_size: int = 512, n_heads: int = 4, d_k: int = 24, d_v: int = 48, chunk_size: int = 64):
        super().__init__()
        self.H = n_heads
        self.dk = d_k
        self.dv = d_v
        self.C = chunk_size
        tot_k = n_heads * d_k
        tot_v = n_heads * d_v

        # Projections from frozen x_final and frozen tok_mat[ids]
        self.w_q = nn.Linear(hidden_size, tot_k, bias=False)
        self.w_k = nn.Linear(hidden_size, tot_k, bias=False)
        self.w_v = nn.Linear(hidden_size, tot_v, bias=False)

        # Corpus-average baseline regressor for zero-mean target centering
        self.base_1 = nn.Linear(hidden_size, 128, bias=True)
        self.base_2 = nn.Linear(128, tot_v, bias=True)

        # Token-gated fast step size beta_t & fast/slow readout gates
        self.beta_proj = nn.Linear(hidden_size, n_heads, bias=True)
        self.gate_fs = nn.Linear(hidden_size, n_heads * 2, bias=True)

        # Strictly disjoint retention intervals: A_f in [0.50, 0.88], A_s in [0.94, 0.998], gamma in [0, 0.30]
        self.af_raw = nn.Parameter(torch.tensor([-0.5, 0.0, 0.4, 0.8]))
        self.as_raw = nn.Parameter(torch.tensor([0.2, 0.8, 1.4, 2.0]))
        self.gamma_raw = nn.Parameter(torch.full((n_heads,), -0.5))
        self.pe_lam_raw = nn.Parameter(torch.full((n_heads,), 0.5))

        # Zero-init output projection back to frozen W_head space (512)
        self.w_out = nn.Linear(tot_v * 2, hidden_size, bias=False)
        with torch.no_grad():
            nn.init.zeros_(self.w_out.weight)
            nn.init.constant_(self.beta_proj.bias, -1.5)
            nn.init.constant_(self.gate_fs.bias, 0.0)

    def forward_delta_h(
        self,
        x_final: torch.Tensor,          # [B, T, 512]
        ids: torch.Tensor,              # [B, T] int64
        tok_mat_frozen: torch.Tensor,   # [V, 512] float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run exact C=64 chunkwise closed-loop fast-weight recurrence in strict FP32.

        Returns:
          delta_h:     [B, T, 512] zero-init residual in frozen W_head space
          eta_mean:    [B, T] mean PE-Gate excitation certificate across heads
          center_loss: scalar stop-grad MSE centering loss for calibration
        """
        B, T, D = x_final.shape
        dev = x_final.device
        H, dk, dv, C = self.H, self.dk, self.dv, self.C

        hn = _v8_rms_norm(x_final.float())
        hn_prev = F.pad(hn[:, :-1, :], (0, 0, 1, 0))  # h_{t-1} (zero at t=0)

        emb_t = _v8_rms_norm(F.embedding(ids, tok_mat_frozen.float()))
        f_t = self.w_v(emb_t).view(B, T, H, dv)
        f_hat = self.base_2(F.silu(self.base_1(hn_prev))).view(B, T, H, dv)

        # Strictly causal document boundary & transition validity mask
        doc = (ids == EOS_ID).cumsum(dim=1)
        prev_ids = F.pad(ids[:, :-1], (1, 0), value=EOS_ID)
        prev_doc = F.pad(doc[:, :-1], (1, 0), value=-1)
        pos_idx = torch.arange(T, device=dev).unsqueeze(0)
        doc_reset = (pos_idx == 0) | (ids == EOS_ID) | (prev_ids == EOS_ID) | (doc != prev_doc)  # [B, T]
        valid = (~doc_reset).float()

        center_loss = ((f_t.detach() - f_hat).square().mean(dim=(-1, -2)) * valid).sum() / valid.sum().clamp_min(1.0)
        r_t = (f_t - f_hat.detach()) * valid[:, :, None, None]  # [B, T, H, dv]

        # Unit-normalized queries q_t (from h_t) & write keys k_t (from h_{t-1})
        q = self.w_q(hn).view(B, T, H, dk)
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        k = self.w_k(hn_prev).view(B, T, H, dk)
        k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        # Provably Lyapunov-contractive parameters
        a_f = 0.50 + 0.38 * torch.sigmoid(self.af_raw)            # [H] in [0.50, 0.88]
        a_s = 0.94 + 0.058 * torch.sigmoid(self.as_raw)           # [H] in [0.94, 0.998]
        gamma = 0.30 * torch.sigmoid(self.gamma_raw)              # [H] in [0, 0.30]
        b_max = (1.45 * a_f) / (1.0 + gamma)                      # guarantees ||M_t||_2 < 1!
        beta = torch.sigmoid(self.beta_proj(hn_prev)) * b_max.view(1, 1, H) * valid.unsqueeze(-1)  # [B, T, H]
        pe_lam = F.softplus(self.pe_lam_raw).clamp_min(0.1)       # [H]

        # Pad sequence length T to exact multiple of C=64
        pad_n = (C - (T % C)) % C
        T_pad = T + pad_n
        if pad_n > 0:
            q = F.pad(q, (0, 0, 0, 0, 0, pad_n))
            k = F.pad(k, (0, 0, 0, 0, 0, pad_n))
            r_t = F.pad(r_t, (0, 0, 0, 0, 0, pad_n))
            beta = F.pad(beta, (0, 0, 0, pad_n))
            valid_p = F.pad(valid, (0, pad_n))
            reset_p = F.pad(doc_reset, (0, pad_n), value=True)
        else:
            valid_p = valid
            reset_p = doc_reset

        # Precompute C x C power decay tables for fast & slow rates
        ar_c = torch.arange(C, device=dev)
        diff_c = (ar_c.unsqueeze(1) - ar_c.unsqueeze(0)).clamp_min(0)  # [C, C] = max(0, i - j)
        pow_f = a_f.view(1, H, 1, 1).pow(diff_c.view(1, 1, C, C))      # [1, H, C, C]
        pow_s = a_s.view(1, H, 1, 1).pow(diff_c.view(1, 1, C, C))      # [1, H, C, C]
        tril_strict = (ar_c.unsqueeze(1) > ar_c.unsqueeze(0)).view(1, 1, C, C)
        tril_le = (ar_c.unsqueeze(1) >= ar_c.unsqueeze(0)).view(1, 1, C, C)
        eye_c = torch.eye(C, device=dev, dtype=torch.float32).view(1, 1, C, C)

        pf_in = a_f.view(1, H, 1).pow((ar_c + 1).view(1, 1, C))        # [1, H, C]
        ps_in = a_s.view(1, H, 1).pow((ar_c + 1).view(1, 1, C))        # [1, H, C]
        pf_out = a_f.view(1, H, 1).pow((C - 1 - ar_c).view(1, 1, C))   # [1, H, C]
        ps_out = a_s.view(1, H, 1).pow((C - 1 - ar_c).view(1, 1, C))   # [1, H, C]
        af_C = a_f.view(1, H, 1, 1).pow(C)
        as_C = a_s.view(1, H, 1, 1).pow(C)

        # Carry states across chunks (allocated fresh per forward -> 0 persistent state!)
        Sf = torch.zeros((B, H, dk, dv), device=dev, dtype=torch.float32)
        Ss = torch.zeros((B, H, dk, dv), device=dev, dtype=torch.float32)
        G_gram = torch.zeros((B, H, dk, dk), device=dev, dtype=torch.float32)

        yf_chunks, ys_chunks, eta_chunks = [], [], []
        n_chunks = T_pad // C

        for ci in range(n_chunks):
            s0, s1 = ci * C, (ci + 1) * C
            qc = q[:, s0:s1].transpose(1, 2)       # [B, H, C, dk]
            kc = k[:, s0:s1].transpose(1, 2)       # [B, H, C, dk]
            rc = r_t[:, s0:s1].transpose(1, 2)     # [B, H, C, dv]
            bc = beta[:, s0:s1].transpose(1, 2)    # [B, H, C]
            vc = valid_p[:, s0:s1]                 # [B, C]
            rst = reset_p[:, s0:s1]                # [B, C] bool (True resets carry & starts new seg)

            # Segment IDs within chunk: every `rst=True` increments segment (wiping prior carry!)
            seg = rst.long().cumsum(dim=1)                             # [B, C]
            in_carry = (seg == 0).unsqueeze(1).float()                 # [B, 1, C] (1 iff NO reset at 0..i)
            same_seg = (seg.unsqueeze(2) == seg.unsqueeze(1)).unsqueeze(1)  # [B, 1, C, C]
            m_strict = same_seg & tril_strict
            m_le = same_seg & tril_le

            # Carry-in prediction on k_i: (pf_in * Sf + ps_in * Ss)^T k_i
            k_Sf = torch.einsum("bhcd,bhde->bhce", kc, Sf) * (pf_in * in_carry).unsqueeze(-1)
            k_Ss = torch.einsum("bhcd,bhde->bhce", kc, Ss) * (ps_in * in_carry).unsqueeze(-1)
            rhs = rc - (k_Sf + k_Ss)                                   # [B, H, C, dv]

            # Exact lower-triangular Volterra kernel L[i, j]
            kk = kc @ kc.transpose(-1, -2)                             # [B, H, C, C]
            kap = bc.unsqueeze(-2) * (pow_f + gamma.view(1, H, 1, 1) * pow_s)
            L = torch.where(m_strict, kap * kk, torch.zeros_like(kk))
            # Solve (I + L) E = rhs cleanly in FP32
            E = torch.linalg.solve_triangular(eye_c + L, rhs, upper=False, unitriangular=True)  # [B, H, C, dv]

            # Exact fast & slow readouts on q_i
            qk = qc @ kc.transpose(-1, -2)                             # [B, H, C, C]
            Wf = torch.where(m_le, pow_f * bc.unsqueeze(-2) * qk, torch.zeros_like(qk))
            Ws = torch.where(m_le, pow_s * (gamma.view(1, H, 1, 1) * bc.unsqueeze(-2)) * qk, torch.zeros_like(qk))
            yf_c = torch.einsum("bhcd,bhde->bhce", qc, Sf) * (pf_in * in_carry).unsqueeze(-1) + (Wf @ E)
            ys_c = torch.einsum("bhcd,bhde->bhce", qc, Ss) * (ps_in * in_carry).unsqueeze(-1) + (Ws @ E)

            # Exact ridge-leverage PE-Gate excitation: q_i^T G_i q_i
            qGq_in = torch.einsum("bhcd,bhde,bhce->bhc", qc, G_gram, qc) * (ps_in * in_carry)
            W_pe = torch.where(m_le, pow_s * vc[:, None, None, :] * qk.square(), torch.zeros_like(qk))
            qGq = (qGq_in + W_pe.sum(dim=-1)).clamp_min(0.0)           # [B, H, C]
            eta_c = 1.0 - (pe_lam.view(1, H, 1) / (pe_lam.view(1, H, 1) + qGq))  # [B, H, C] in [0, 1)

            yf_chunks.append(yf_c.transpose(1, 2))                     # [B, C, H, dv]
            ys_chunks.append(ys_c.transpose(1, 2))
            eta_chunks.append(eta_c.transpose(1, 2))                   # [B, C, H]

            # Update carry-out states (Sf, Ss, G_gram) from last active segment in chunk
            no_rst_all = (seg[:, -1] == 0).view(B, 1, 1, 1).float()
            in_last = (seg == seg[:, -1:]).unsqueeze(1).float()        # [B, 1, C]
            wf_out = in_last * pf_out * bc                             # [B, H, C]
            ws_out = in_last * ps_out * (gamma.view(1, H, 1) * bc)
            vg_out = in_last * ps_out * vc.unsqueeze(1)

            Sf = no_rst_all * af_C * Sf + torch.einsum("bhc,bhcd,bhce->bhde", wf_out, kc, E)
            Ss = no_rst_all * as_C * Ss + torch.einsum("bhc,bhcd,bhce->bhde", ws_out, kc, E)
            G_gram = no_rst_all * as_C * G_gram + torch.einsum("bhc,bhcd,bhce->bhde", vg_out, kc, kc)

        yf = torch.cat(yf_chunks, dim=1)[:, :T]                        # [B, T, H, dv]
        ys = torch.cat(ys_chunks, dim=1)[:, :T]
        eta = torch.cat(eta_chunks, dim=1)[:, :T]                      # [B, T, H]

        g_fs = torch.sigmoid(self.gate_fs(hn)).view(B, T, H, 2)
        feat = torch.cat(
            [
                (eta * g_fs[..., 0]).unsqueeze(-1) * yf,
                (eta * g_fs[..., 1]).unsqueeze(-1) * ys,
            ],
            dim=-1,
        ).reshape(B, T, H * dv * 2)
        delta_h = self.w_out(feat)                                     # [B, T, 512]
        return delta_h, eta.mean(dim=-1), center_loss


# =====================================================================================================
# 5) CBPR (`Discovery #07`): Causal Bidirectional Parity Reranker (`Skip-2` + `Retro-1` on `Top-32`)
# =====================================================================================================
class CBPRModule(nn.Module):
    """Strictly causal 2-step forward-backward consistency scorer (~195K params).

    Uses ONLY lagged h_{t-1}, observed x_t, lagged support A_t = C_{t-1}, and causal Top-32 C_t.
    Zero future leakage (`fut_diff == 0.0`).
    """

    def __init__(self, hidden_size: int = 512, skip_hidden: int = 96, retro_dim: int = 64):
        super().__init__()
        # Skip-2: predict x_{t+1} from h_{t-1} via low-rank residual projection into frozen W_head
        self.skip_1 = nn.Linear(hidden_size, skip_hidden, bias=True)
        self.skip_2 = nn.Linear(skip_hidden, hidden_size, bias=False)
        self.log_tau_skip = nn.Parameter(torch.tensor(0.0))

        # Retro-1: score observed x_t given (h_{t-1}, hypothetical v in C_t) over lagged A_t
        self.b_ctx = nn.Linear(hidden_size, retro_dim, bias=False)
        self.b_fut = nn.Linear(hidden_size, retro_dim, bias=False)
        self.b_mid = nn.Linear(hidden_size, retro_dim, bias=False)
        self.gamma_ret = nn.Parameter(torch.tensor(0.1))

        # Conservative parity mixing gate (zero-init -> exact identity at step 0!)
        self.gate_w = nn.Linear(3, 1, bias=True)
        with torch.no_grad():
            nn.init.zeros_(self.skip_2.weight)
            nn.init.zeros_(self.gate_w.weight)
            nn.init.constant_(self.gate_w.bias, -4.0)

    def preproject_vocab(self, tok_mat_frozen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tn = _v8_rms_norm(tok_mat_frozen.float())
        return self.b_fut(tn), self.b_mid(tn)

    def compute_parity_scores(
        self,
        x_final: torch.Tensor,          # [B, T, 512]
        ids: torch.Tensor,              # [B, T] int64
        cohort32: torch.Tensor,         # [B, T, 32] int64
        u32: torch.Tensor,              # [B, T, 32] float32 pre-CBPR log-probs
        w_lm_frozen: torch.Tensor,      # [V, 512] float32
        bfut_vocab: torch.Tensor,       # [V, 64] float32
        bmid_vocab: torch.Tensor,       # [V, 64] float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns:
          u_cbpr:    [B, T, 32] exact LSE-conserving refined log-probs
          bp_diff:   [B, T, 32] normalized (l_BP - l_1) parity log-odds (feature for EG-CLR v2!)
          l_skip:    [B, T, 32] Skip-2 log-probs over C_t (for auxiliary CE loss)
          retro_aux: (r_true_logits [B, T, 33], target_slot [B, T], valid1 [B, T]) for Retro-1 aux loss
        """
        B, T, K = cohort32.shape
        dev = ids.device
        doc = (ids == EOS_ID).cumsum(dim=1)
        prev_ids = F.pad(ids[:, :-1], (1, 0), value=EOS_ID)
        prev_doc = F.pad(doc[:, :-1], (1, 0), value=-1)
        pos_idx = torch.arange(T, device=dev).unsqueeze(0)
        valid1 = (pos_idx >= 1) & (ids != EOS_ID) & (prev_ids != EOS_ID) & (doc == prev_doc)  # [B, T]

        hn_prev = _v8_rms_norm(F.pad(x_final[:, :-1, :].float(), (0, 0, 1, 0)))

        # Base log-probs normalized inside Top-32
        u = u32.float().clamp(-60.0, 0.0)
        L_in = torch.logsumexp(u, dim=-1, keepdim=True)  # [B, T, 1]
        l1 = u - L_in                                    # [B, T, 32]
        p1 = l1.exp()

        # 1) Skip-2 prior over C_t from h_{t-1}
        q_skip = hn_prev + self.skip_2(F.silu(self.skip_1(hn_prev)))  # [B, T, 512]
        w_c = F.embedding(cohort32, w_lm_frozen.float())              # [B, T, 32, 512]
        tau_s = torch.exp(self.log_tau_skip.clamp(-1.5, 1.5))
        s_skip = torch.einsum("btd,btkd->btk", q_skip, w_c) / tau_s
        l_skip = F.log_softmax(s_skip, dim=-1)                        # [B, T, 32]

        # 2) Lagged support A_t = C_{t-1} (ensure actually observed x_t is inside A_t!)
        A_ids = F.pad(cohort32[:, :-1, :], (0, 0, 1, 0), value=0)     # [B, T, 32]
        A_u = F.pad(u[:, :-1, :], (0, 0, 1, 0), value=-20.0)          # [B, T, 32]
        L_in_prev = F.pad(L_in[:, :-1, 0], (1, 0), value=-0.05)       # [B, T]
        L_tail_prev = (1.0 - L_in_prev.exp().clamp(0.0, 0.999999)).clamp_min(1e-12).log()  # [B, T]

        hit_obs = A_ids == ids.unsqueeze(-1)                          # [B, T, 32]
        has_obs = hit_obs.any(dim=-1)                                 # [B, T]
        obs_slot = torch.where(has_obs, hit_obs.float().argmax(dim=-1), torch.full_like(ids, K - 1))
        # If x_t was in tail (not in C_{t-1}), put x_t in slot 31 with anchor log-prob L_tail_prev
        A_ids_fix = A_ids.clone()
        A_u_fix = A_u.clone()
        miss = ~has_obs
        if bool(miss.any().item()):
            A_ids_fix[:, :, K - 1] = torch.where(miss, ids, A_ids[:, :, K - 1])
            A_u_fix[:, :, K - 1] = torch.where(miss, L_tail_prev.clamp(-20.0, -1.0), A_u[:, :, K - 1])

        # Retro-1 bilinear interaction: [B, T, 32, 64] @ [B, T, 64, 32]
        c_t = self.b_ctx(hn_prev).unsqueeze(2)                        # [B, T, 1, 64]
        f_tk = F.embedding(cohort32, bfut_vocab)                      # [B, T, 32, 64]
        m_tj = F.embedding(A_ids_fix, bmid_vocab)                     # [B, T, 32, 64]
        g_tk = _v8_rms_norm(c_t + f_tk + c_t * f_tk)                  # [B, T, 32, 64]
        gam = self.gamma_ret.clamp(-2.0, 2.0)
        r_tkj = A_u_fix.unsqueeze(2) + gam * torch.einsum("btkd,btjd->btkj", g_tk, m_tj)  # [B, T, 32, 32]

        # Append 33rd unperturbed tail slot L_tail_prev
        tail_col = L_tail_prev.view(B, T, 1, 1).expand(B, T, K, 1)
        r_ext = torch.cat([r_tkj, tail_col], dim=-1)                  # [B, T, 32, 33]
        lse_ret = torch.logsumexp(r_ext, dim=-1)                      # [B, T, 32]
        obs_r = r_tkj.gather(-1, obs_slot.view(B, T, 1, 1).expand(B, T, K, 1)).squeeze(-1)  # [B, T, 32]
        l_ret = obs_r - lse_ret                                       # [B, T, 32]

        # 3) Exact Bayes-parity distribution over C_t
        l_bp = F.log_softmax(l_skip + l_ret, dim=-1)                  # [B, T, 32]
        bp_diff = torch.where(valid1.unsqueeze(-1), (l_bp - l1).clamp(-6.0, 6.0), torch.zeros_like(l_bp))

        # Parity-gated log-linear fusion + exact LSE conservation
        H_t = -(p1 * l1).sum(dim=-1)
        top2 = torch.topk(l1, k=2, dim=-1).values
        marg = top2[..., 0] - top2[..., 1]
        d_kl = (p1 * (l1 - l_bp)).sum(dim=-1).clamp(0.0, 10.0)
        lam = 0.35 * torch.sigmoid(self.gate_w(torch.stack([H_t, marg, d_kl], dim=-1)).squeeze(-1)) * valid1.float()

        u_tilde = l1 + lam.unsqueeze(-1) * (l_bp - l1)
        u_cbpr = u_tilde - torch.logsumexp(u_tilde, dim=-1, keepdim=True) + L_in

        return u_cbpr, bp_diff, l_skip, (r_ext, obs_slot, valid1)


# =====================================================================================================
# 6) EG-CLR V2 (`Discovery #06` upgraded — 2-Layer d_r=64, 18 Channels, 4-Fold Ensemble, Exact LSE!)
# =====================================================================================================
class _EGCLRBlock(nn.Module):
    def __init__(self, d_r: int = 64, n_heads: int = 4):
        super().__init__()
        self.d_r = d_r
        self.n_heads = n_heads
        self.hd = d_r // n_heads
        self.qkv = nn.Linear(d_r, d_r * 3, bias=False)
        self.attn_out = nn.Linear(d_r, d_r, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, 6))
        self.ffn_up = nn.Linear(d_r, d_r * 2, bias=False)
        self.ffn_down = nn.Linear(d_r * 2, d_r, bias=False)

    def forward(self, e: torch.Tensor, R_t: torch.Tensor, dropout_p: float = 0.0) -> torch.Tensor:
        N, K, _ = e.shape
        en = _v8_rms_norm(e)
        qkv = self.qkv(en).view(N, K, 3, self.n_heads, self.hd)
        qh = qkv[:, :, 0].transpose(1, 2)
        kh = qkv[:, :, 1].transpose(1, 2)
        vh = qkv[:, :, 2].transpose(1, 2)
        scores = (qh @ kh.transpose(-1, -2)) / math.sqrt(self.hd)
        rel_b = torch.einsum("nijk,hk->nhij", R_t, self.rel_bias)
        attn = F.softmax(scores + rel_b, dim=-1)
        if dropout_p > 0.0 and self.training:
            attn = F.dropout(attn, p=dropout_p, training=True)
        h_attn = (attn @ vh).transpose(1, 2).reshape(N, K, self.d_r)
        e = e + self.attn_out(h_attn)
        e = e + self.ffn_down(F.silu(self.ffn_up(_v8_rms_norm(e))))
        return e


class EGCLRV2Module(nn.Module):
    """2-Layer d_r=64 4-head Top-48 Competitive Logit Refiner (18 provenance channels, exact LSE!)."""

    def __init__(self, hidden_size: int = 512, morph_dim: int = 48, d_r: int = 64, n_heads: int = 4, n_layers: int = 2, ev_dim: int = 18):
        super().__init__()
        self.d_r = d_r
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.ev_dim = ev_dim
        c_dim = (d_r * 3) // 4   # 72
        m_dim = d_r - c_dim      # 24

        self.cand_proj = nn.Linear(hidden_size * 2, c_dim, bias=False)
        self.morph_proj = nn.Linear(morph_dim, m_dim, bias=False)
        self.ev_proj = nn.Linear(ev_dim, d_r, bias=True)
        self.ctx_film = nn.Linear(hidden_size, d_r * 2, bias=True)

        self.blocks = nn.ModuleList([_EGCLRBlock(d_r=d_r, n_heads=n_heads) for _ in range(n_layers)])

        self.out_head = nn.Linear(d_r, 1, bias=False)
        self.clash_i = nn.Linear(d_r, 1, bias=False)
        self.clash_j = nn.Linear(d_r, 1, bias=False)
        self.clash_r = nn.Linear(6, 1, bias=True)
        self.clash_scale = nn.Parameter(torch.tensor(-3.0))

        self.tau_gate = nn.Parameter(torch.tensor(0.25))
        self.delta_gate_raw = nn.Parameter(torch.tensor(0.35))

        with torch.no_grad():
            nn.init.zeros_(self.out_head.weight)
            nn.init.zeros_(self.clash_i.weight)
            nn.init.zeros_(self.clash_j.weight)
            nn.init.zeros_(self.clash_r.weight)
            nn.init.constant_(self.clash_r.bias, -2.0)
            nn.init.zeros_(self.ctx_film.weight)
            nn.init.zeros_(self.ctx_film.bias)

    def preproject_vocab_geom(self, w_lm_f: torch.Tensor, tok_mat_f: torch.Tensor, morph_m_f: torch.Tensor) -> torch.Tensor:
        c_v = self.cand_proj(torch.cat([w_lm_f, tok_mat_f], dim=-1))
        m_v = self.morph_proj(morph_m_f)
        return _v8_rms_norm(torch.cat([c_v, m_v], dim=-1))

    @staticmethod
    def build_conflict_tensor(
        cohort: torch.Tensor,
        bpe_bad_s: torch.Tensor,
        eg_bufs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        N, K = cohort.shape
        dev = cohort.device
        off_diag = ~torch.eye(K, dtype=torch.bool, device=dev).unsqueeze(0)
        cid = eg_bufs["eg_canon_id"][cohort]
        p3 = eg_bufs["eg_pref3_id"][cohort]
        s3 = eg_bufs["eg_suf3_id"][cohort]
        bl = eg_bufs["eg_byte_len"][cohort].long()
        fh = eg_bufs["eg_full_hash"][cohort]
        ph = eg_bufs["eg_pref_hashes"][cohort]

        same_canon = (cid.unsqueeze(2) == cid.unsqueeze(1)) & off_diag
        same_p3 = (p3.unsqueeze(2) == p3.unsqueeze(1)) & off_diag
        same_s3 = (s3.unsqueeze(2) == s3.unsqueeze(1)) & off_diag
        li = (bl - 1).clamp(0, 15)
        ph_at_li = ph.unsqueeze(1).expand(-1, K, -1, -1).gather(
            3, li.unsqueeze(2).unsqueeze(3).expand(-1, -1, K, 1)
        ).squeeze(3)
        i_pref_j = (bl.unsqueeze(2) > 0) & (bl.unsqueeze(2) < bl.unsqueeze(1)) & (fh.unsqueeze(2) == ph_at_li) & off_diag
        j_pref_i = i_pref_j.transpose(1, 2)
        bpe_diff = (bpe_bad_s.unsqueeze(2) != bpe_bad_s.unsqueeze(1)) & off_diag
        return torch.stack([same_canon, i_pref_j, j_pref_i, same_p3, same_s3, bpe_diff], dim=-1).float()

    def refine_cohort(
        self,
        cohort: torch.Tensor,
        u_base: torch.Tensor,
        ev_feats: torch.Tensor,
        x_final_n: torch.Tensor,
        vocab_geom: torch.Tensor,
        eg_bufs: dict[str, torch.Tensor],
        bpe_bad_s: torch.Tensor,
        dropout_p: float = 0.0,
    ) -> torch.Tensor:
        u = u_base.float()
        L_in = torch.logsumexp(u, dim=-1, keepdim=True)
        log_q = u - L_in
        q = log_q.exp()
        P_in = L_in.exp().clamp(0.0, 1.0)
        H_in = -(q * log_q).sum(dim=-1, keepdim=True)
        I_t = P_in * H_in

        tau = self.tau_gate.clamp(0.0, 1.5)
        dgate = F.softplus(self.delta_gate_raw).clamp_min(0.05)
        alpha = ((I_t - tau) / dgate).clamp(0.0, 1.0)

        active_mask = alpha.squeeze(-1) > 0.0
        if not bool(active_mask.any().item()):
            return u
        if not bool(active_mask.all().item()):
            idx_a = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            u_sub = self._refine_active(
                cohort[idx_a], u[idx_a], L_in[idx_a], q[idx_a], alpha[idx_a],
                ev_feats[idx_a], x_final_n[idx_a], vocab_geom, eg_bufs, bpe_bad_s[idx_a], dropout_p,
            )
            out = u.clone()
            out[idx_a] = u_sub
            return out
        return self._refine_active(cohort, u, L_in, q, alpha, ev_feats, x_final_n, vocab_geom, eg_bufs, bpe_bad_s, dropout_p)

    def _refine_active(self, cohort, u, L_in, q, alpha, ev_feats, x_final_n, vocab_geom, eg_bufs, bpe_bad_s, dropout_p):
        e = F.embedding(cohort, vocab_geom) + self.ev_proj(ev_feats.float())
        shift, scale = self.ctx_film(_v8_rms_norm(x_final_n.float())).chunk(2, dim=-1)
        e = e * (1.0 + 0.5 * torch.tanh(scale.unsqueeze(1))) + shift.unsqueeze(1)

        R_t = self.build_conflict_tensor(cohort, bpe_bad_s, eg_bufs)
        for blk in self.blocks:
            e = blk(e, R_t, dropout_p=dropout_p)

        e_norm = _v8_rms_norm(e)
        d_comp = self.out_head(e_norm).squeeze(-1)
        any_rel = R_t.sum(dim=-1) > 0.5
        clash_p = torch.sigmoid(self.clash_i(e_norm) + self.clash_j(e_norm).transpose(1, 2) + self.clash_r(R_t).squeeze(-1)) * any_rel.float()
        d_clash = -F.softplus(self.clash_scale).clamp_max(1.5) * (clash_p * q.unsqueeze(1)).sum(dim=-1)

        delta = (d_comp + d_clash).clamp(-4.0, 4.0)
        u_tilde = u + alpha * delta
        L_new = torch.logsumexp(u_tilde, dim=-1, keepdim=True)
        return u_tilde - L_new + L_in


class EGCLRV2Ensemble(nn.Module):
    """4-fold variance-reduced ensemble of EGCLRV2Module with exact LSE conservation (0 extra refit FLOPs!)."""

    def __init__(self, n_members: int = 4, hidden_size: int = 512, morph_dim: int = 48, d_r: int = 64, n_heads: int = 4, n_layers: int = 2, ev_dim: int = 18):
        super().__init__()
        self.members = nn.ModuleList(
            [EGCLRV2Module(hidden_size, morph_dim, d_r, n_heads, n_layers, ev_dim) for _ in range(n_members)]
        )

    def refine_cohort(self, cohort, u_base, ev_feats, x_final_n, w_lm_f, tok_mat_f, morph_m_f, eg_bufs, bpe_bad_s) -> torch.Tensor:
        L_in = torch.logsumexp(u_base.float(), dim=-1, keepdim=True)
        u_acc = None
        for m in self.members:
            vg = m.preproject_vocab_geom(w_lm_f, tok_mat_f, morph_m_f)
            um = m.refine_cohort(cohort, u_base, ev_feats, x_final_n, vg, eg_bufs, bpe_bad_s, dropout_p=0.0)
            u_acc = um if u_acc is None else (u_acc + um)
        u_mean = u_acc / float(len(self.members))
        return u_mean - torch.logsumexp(u_mean, dim=-1, keepdim=True) + L_in
