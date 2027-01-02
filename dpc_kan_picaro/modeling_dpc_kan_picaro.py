"""Self-contained HF-compatible fusion of:
- Lexical SplineKAN v3 (PR #89/#90, @EduardGilM): 7-knot C1 quadratic per-channel FP32 splines & multi-head copy option
- DPCNet 5:1 v3 (PR #88, @EduardGilM): DPCNetV3Mixer (DeltaProductR2V2 + AxisWrite + VerifiedPKMCache) & L0 ROSA CausalTrigramReader
- Picaro / Tramontana (PR #81/#82, @ArthurOstapenko): 16L d=640 GQA-5 backbone, CanonConv (<eos>-reset), XSA, Gated Attn,
  Value Residual, U-Net skips, lag+lag2, coprime dual bigrams, 3-way output mixture (gen + null-key pointer + 1..4-gram suffix).
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

try:
    from .configuration_dpc_kan_picaro import DPCKanPicaroConfig
    from .kernels_dpc_kan_picaro import (
        Conv4Fn,
        FusedPKMScanReadFn,
        PKMGateNormFn,
        RouteFastFn,
        WYTurboFn,
        accelerated,
        axis_write,
        stateless_lru_plan,
        torch_wy_r2,
        trigram_read,
    )
except ImportError:
    from configuration_dpc_kan_picaro import DPCKanPicaroConfig
    from kernels_dpc_kan_picaro import (
        Conv4Fn,
        FusedPKMScanReadFn,
        PKMGateNormFn,
        RouteFastFn,
        WYTurboFn,
        accelerated,
        axis_write,
        stateless_lru_plan,
        torch_wy_r2,
        trigram_read,
    )


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


class FastRMSNorm(nn.RMSNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(x.dtype) if self.weight is not None else None
        return F.rms_norm(x, self.normalized_shape, w, self.eps)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def spline7(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """Seven-knot C1 quadratic per-channel spline in FP32 (Lexical SplineKAN v3, PR #89)."""
    a, b, c, d, e, f, g, h, i = coeff.float().unbind(0)
    z = x.float()
    y = z * (a + b * z.relu() + c * (-z).relu())
    y = y + d * (z - 0.6).relu().square() + e * (-z - 0.6).relu().square()
    y = y + f * (z - 1.5).relu().square() + g * (-z - 1.5).relu().square()
    y = y + h * (z - 3.0).relu().square() + i * (-z - 3.0).relu().square()
    return y.to(x.dtype)


class XIELU(nn.Module):
    """Expanded Integral of ELU (Picaro/Tramontana control activation)."""

    def __init__(self, alpha_p_init: float = 0.8, alpha_n_init: float = 0.8, beta: float = 0.5):
        super().__init__()
        self.alpha_p = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_p_init))))
        self.alpha_n = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_n_init))))
        self.beta = beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ap = F.softplus(self.alpha_p).to(x.dtype)
        an = F.softplus(self.alpha_n).to(x.dtype)
        pos = ap * x * x + self.beta * x
        neg = an * torch.expm1(x.clamp(min=-10.0, max=0.0)) - an * x + self.beta * x
        return torch.where(x > 0, pos, neg)


class CausalCanonConv(nn.Module):
    """Causal depthwise short-conv (k=4, identity-init) with strict <eos> document boundary reset."""

    def __init__(self, d: int, k: int = 4):
        super().__init__()
        self.k = k
        w = torch.zeros(k, d)
        w[0] = 1.0
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for off in range(1, self.k):
            if off >= t:
                break
            shifted = F.pad(x[:, :-off, :], (0, 0, off, 0))
            same_doc = doc_id[:, off:] == doc_id[:, :-off]
            same_doc = F.pad(same_doc, (off, 0), value=False)
            out = out + (shifted * same_doc.unsqueeze(-1).to(x.dtype)) * w[off]
        return out


class FusedFFN(nn.Module):
    """FFN supporting 7-knot SplineKAN (PR #89), xIELU (PR #82), or ReLU^2."""

    def __init__(self, d: int, h: int, act: str = "spline7"):
        super().__init__()
        self.act_name = act
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        if act == "spline7":
            init_c = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])[:, None].repeat(1, h)
            self.coeff = nn.Parameter(init_c)
            self.xielu = None
        elif act == "xielu":
            self.coeff = None
            self.xielu = XIELU()
        else:
            self.coeff = None
            self.xielu = None

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.up(z)
        if self.coeff is not None:
            h = spline7(h, self.coeff)
        elif self.xielu is not None:
            h = self.xielu(h)
        else:
            h = F.relu(h).square()
        return self.down(h)


class DeltaProductR2V2(nn.Module):
    """Branch A of DPCNet 5:1 v3 (PR #88): rank-2 Householder DeltaNet with multi-scale log-spaced decay."""

    def __init__(self, d: int, h: int, p: int, fast_tc: bool = True, half_max: float = 98.0, half_min: float = 2.0):
        super().__init__()
        self.h = h
        self.p = p
        self.fast_tc = fast_tc
        w = 5 * h * p
        self.qkv = nn.Linear(d, w, bias=False)
        self.gate = nn.Linear(d, 3 * h)
        self.conv = nn.Conv1d(w, w, 4, groups=w)
        self._init_decay_bias(half_max, half_min)

    def _init_decay_bias(self, half_max: float, half_min: float):
        half = torch.linspace(math.log(half_max), math.log(half_min), self.h).exp()
        lam = math.log(2.0) / half
        with torch.no_grad():
            nn.init.zeros_(self.gate.bias)
            self.gate.bias[2::3].copy_(torch.expm1(lam / (1.0 - lam)).log())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        z_raw = self.qkv(x)
        if accelerated(z_raw) and z_raw.size(1) > 1:
            z = Conv4Fn.apply(z_raw, self.conv.weight, self.conv.bias)
        else:
            z = self.conv(F.pad(z_raw.mT, (3, 0))).mT
        g = self.gate(x)
        s0 = x.new_zeros((b, self.h, self.p, self.p), dtype=torch.float32)
        if accelerated(z) and z.size(1) > 1:
            y, _ = WYTurboFn.apply(z, g, s0, torch.is_grad_enabled(), self.fast_tc)
            return y if y.dtype == z.dtype else y.to(z.dtype)
        with torch.autocast(z.device.type, enabled=False):
            y, _ = torch_wy_r2(z, g, s0)
        return y.to(z.dtype)


class VerifiedPKMCache(nn.Module):
    """Branch C of DPCNet 5:1 v3 (PR #88): LRU associative PKM cache with 32-dim cosine sketch verification."""

    def __init__(self, d: int, capacity: int = 816, sketch_dim: int = 32, fast_tc: bool = True):
        super().__init__()
        self.d = d
        self.capacity = capacity
        self.width = sketch_dim
        self.fast_tc = fast_tc
        self.storage = torch.float16
        self.register_buffer(
            "centroids",
            torch.stack([nn.init.orthogonal_(torch.empty(64, d, dtype=torch.float32)) for _ in range(2)]),
        )
        i = torch.arange(d, dtype=torch.float64) + 0.5
        j = torch.arange(1, sketch_dim + 1, dtype=torch.float64)
        self.register_buffer(
            "projection", ((math.pi / d * j[:, None] * i).cos() * math.sqrt(2.0 / d)).float(), persistent=False
        )
        self.clock = nn.Linear(d, 1)
        self.mix = nn.Linear(d, 1)
        self.read = nn.Linear(d, d, bias=False)
        self.reset_pkm_parameters()

    def reset_pkm_parameters(self):
        nn.init.ones_(self.clock.bias)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)
        nn.init.eye_(self.read.weight)

    def _route_torch(self, x: torch.Tensor):
        scores = F.linear(F.normalize(x.float(), dim=-1), self.centroids.flatten(0, 1).float()).unflatten(-1, (2, 64))
        (l, r), (i, j) = (a.unbind(2) for a in scores.topk(4))
        score, rank = (l[..., :, None] + r[..., None, :]).flatten(-2).topk(4)
        ids = i.gather(-1, rank // 4) * 64 + j.gather(-1, rank % 4)
        q = F.normalize(F.silu(3.0 * score).square(), dim=-1)
        key = F.normalize(F.linear(x.float(), self.projection.float()), dim=-1, eps=1e-6)
        return ids, q, key

    def _forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        ids, q, key = self._route_torch(x)
        w = F.hardsigmoid(self.clock(x).float())
        m_rows = [[x.new_zeros((d,), dtype=torch.float32) for _ in range(self.capacity)] for _ in range(b)]
        k_rows = [[x.new_zeros((self.width,), dtype=torch.float32) for _ in range(self.capacity)] for _ in range(b)]
        tag_lists = [list(range(self.capacity)) for _ in range(b)]
        zero_m = x.new_zeros((d,), dtype=torch.float32)
        zero_k = x.new_zeros((self.width,), dtype=torch.float32)
        zero_c = x.new_zeros((), dtype=torch.float32)
        prev_idx = x.new_zeros((b, 4), dtype=torch.long)
        prev_q = x.new_zeros((b, 4), dtype=torch.float32)
        prev_key = x.new_zeros((b, self.width), dtype=torch.float32)
        ys, cs = [], []
        for step in range(t):
            for bi in range(b):
                a_vec = w[bi, step, 0] * prev_q[bi]
                x_bt = x[bi, step].float()
                for slot_k in range(4):
                    a = a_vec[slot_k]
                    if a.item() == 0.0:
                        continue
                    addr = int(prev_idx[bi, slot_k].item())
                    tlist = tag_lists[bi]
                    if addr in tlist:
                        pos = tlist.index(addr)
                        tlist.pop(pos)
                        m_old = m_rows[bi].pop(pos)
                        k_old = k_rows[bi].pop(pos)
                    else:
                        tlist.pop(0)
                        m_rows[bi].pop(0)
                        k_rows[bi].pop(0)
                        m_old = zero_m
                        k_old = zero_k
                    m_new = (1.0 - a) * m_old + a * x_bt
                    k_new = (1.0 - a) * k_old + a * prev_key[bi]
                    m_new = m_new + (m_new.to(self.storage).float() - m_new).detach()
                    k_new = k_new + (k_new.to(self.storage).float() - k_new).detach()
                    tlist.append(addr)
                    m_rows[bi].append(m_new)
                    k_rows[bi].append(k_new)
            y_b, c_b = [], []
            for bi in range(b):
                y_acc = zero_m
                c_slots = []
                tlist = tag_lists[bi]
                for slot_k in range(4):
                    addr = int(ids[bi, step, slot_k].item())
                    if addr in tlist:
                        pos = tlist.index(addr)
                        kv = k_rows[bi][pos]
                        dot = (key[bi, step] * kv).sum() / (kv.norm() + 1e-7)
                        conf = F.relu(2.0 * dot.clamp_max(1.0) - 1.0)
                        c_slots.append(conf)
                        y_acc = y_acc + (q[bi, step, slot_k] * conf) * m_rows[bi][pos]
                    else:
                        c_slots.append(zero_c)
                y_b.append(y_acc)
                c_b.append(torch.stack(c_slots))
            ys.append(torch.stack(y_b))
            cs.append(torch.stack(c_b))
            prev_idx = ids[:, step]
            prev_q = q[:, step]
            prev_key = key[:, step]
        y = torch.stack(ys, 1)
        c = torch.stack(cs, 1)
        a = 1.0 - c
        conf = 1.0 - (a[..., 0:1] * a[..., 1:2]) * (a[..., 2:3] * a[..., 3:4])
        u = self.read(y.to(x.dtype))
        return (self.mix(x).tanh() * conf.to(x.dtype) * F.rms_norm(u, (self.d,), eps=0.125**2)).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if accelerated(x) and x.size(1) > 1:
            ids, q, key = RouteFastFn.apply(x, self.centroids, self.projection, self.fast_tc)
            w = F.hardsigmoid(self.clock(x).float())
            idx = F.pad(ids, (0, 0, 1, 0)).flatten(1)
            prev, nxt = stateless_lru_plan(idx, self.capacity)
            beta = F.pad((w[:, 1:] * q[:, :-1]).flatten(1), (4, 4))
            keys = F.pad(key, (0, 0, 1, 0))
            y, c = FusedPKMScanReadFn.apply(
                x.contiguous(), keys, q.contiguous(), beta, prev, nxt, self.storage == torch.float16
            )
            u = self.read(y if y.dtype == x.dtype else y.to(x.dtype))
            return PKMGateNormFn.apply(u, self.mix(x), c)
        return self._forward_torch(x)


class CausalTrigramReader(nn.Module):
    """ROSA-inspired exact causal trigram successor reader (DPCNet 5:1 v3, PR #88), upgraded with intra-doc isolation."""

    def __init__(self, d: int, window: int = 1000, cap: float = 0.5, intra_doc: bool = True):
        super().__init__()
        self.d = d
        self.window = int(window)
        self.cap = float(cap)
        self.intra_doc = bool(intra_doc)
        self.gate = nn.Linear(d, 1)
        self.reset_gate()

    def reset_gate(self):
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, tok_x: torch.Tensor, gate_ctx: torch.Tensor, doc_id: torch.Tensor | None) -> torch.Tensor:
        with torch.autocast(tok_x.device.type, enabled=False):
            g = self.cap * F.linear(gate_ctx.float(), self.gate.weight.float(), self.gate.bias.float()).tanh().squeeze(-1)
        doc = doc_id if self.intra_doc else None
        return trigram_read(tok_x, g, doc, self.window).to(tok_x.dtype)


class DPCNetV3Mixer(nn.Module):
    """DPCNet 5:1 v3 recurrent + associative mixer adapted to arbitrary hidden size d (e.g. d=640: 8x64 + 128)."""

    def __init__(self, c: DPCKanPicaroConfig):
        super().__init__()
        d = c.hidden_size
        self.d = d
        self.h = c.dpc_heads
        self.p = c.head_dim
        self.width = c.dpc_axis_width
        self.diag_rank = c.diag_rank
        self.diag_slow_frac = c.diag_slow_frac
        self.half_max = c.decay_half_max
        self.half_min = c.decay_half_min

        self.diag = nn.Sequential(nn.Linear(d, self.diag_rank, bias=False), nn.Linear(self.diag_rank, 2 * self.width))
        self.product = DeltaProductR2V2(d, self.h, self.p, fast_tc=c.fast_tc, half_max=c.decay_half_max, half_min=c.decay_half_min)
        self.norm = FastRMSNorm(self.p, eps=1e-6)
        self.out = nn.Linear(d, d, bias=False)
        self.memory = VerifiedPKMCache(d, capacity=c.pkm_capacity, sketch_dim=c.pkm_sketch_dim, fast_tc=c.fast_tc)
        self.reset_dpc_parameters()

    def reset_dpc_parameters(self):
        nn.init.zeros_(self.diag[1].bias)
        nn.init.constant_(self.diag[1].bias[: self.width], 0.25)
        slow = self.width // self.diag_slow_frac
        if slow > 0:
            nn.init.constant_(self.diag[1].bias[:slow], -1.6)
        self.product._init_decay_bias(self.half_max, self.half_min)
        self.memory.reset_pkm_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        y_prod = self.product(x)
        s_axis = x.new_ones((b, 1, self.width), dtype=torch.float32)
        b_in, v_in = self.diag(x).chunk(2, -1)
        y_diag = axis_write(b_in, v_in, s_axis).to(x.dtype)
        feat = torch.cat((y_diag, self.norm(y_prod).flatten(2)), -1)
        return self.out(feat) + self.memory(x)


class FusedBlock(nn.Module):
    """Hybrid block: either DPCNetV3Mixer (PR #88) or GQA-5 Attention (PR #82), paired with SplineKAN FFN (PR #89)."""

    def __init__(self, c: DPCKanPicaroConfig, layer_idx: int, is_dpc: bool, use_vres: bool, use_trigram: bool):
        super().__init__()
        d, h = c.hidden_size, c.intermediate_size
        self.d = d
        self.is_dpc = is_dpc
        self.head_dim = c.head_dim
        self.heads = d // c.head_dim
        self.kv_heads = c.num_kv_heads
        self.kv_dim = self.kv_heads * c.head_dim
        self.xsa = c.xsa
        self.use_vres = use_vres

        self.mix = nn.Parameter(torch.zeros(d))
        self.canon_a = CausalCanonConv(d, c.canon_kernel) if c.canon_conv else None
        self.canon_c = CausalCanonConv(d, c.canon_kernel) if c.canon_conv else None
        self.trigram = (
            CausalTrigramReader(d, window=c.trigram_window, cap=c.trigram_cap, intra_doc=c.trigram_intra_doc)
            if use_trigram
            else None
        )

        if is_dpc:
            self.dpc = DPCNetV3Mixer(c)
            self.qkv = None
            self.proj = None
            self.gate = None
            self.gain = None
            self.v_lambda = None
        else:
            assert self.heads % self.kv_heads == 0
            self.dpc = None
            self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated else None
            self.qkv = nn.Linear(d, d + 2 * self.kv_dim, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
            self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
            self.v_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15)) if use_vres else None

        self.ffn = FusedFFN(d, h, c.ffn_act)

    def _attention(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
    ):
        b, t, d = z.shape
        q, k, v = self.qkv(z).split([d, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        v0_out = v if v0 is None else v0
        if v0 is not None and self.use_vres:
            lam = self.v_lambda.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        q = rotate(q, cos, sin) * self.gain.to(q.dtype)
        k = rotate(k, cos, sin)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k_full = k.repeat_interleave(rep, dim=1)
            v_full = v.repeat_interleave(rep, dim=1)
        else:
            k_full, v_full = k, v

        if attn_mask is not None:
            a = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask)
        else:
            a = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)

        if self.xsa:
            u = F.normalize(v_full.float(), dim=-1, eps=1e-6).to(a.dtype)
            a = a - (a * u).sum(-1, keepdim=True) * u
        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., : self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2.0 * gate.sigmoid()).unsqueeze(-1)
        return self.proj(a.reshape(b, t, d)), v0_out

    def forward(
        self,
        x: torch.Tensor,
        start: torch.Tensor,
        tok_e: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        doc_id: torch.Tensor,
    ):
        x = x + self.mix.to(x.dtype) * start
        z = rms_norm(x)
        if self.canon_a is not None:
            z = self.canon_a(z, doc_id)
        if self.is_dpc:
            m_out = self.dpc(z)
            v0_out = v0
        else:
            m_out, v0_out = self._attention(z, cos, sin, v0, attn_mask)
        if self.trigram is not None:
            m_out = m_out + self.trigram(tok_e, z, doc_id)
        x = x + m_out
        zn = rms_norm(x)
        if self.canon_c is not None:
            zn = self.canon_c(zn, doc_id)
        return x + self.ffn(zn), v0_out


class DPCKanPicaroForCausalLM(PreTrainedModel):
    config_class = DPCKanPicaroConfig
    _supports_sdpa = True

    def __init__(self, config: DPCKanPicaroConfig):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d)) if c.lag2 else None

        dpc_set = set(c.dpc_layers)
        tri_set = set(c.trigram_layers)
        layers = []
        seen_attn = False
        for i in range(c.num_hidden_layers):
            is_dpc = i in dpc_set
            use_vres = (not is_dpc) and c.value_residual and seen_attn
            if not is_dpc:
                seen_attn = True
            layers.append(FusedBlock(c, i, is_dpc=is_dpc, use_vres=use_vres, use_trigram=(i in tri_set)))
        self.layers = nn.ModuleList(layers)

        self.head = nn.Linear(d, c.vocab_size, bias=False)
        self.pointer = nn.Linear(d, 3 * c.pointer_heads * c.pointer, bias=False)
        if c.pointer_heads > 1:
            base_s = c.pointer_scale / math.sqrt(c.pointer)
            init_t = torch.linspace(base_s, base_s * 1.7, c.pointer_heads)
            self.pointer_temp = nn.Parameter(init_t)
            self.pointer_router = nn.Linear(d, c.pointer_heads)
        else:
            self.pointer_temp = None
            self.pointer_router = None

        self.gate = nn.Linear(d, 3 if c.suffix_branch else 1, bias=False)
        if c.unet_skips:
            self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2))
        if c.pointer_suffix_feats:
            self.suffix_gate = nn.Parameter(torch.zeros(2))
        if c.dual_bigrams:
            half_pd = c.pair_dim // 2
            self.pairs_a = nn.Embedding(c.dual_pair_p1, half_pd)
            self.pairs_b = nn.Embedding(c.dual_pair_p2, c.pair_dim - half_pd)
            self.lexproj = nn.Linear(c.pair_dim, d, bias=False)
            self.lexgate_a = nn.Linear(d, 1, bias=False)
            self.lexgate_b = nn.Linear(d, 1, bias=False)
        if c.trigrams > 0:
            self.trigrams = nn.Embedding(c.trigrams, c.trigram_dim)
            self.triproj = nn.Linear(c.trigram_dim, d, bias=False)
            self.trigate = nn.Linear(d, 1, bias=False)
        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))

        pos = torch.arange(c.max_position_embeddings, dtype=torch.float32)
        half = c.head_dim // 2
        phase = pos[:, None] * (c.rope_theta ** (-torch.arange(half, dtype=torch.float32) / half))
        self.register_buffer("cos", phase.cos()[None, None], persistent=False)
        self.register_buffer("sin", phase.sin()[None, None], persistent=False)
        self.register_buffer(
            "tri", torch.ones(c.max_position_embeddings, c.max_position_embeddings, dtype=torch.bool).tril(), persistent=False
        )
        if c.suffix_branch:
            self.register_buffer("router_bias_init", torch.tensor([0.0, -2.0, -2.0], dtype=torch.float32), persistent=False)
        self.reset_parameters()

    def get_input_embeddings(self):
        return self.tokens

    def set_input_embeddings(self, value):
        self.tokens = value

    def get_output_embeddings(self):
        return self.head

    def reset_parameters(self):
        c = self.config
        res_std = 0.02 / math.sqrt(2 * c.num_hidden_layers)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        nn.init.normal_(self.head.weight, 0.0, 0.007)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.lag)
        if self.lag2 is not None:
            nn.init.zeros_(self.lag2)
        if self.pointer_router is not None:
            nn.init.zeros_(self.pointer_router.weight)
            nn.init.zeros_(self.pointer_router.bias)
        if c.dual_bigrams:
            nn.init.zeros_(self.lexgate_a.weight)
            nn.init.zeros_(self.lexgate_b.weight)
        if c.trigrams > 0:
            nn.init.zeros_(self.trigate.weight)
        if c.pointer_suffix_feats:
            nn.init.zeros_(self.suffix_gate)
        if c.logit_calib:
            nn.init.zeros_(self.calib_a)
            nn.init.zeros_(self.calib_b)
        for layer in self.layers:
            if layer.is_dpc:
                layer.dpc.reset_dpc_parameters()
                nn.init.normal_(layer.dpc.out.weight, 0.0, res_std)
            else:
                nn.init.normal_(layer.proj.weight, 0.0, res_std)
            if layer.trigram is not None:
                layer.trigram.reset_gate()
            nn.init.normal_(layer.ffn.down.weight, 0.0, res_std)

    def _suffix_features(self, ids: torch.Tensor, allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t = ids.shape
        eos = self.config.eos_token_id
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
        pair_eq = (ids[:, :, None] == ids[:, None, :]) & (prev1[:, :, None] == prev1[:, None, :]) & strict_prev
        cnt = pair_eq.sum(dim=-1).float()
        f1 = torch.log1p(cnt)
        next_tok = F.pad(ids[:, 1:], (0, 1), value=-1)
        pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.long)
        last_j = (pair_eq.long() * pos_idx[None, None, :]).argmax(dim=-1)
        ref_next = next_tok.gather(-1, last_j)
        agree = (pair_eq & (next_tok[:, None, :] == ref_next[:, :, None])).sum(dim=-1).float()
        f2 = torch.where(cnt > 0, agree / cnt.clamp_min(1.0), torch.zeros_like(cnt))
        return f1, f2

    def _suffix_continuation(self, ids: torch.Tensor, allowed: torch.Tensor):
        b, t = ids.shape
        strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
        eq0 = (ids[:, :, None] == ids[:, None, :]) & strict_prev
        m1 = eq0
        w = m1.float()

        def shift_diag(m: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(m)
            if t > 1:
                out[:, 1:, 1:] = m[:, :-1, :-1]
            return out

        same_prev_doc = strict_prev & shift_diag(allowed)
        m2 = m1 & shift_diag(eq0) & same_prev_doc
        w = w + 7.0 * m2.float()
        m3 = m2 & shift_diag(m2) & same_prev_doc
        w = w + 56.0 * m3.float()
        m4 = m3 & shift_diag(m3) & same_prev_doc
        w = w + 448.0 * m4.float()

        denom = w.sum(dim=-1, keepdim=True)
        has_match = denom.squeeze(-1) > 0.0
        cont_w = torch.where(denom > 0.0, w / denom.clamp_min(1.0), torch.zeros_like(w))
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)
        return cont_w, cont_toks, has_match

    def distributions(self, ids: torch.Tensor):
        c = self.config
        b, t = ids.shape
        eos = c.eos_token_id
        tok_e = rms_norm(self.tokens(ids))
        x = tok_e
        prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev_x * (ids != eos).unsqueeze(-1)
        if self.lag2 is not None and t >= 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            prev2_x = F.pad(x[:, :-2], (0, 0, 2, 0))
            valid2 = (ids != eos) & (prev1_id != eos)
            x = x + self.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1)

        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        if c.dual_bigrams:
            u_idx = (65599 * ids + prev1) % c.dual_pair_p1
            v_idx = (32771 * prev1 + ids) % c.dual_pair_p2
            ea = rms_norm(self.pairs_a(u_idx)) * torch.sigmoid(self.lexgate_a(x) - 1.5)
            eb = rms_norm(self.pairs_b(v_idx)) * torch.sigmoid(self.lexgate_b(x) - 1.5)
            x = x + self.lexproj(torch.cat((ea, eb), dim=-1))
        if c.trigrams > 0:
            prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
            t_idx = ((prev2 * 104729) ^ (prev1 * 64513) ^ (ids * 92821)) % c.trigrams
            extra3 = rms_norm(self.triproj(rms_norm(self.trigrams(t_idx))))
            x = x + extra3 * torch.sigmoid(self.trigate(x) - 2.0)

        start = x
        doc = (ids == eos).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]) & self.tri[:t, :t]
        attn_mask = allowed.unsqueeze(1) if c.intra_doc_mask else None
        cos, sin = self.cos[:, :, :t].to(x.dtype), self.sin[:, :, :t].to(x.dtype)

        h = x
        v0 = None
        half_l = c.num_hidden_layers // 2
        enc_skips = []
        for idx_l, layer in enumerate(self.layers):
            if c.unet_skips and idx_l >= c.num_hidden_layers - half_l:
                skip_idx = c.num_hidden_layers - 1 - idx_l
                h = h + self.unet_scales[skip_idx].to(h.dtype) * enc_skips[skip_idx]
            h, v0 = layer(h, start, tok_e, cos, sin, v0, attn_mask, doc)
            if c.unet_skips and idx_l < half_l:
                enc_skips.append(h)
        x = rms_norm(h)

        # Neural copy pointer (1-head Picaro or multi-head KAN v3, with optional null-key abstention)
        pq, pbefore, pcurr = self.pointer(x).chunk(3, -1)
        pkey = pcurr + F.pad(pbefore[:, :-1], (0, 0, 1, 0)) * (ids != eos).unsqueeze(-1)
        if c.pointer_heads == 1:
            score = (rms_norm(pq) @ rms_norm(pkey).mT).float() * (c.pointer_scale / math.sqrt(c.pointer))
            score = score.masked_fill(~allowed, float("-inf"))
            if c.pointer_null_key:
                null_col = torch.zeros((b, t, 1), device=score.device, dtype=torch.float32)
                full_copy = torch.cat([score, null_col], dim=-1).softmax(-1)
                copy = full_copy[..., :-1]
                null_mass = full_copy[..., -1]
            else:
                copy = score.softmax(-1)
                null_mass = None
        else:
            ph = c.pointer_heads
            pq_h = rms_norm(pq.view(b, t, ph, c.pointer).transpose(1, 2))
            pk_h = rms_norm(pkey.view(b, t, ph, c.pointer).transpose(1, 2))
            score = (pq_h @ pk_h.mT).float() * self.pointer_temp.float()[None, :, None, None]
            score = score.masked_fill(~allowed[:, None], float("-inf"))
            hw = self.pointer_router(x).float().softmax(-1).transpose(1, 2)  # [B, H, T]
            if c.pointer_null_key:
                null_col = torch.zeros((b, ph, t, 1), device=score.device, dtype=torch.float32)
                full_copy = torch.cat([score, null_col], dim=-1).softmax(-1)
                copy = (full_copy[..., :-1] * hw.unsqueeze(-1)).sum(1)
                null_mass = (full_copy[..., -1] * hw).sum(1)
            else:
                copy = (score.softmax(-1) * hw.unsqueeze(-1)).sum(1)
                null_mass = None

        logits = self.head(x).float()
        if c.logit_calib:
            logits = logits + F.logsigmoid(self.calib_a * logits + self.calib_b)

        if c.suffix_branch:
            cont_w, cont_toks, has_match = self._suffix_continuation(ids, allowed)
            r_logits = self.gate(x).float() + self.router_bias_init
            if c.pointer_suffix_feats:
                f1, f2 = self._suffix_features(ids, allowed)
                suf_bonus = f1 * self.suffix_gate[0] + f2 * self.suffix_gate[1]
                r_logits = r_logits + torch.stack(
                    [torch.zeros_like(suf_bonus), torch.zeros_like(suf_bonus), suf_bonus], dim=-1
                )
            r_logits = r_logits.masked_fill(
                torch.stack([torch.zeros_like(has_match), torch.zeros_like(has_match), ~has_match], dim=-1),
                float("-inf"),
            )
            mix_probs = r_logits.softmax(dim=-1)
            return logits, copy, mix_probs, null_mass, (cont_w, cont_toks)

        gate = self.gate(x).squeeze(-1).float() - 2.0
        if c.pointer_suffix_feats:
            f1, f2 = self._suffix_features(ids, allowed)
            gate = gate + f1 * self.suffix_gate[0] + f2 * self.suffix_gate[1]
        return logits, copy, gate, null_mass, None

    def objective(self, ids: torch.Tensor, y: torch.Tensor, row_weights: torch.Tensor | None = None):
        logits, copy, gate, null_mass, suffix_pkg = self.distributions(ids)
        log_z = logits.logsumexp(-1)
        ce = log_z - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        match_copy = (copy * (ids[:, None, :] == y[:, :, None])).sum(-1)
        if suffix_pkg is not None:
            cont_w, cont_toks = suffix_pkg
            match_suf = (cont_w * (cont_toks[:, None, :] == y[:, :, None])).sum(-1)
            w_gen, w_cpy, w_suf = gate[..., 0], gate[..., 1], gate[..., 2]
            if null_mass is not None:
                w_gen = w_gen + w_cpy * null_mass
            log_p_gen = w_gen.clamp_min(1e-30).log() - ce
            log_p_cpy = (w_cpy * match_copy + w_suf * match_suf).clamp_min(1e-30).log()
            tok_nll = -torch.logaddexp(log_p_gen, log_p_cpy)
        elif null_mass is not None:
            p0_w = (1.0 - gate.sigmoid() + gate.sigmoid() * null_mass).clamp_min(1e-30)
            tok_nll = -torch.logaddexp(p0_w.log() - ce, F.logsigmoid(gate) + match_copy.clamp_min(1e-30).log())
        else:
            tok_nll = -torch.logaddexp(F.logsigmoid(-gate) - ce, F.logsigmoid(gate) + match_copy.clamp_min(1e-30).log())

        if row_weights is not None:
            rw = row_weights.float()
            main_loss = (tok_nll.mean(dim=-1) * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = tok_nll.mean()

        loss = main_loss
        if self.config.z_loss_weight > 0.0:
            loss = loss + self.config.z_loss_weight * log_z.square().mean()
        return loss, tok_nll.detach()

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **kwargs):
        orig_t = input_ids.size(1)
        max_pos = self.config.max_position_embeddings
        if (
            not self.training
            and len(self.config.dpc_layers) > 0
            and orig_t > 1
            and orig_t < max_pos
            and (orig_t % 64) != 0
        ):
            pad_t = min(max_pos, ((orig_t + 63) // 64) * 64)
            input_ids = F.pad(input_ids, (0, pad_t - orig_t), value=self.config.eos_token_id)

        logits, copy, gate, null_mass, suffix_pkg = self.distributions(input_ids)
        if suffix_pkg is not None:
            cont_w, cont_toks = suffix_pkg
            w_gen, w_cpy, w_suf = gate[..., 0:1], gate[..., 1:2], gate[..., 2:3]
            if null_mass is not None:
                w_gen = w_gen + w_cpy * null_mass.unsqueeze(-1)
            probs = w_gen * logits.softmax(-1)
            probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, input_ids.size(1), -1), w_cpy * copy)
            probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, input_ids.size(1), -1), w_suf * cont_w)
        else:
            if null_mass is not None:
                p0_w = (1.0 - gate.sigmoid() + gate.sigmoid() * null_mass).clamp_min(1e-30).unsqueeze(-1)
                probs = p0_w * logits.softmax(-1)
            else:
                probs = gate.sigmoid().neg().add(1.0).unsqueeze(-1) * logits.softmax(-1)
            probs.scatter_add_(
                -1,
                input_ids.unsqueeze(1).expand(-1, input_ids.size(1), -1),
                gate.sigmoid().unsqueeze(-1) * copy,
            )
        logprobs = probs.clamp_min(1e-30).log()
        if input_ids.size(1) != orig_t:
            logprobs = logprobs[:, :orig_t]
        loss = None
        if labels is not None:
            loss = F.nll_loss(logprobs[:, :-1].reshape(-1, logprobs.size(-1)), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logprobs)

    def compile_submodules(self):
        """Compile pure-PyTorch FFN & attention blocks while keeping Triton-fused DPCNet/ROSA eager."""
        for layer in self.layers:
            layer.ffn.compile(dynamic=False)
            if (not layer.is_dpc) and (layer.trigram is None):
                layer.compile(dynamic=False)

    def save_pretrained(self, save_directory, **kwargs):
        super().save_pretrained(save_directory, **kwargs)
        src_dir = Path(__file__).resolve().parent
        dst_dir = Path(save_directory)
        for fn in (
            "configuration_dpc_kan_picaro.py",
            "kernels_dpc_kan_picaro.py",
            "modeling_dpc_kan_picaro.py",
        ):
            src = src_dir / fn
            dst = dst_dir / fn
            if src.exists() and src.resolve() != dst.resolve():
                shutil.copy2(src, dst)


DPCKanPicaroConfig.register_for_auto_class()
DPCKanPicaroForCausalLM.register_for_auto_class("AutoModelForCausalLM")
