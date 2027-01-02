import math
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_dpcnet import DPCNetHybridConfig
    from .kernels_dpcnet import (
        AxisFn,
        Conv4Fn,
        FusedPKMScanReadFn,
        PKMGateNormFn,
        RouteFastFn,
        WYTurboFn,
        accelerated,
        stateless_lru_plan,
        torch_diagonal,
        torch_wy_r2,
    )
except ImportError:
    from configuration_dpcnet import DPCNetHybridConfig
    from kernels_dpcnet import (
        AxisFn,
        Conv4Fn,
        FusedPKMScanReadFn,
        PKMGateNormFn,
        RouteFastFn,
        WYTurboFn,
        accelerated,
        stateless_lru_plan,
        torch_diagonal,
        torch_wy_r2,
    )


class FastRMSNorm(nn.RMSNorm):
    def forward(self, x):
        w = self.weight.to(x.dtype) if self.weight is not None else None
        return F.rms_norm(x, self.normalized_shape, w, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * ff, bias=False)
        self.w3 = nn.Linear(ff, d, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, -1)
        return self.w3(F.silu(a) * b)


def _apply_rope(x, cos, sin):
    # RoPE: [x0, x1] -> [x0*cos - x1*sin, x1*cos + x0*sin]
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x0 * cos - x1 * sin, x1 * cos + x0 * sin), -1).flatten(-2)


class GQARoPEAttention(nn.Module):
    def __init__(self, d=768, heads=12, kv_heads=4, theta=10000.0):
        super().__init__()
        self.d = d
        self.heads = heads
        self.kv_heads = kv_heads
        self.n_rep = heads // kv_heads
        self.head_dim = d // heads
        self.q_proj = nn.Linear(d, d, bias=False)
        self.kv_proj = nn.Linear(d, 2 * kv_heads * self.head_dim, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        inv_freq = 1.0 / (theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def init_state(self, batch=1, save=True):
        return dict(k=None, v=None, pos=0)

    def _rope(self, start, t, device, dtype):
        pos = torch.arange(start, start + t, device=device, dtype=torch.float32)
        ang = torch.outer(pos, self.inv_freq)
        return ang.cos().to(dtype)[None, None], ang.sin().to(dtype)[None, None]

    def forward(self, x, state=None, return_final_state=False):
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(x).chunk(2, -1)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        start = 0 if state is None else state["pos"]
        cos, sin = self._rope(start, t, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        new_state = None
        if state is not None:
            if state["k"] is not None:
                k = torch.cat((state["k"], k), dim=2)
                v = torch.cat((state["v"], v), dim=2)
            new_state = dict(k=k, v=v, pos=start + t)
        k_exp = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_exp = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v
        if state is None or start == 0:
            y = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=(t > 1))
        else:
            q_pos = torch.arange(start, start + t, device=x.device)[:, None]
            k_pos = torch.arange(0, k.size(2), device=x.device)[None, :]
            y = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=(k_pos <= q_pos))
        out = self.out(y.transpose(1, 2).contiguous().view(b, t, d))
        return (out, new_state) if return_final_state else out


class DeltaProductR2(nn.Module):
    def __init__(self, d, h, p, fast_tc=True):
        super().__init__()
        self.h = h
        self.p = p
        self.fast_tc = fast_tc
        w = 5 * h * p
        self.qkv = nn.Linear(d, w, bias=False)
        self.gate = nn.Linear(d, 3 * h)
        self.conv = nn.Conv1d(w, w, 4, groups=w)

    def initial(self, n, save=True):
        z = self.qkv.weight.new_zeros
        s = dict(S=z(n, self.h, self.p, self.p, dtype=torch.float32))
        if save:
            s["history"] = z(n, 3, self.qkv.in_features)
        return s

    def forward(self, x, s, save_state=True):
        if "history" in s:
            buf = torch.cat((s["history"], x), 1)
            if save_state:
                s["history"] = buf[:, -3:].clone()
            z = self.conv(self.qkv(buf).mT).mT
        else:
            z_raw = self.qkv(x)
            if accelerated(z_raw):
                z = Conv4Fn.apply(z_raw, self.conv.weight, self.conv.bias)
            else:
                z = self.conv(F.pad(z_raw.mT, (3, 0))).mT
        g = self.gate(x)
        if accelerated(z) and z.size(1) > 1:
            y, s_out = WYTurboFn.apply(z, g, s["S"], torch.is_grad_enabled(), self.fast_tc)
            if save_state:
                s["S"] = s_out
            return y if y.dtype == z.dtype else y.to(z.dtype)
        with torch.autocast(z.device.type, enabled=False):
            y, s_out = torch_wy_r2(z, g, s["S"])
        if save_state:
            s["S"] = s_out
        return y.to(z.dtype)


class VerifiedPKMCache(nn.Module):
    def __init__(self, d, capacity=816, sketch_dim=32, fast_tc=True):
        super().__init__()
        self.d = d
        self.capacity = capacity
        self.width = sketch_dim
        self.fast_tc = fast_tc
        self.storage = torch.float16
        self.register_buffer("centroids", torch.stack([nn.init.orthogonal_(torch.empty(64, d, dtype=torch.float32)) for _ in range(2)]))
        i = torch.arange(d, dtype=torch.float64) + 0.5
        j = torch.arange(1, sketch_dim + 1, dtype=torch.float64)
        self.register_buffer("projection", ((math.pi / d * j[:, None] * i).cos() * math.sqrt(2.0 / d)).float(), persistent=False)
        self.clock = nn.Linear(d, 1)
        self.mix = nn.Linear(d, 1)
        nn.init.ones_(self.clock.bias)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)
        self.read = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.read.weight)

    def initial(self, n, save=True):
        z = self.clock.bias.new_zeros
        s = dict(
            idx=z((n, 1, 4), dtype=torch.long),
            prev=z((n, 1, 4), dtype=torch.float32),
            key=z((n, 1, self.width), dtype=torch.float32),
        )
        if save:
            s["M"] = z((n, self.capacity, self.d), dtype=self.storage)
            s["K"] = z((n, self.capacity, self.width), dtype=self.storage)
            s["tags"] = torch.arange(self.capacity, device=self.clock.bias.device, dtype=torch.long).expand(n, -1).clone()
        return s

    def _route_torch(self, x):
        scores = F.linear(F.normalize(x.float(), dim=-1), self.centroids.flatten(0, 1).float()).unflatten(-1, (2, 64))
        (l, r), (i, j) = (a.unbind(2) for a in scores.topk(4))
        score, rank = (l[..., :, None] + r[..., None, :]).flatten(-2).topk(4)
        ids = i.gather(-1, rank // 4) * 64 + j.gather(-1, rank % 4)
        q = F.normalize(F.silu(3.0 * score).square(), dim=-1)
        key = F.normalize(F.linear(x.float(), self.projection.float()), dim=-1, eps=1e-6)
        return ids, q, key

    def _forward_torch_stateful(self, x, s, save_state=True):
        b, t, d = x.shape
        ids, q, key = self._route_torch(x)
        w = F.hardsigmoid(self.clock(x).float())
        m_bank = s["M"].float().clone() if "M" in s else x.new_zeros((b, self.capacity, d), dtype=torch.float32)
        k_bank = s["K"].float().clone() if "K" in s else x.new_zeros((b, self.capacity, self.width), dtype=torch.float32)
        tags = s["tags"].clone() if "tags" in s else torch.arange(self.capacity, device=x.device).expand(b, -1).clone()
        prev_idx = s["idx"][:, -1]
        prev_q = s["prev"][:, -1]
        prev_key = s["key"][:, -1]
        ys = []
        cs = []
        for step in range(t):
            for bi in range(b):
                a_vec = w[bi, step, 0] * prev_q[bi]
                for slot_k in range(4):
                    addr = int(prev_idx[bi, slot_k].item())
                    a = float(a_vec[slot_k].item())
                    if a == 0.0:
                        continue
                    hit = (tags[bi] == addr).nonzero(as_tuple=False)
                    if hit.numel() > 0:
                        pos = int(hit[0].item())
                    else:
                        pos = 0
                        m_bank[bi, pos].zero_()
                        k_bank[bi, pos].zero_()
                    m_bank[bi, pos] = ((1.0 - a) * m_bank[bi, pos] + a * x[bi, step].float()).to(self.storage).float()
                    k_bank[bi, pos] = ((1.0 - a) * k_bank[bi, pos] + a * prev_key[bi]).to(self.storage).float()
                    order = [p for p in range(self.capacity) if p != pos] + [pos]
                    tags[bi] = tags[bi, order]
                    tags[bi, -1] = addr
                    m_bank[bi] = m_bank[bi, order]
                    k_bank[bi] = k_bank[bi, order]
            y_step = x.new_zeros((b, d), dtype=torch.float32)
            c_step = x.new_zeros((b, 4), dtype=torch.float32)
            for bi in range(b):
                for slot_k in range(4):
                    addr = int(ids[bi, step, slot_k].item())
                    hit = (tags[bi] == addr).nonzero(as_tuple=False)
                    if hit.numel() > 0:
                        pos = int(hit[0].item())
                        kv = k_bank[bi, pos]
                        dot = (key[bi, step] * kv).sum() / (kv.norm() + 1e-7)
                        conf = F.relu(2.0 * dot.clamp_max(1.0) - 1.0)
                        c_step[bi, slot_k] = conf
                        y_step[bi] = y_step[bi] + (q[bi, step, slot_k] * conf) * m_bank[bi, pos]
            ys.append(y_step)
            cs.append(c_step)
            prev_idx = ids[:, step]
            prev_q = q[:, step]
            prev_key = key[:, step]
        if save_state:
            s["idx"] = ids[:, -1:].clone()
            s["prev"] = q[:, -1:].clone()
            s["key"] = key[:, -1:].clone()
            if "M" in s:
                s["M"] = m_bank.to(self.storage)
                s["K"] = k_bank.to(self.storage)
                s["tags"] = tags
        y = torch.stack(ys, 1)
        c = torch.stack(cs, 1)
        a = 1.0 - c
        conf = 1.0 - (a[..., 0:1] * a[..., 1:2]) * (a[..., 2:3] * a[..., 3:4])
        u = self.read(y.to(x.dtype))
        return (self.mix(x).tanh() * conf.to(x.dtype) * F.rms_norm(u, (self.d,), eps=0.125 ** 2)).to(x.dtype)

    def forward_stateless(self, x):
        ids, q, key = RouteFastFn.apply(x, self.centroids, self.projection, self.fast_tc)
        w = F.hardsigmoid(self.clock(x).float())
        idx = F.pad(ids, (0, 0, 1, 0)).flatten(1)
        prev, nxt = stateless_lru_plan(idx, self.capacity)
        beta = F.pad((w[:, 1:] * q[:, :-1]).flatten(1), (4, 4))
        keys = F.pad(key, (0, 0, 1, 0))
        y, c = FusedPKMScanReadFn.apply(x.contiguous(), keys, q.contiguous(), beta, prev, nxt, self.storage == torch.float16)
        u = self.read(y if y.dtype == x.dtype else y.to(x.dtype))
        return PKMGateNormFn.apply(u, self.mix(x), c)

    def forward(self, x, s=None, save_state=False):
        if s is None and not save_state and accelerated(x) and x.size(1) > 1:
            return self.forward_stateless(x)
        state = self.initial(len(x), save=True) if s is None else s
        return self._forward_torch_stateful(x, state, save_state=save_state)


class DPCNetMixer(nn.Module):
    def __init__(self, d=768, heads=12, capacity=816, sketch_dim=32, fast_tc=True, eps=1e-6):
        super().__init__()
        self.d = d
        self.h = 3 * heads // 4
        self.p = d // heads
        self.width = d // 4
        self.diag = nn.Linear(d, self.width)
        nn.init.constant_(self.diag.bias, 0.25)
        self.product = DeltaProductR2(d, self.h, self.p, fast_tc=fast_tc)
        self.norm = FastRMSNorm(self.p, eps=eps)
        self.out = nn.Linear(d, d, bias=False)
        self.memory = VerifiedPKMCache(d, capacity=capacity, sketch_dim=sketch_dim, fast_tc=fast_tc)

    def init_state(self, n=1, save=True):
        return dict(
            axis=self.diag.weight.new_ones((n, 1, self.width), dtype=torch.float32),
            **self.product.initial(n, save=save),
            **self.memory.initial(n, save=save),
        )

    def forward(self, x, state=None, return_final_state=False):
        b = len(x)
        if state is None and not return_final_state:
            s_prod = dict(S=x.new_zeros((b, self.h, self.p, self.p), dtype=torch.float32))
            s_diag = dict(axis=x.new_ones((b, 1, self.width), dtype=torch.float32))
            y_prod = self.product(x, s_prod, save_state=False)
            d_in = self.diag(x)
            if accelerated(d_in) and d_in.size(1) > 1:
                y_diag = AxisFn.apply(d_in.contiguous(), s_diag["axis"].contiguous()).to(x.dtype)
            else:
                y_diag = torch_diagonal(d_in, s_diag, save_state=False).to(x.dtype)
            feat = torch.cat((y_diag, self.norm(y_prod).flatten(2)), -1)
            return self.out(feat) + self.memory(x, None, save_state=False)

        s = self.init_state(b, save=return_final_state) if state is None else state
        y_prod = self.product(x, s, save_state=return_final_state)
        d_in = self.diag(x)
        if accelerated(d_in) and d_in.size(1) > 1:
            y_diag = AxisFn.apply(d_in.contiguous(), s["axis"].contiguous())
            if return_final_state:
                s["axis"] = y_diag[:, -1:].clone()
            y_diag = y_diag.to(x.dtype)
        else:
            y_diag = torch_diagonal(d_in, s, save_state=return_final_state).to(x.dtype)
        feat = torch.cat((y_diag, self.norm(y_prod).flatten(2)), -1)
        y = self.out(feat) + self.memory(x, s, save_state=return_final_state)
        return (y, s) if return_final_state else y


class DPCNetHybridBlock(nn.Module):
    def __init__(self, cfg: DPCNetHybridConfig, is_attn=False):
        super().__init__()
        self.is_attn = is_attn
        self.n1 = FastRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if is_attn:
            self.mix = GQARoPEAttention(cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.rope_theta)
        else:
            self.mix = DPCNetMixer(cfg.hidden_size, cfg.num_attention_heads, cfg.pkm_capacity, cfg.pkm_sketch_dim, cfg.fast_tc, getattr(cfg, "mixer_norm_eps", 1e-6))
        self.n2 = FastRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x, state=None):
        if state is None:
            x = x + self.mix(self.n1(x))
            return x + self.mlp(self.n2(x))
        y, s_new = self.mix(self.n1(x), state, return_final_state=True)
        x = x + y
        return x + self.mlp(self.n2(x)), s_new


import transformers as _tf

class DPCNetHybridForCausalLM(PreTrainedModel):
    config_class = DPCNetHybridConfig
    _tied_weights_keys = {"lm_head.weight": "emb.weight"} if int(_tf.__version__.split(".")[0]) >= 5 else ["lm_head.weight"]

    def __init__(self, config: DPCNetHybridConfig):
        super().__init__(config)
        attn_set = set(config.attn_layers)
        self.emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList([
            DPCNetHybridBlock(config, is_attn=(i in attn_set))
            for i in range(config.num_hidden_layers)
        ])
        self.norm = FastRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, 0.0, 0.02)

    def reset_residual_projections(self):
        resid_std = 0.02 / math.sqrt(2.0 * self.config.num_hidden_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.mix.out.weight, 0.0, resid_std)
            nn.init.normal_(blk.mlp.w3.weight, 0.0, resid_std)

    def get_input_embeddings(self):
        return self.emb

    def set_input_embeddings(self, value):
        self.emb = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def init_state(self, batch=1, save=True):
        return [blk.mix.init_state(batch, save) for blk in self.blocks]

    def forward(self, input_ids=None, attention_mask=None, past_key_values=None, labels=None, use_cache=False, return_dict=True, **kwargs):
        orig_t = input_ids.size(1)
        if past_key_values is None and not use_cache and not self.training and orig_t > 1 and orig_t != self.config.max_position_embeddings and (orig_t % 64) != 0:
            pad_t = ((orig_t + 63) // 64) * 64
            if orig_t < self.config.max_position_embeddings:
                pad_t = min(self.config.max_position_embeddings, pad_t)
            input_ids = F.pad(input_ids, (0, pad_t - orig_t), value=0)
        x = self.emb(input_ids)
        if past_key_values is None and not use_cache:
            for blk in self.blocks:
                x = blk(x)
            next_state = None
        else:
            st_in = self.init_state(len(input_ids), save=True) if past_key_values is None else past_key_values
            next_state = []
            for blk, st in zip(self.blocks, st_in):
                x, s_new = blk(x, st)
                next_state.append(s_new)
        logits = F.linear(self.norm(x), self.emb.weight)
        if input_ids.size(1) != orig_t:
            logits = logits[:, :orig_t]
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), labels[:, 1:].flatten(), ignore_index=-100)
        if not return_dict:
            out = (logits, next_state)
            return ((loss,) + out) if loss is not None else out
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=next_state)

    def save_pretrained(self, save_directory, **kwargs):
        super().save_pretrained(save_directory, **kwargs)
        src_dir = Path(__file__).resolve().parent
        dst_dir = Path(save_directory)
        for fn in ("configuration_dpcnet.py", "kernels_dpcnet.py", "modeling_dpcnet.py"):
            src = src_dir / fn
            dst = dst_dir / fn
            if src.exists() and src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
