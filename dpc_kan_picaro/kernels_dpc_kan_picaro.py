"""Triton & PyTorch kernels from DPCNet 5:1 v3 (PR #88) with intra-document ROSA trigram lookup."""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


def accelerated(x: torch.Tensor) -> bool:
    return triton is not None and x.is_cuda


_CAP_CACHE: dict[int, int] = {}


def _sm_major(device: torch.device) -> int:
    idx = device.index if device.index is not None else 0
    v = _CAP_CACHE.get(idx)
    if v is None:
        v = torch.cuda.get_device_capability(device)[0]
        _CAP_CACHE[idx] = v
    return v


def unit_torch(x: torch.Tensor) -> torch.Tensor:
    x = F.silu(x)
    return x * torch.rsqrt(x.square().sum(-1, True) + 1e-12)


def torch_wy_r2(z: torch.Tensor, gates: torch.Tensor, s: torch.Tensor):
    n, h, p, _ = s.shape
    t = z.size(1)
    q, k, v = z.float().unflatten(-1, (h, 5 * p)).transpose(1, 2).split((p, 2 * p, 2 * p), -1)
    g = gates.float().unflatten(-1, (h, 3)).transpose(1, 2).sigmoid()
    q = unit_torch(q)
    k = unit_torch(k.reshape(n, h, 2 * t, p))
    v = v.reshape(n, h, 2 * t, p).tanh()
    b = 2.0 * g[..., :2].flatten(2)
    u = F.softplus(gates.float()[..., 2::3].transpose(1, 2))
    l = -u / (1.0 + u)
    ys = []
    cur = s.float()
    for step in range(t):
        cur = cur * l[:, :, step].exp()[:, :, None, None]
        for r in range(2):
            idx = 2 * step + r
            kr = k[:, :, idx, :, None]
            vr = v[:, :, idx, :, None]
            br = b[:, :, idx, None, None]
            cur = cur + br * (vr - cur @ kr) @ kr.mT
        ys.append((cur @ q[:, :, step, :, None]).squeeze(-1))
    return torch.stack(ys, 2).transpose(1, 2), cur


if triton is not None:

    @triton.jit
    def _dot_ieee(a, b):
        return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")

    @triton.jit
    def _mma(a, b, FAST_TC: tl.constexpr, USE_FP16: tl.constexpr):
        if FAST_TC:
            dt: tl.constexpr = tl.float16 if USE_FP16 else tl.bfloat16
            return tl.dot(a.to(dt), b.to(dt), out_dtype=tl.float32)
        else:
            return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")

    @triton.jit
    def _inv16(lower):
        i = tl.arange(0, 16)
        level = i[:, None] ^ i[None, :]
        a = (level == 0).to(tl.float32) + tl.where(level == 1, lower, 0.0)
        for b in tl.static_range(1, 4):
            a += _dot_ieee(_dot_ieee(a, tl.where((level >> b) == 1, lower, 0.0)), a)
        return a

    @triton.jit
    def _inv32_block(lower):
        left, right = tl.split(tl.reshape(lower, (32, 2, 16)).permute(0, 2, 1))
        ll, pl = tl.split(tl.reshape(left, (2, 16, 16)).permute(1, 2, 0))
        zero, rr = tl.split(tl.reshape(right, (2, 16, 16)).permute(1, 2, 0))
        lo, hi = _inv16(ll), _inv16(rr)
        mid = _dot_ieee(_dot_ieee(hi, pl), lo)
        left = tl.reshape(tl.join(lo, mid).permute(2, 0, 1), (32, 16))
        right = tl.reshape(tl.join(zero, hi).permute(2, 0, 1), (32, 16))
        return tl.reshape(tl.join(left, right).permute(0, 2, 1), (32, 32))

    @triton.jit
    def _unit(x):
        a = x * tl.sigmoid(x)
        return a * tl.rsqrt(tl.sum(a * a, 1) + 1.0e-12)[:, None]

    @triton.jit
    def _unit_grad(x, dy):
        f = tl.sigmoid(x)
        a = x * f
        inv = tl.rsqrt(tl.sum(a * a, 1) + 1.0e-12)[:, None]
        y = a * inv
        return (dy - y * tl.sum(y * dy, 1)[:, None]) * inv * f * (1.0 + x * (1.0 - f))

    @triton.jit
    def _conv4_fwd(X, W, B, Y, T: tl.constexpr, C: tl.constexpr, BC: tl.constexpr, BT: tl.constexpr):
        b = tl.program_id(0)
        t = tl.program_id(1) * BT + tl.arange(0, BT)
        c = tl.program_id(2) * BC + tl.arange(0, BC)
        cm = c < C
        acc = tl.load(B + c, cm, 0.0).to(tl.float32)[None, :] + tl.zeros((BT, BC), tl.float32)
        base = b * T * C
        for k in tl.static_range(4):
            tk = t - 3 + k
            w = tl.load(W + c * 4 + k, cm, 0.0).to(tl.float32)
            xv = tl.load(X + base + tk[:, None] * C + c[None, :], (tk[:, None] >= 0) & (tk[:, None] < T) & cm[None, :], 0.0).to(tl.float32)
            acc += xv * w[None, :]
        tl.store(Y + base + t[:, None] * C + c[None, :], acc, (t[:, None] < T) & cm[None, :])

    @triton.jit
    def _conv4_bwd(X, W, DY, DX, DW, DB, T: tl.constexpr, C: tl.constexpr, BC: tl.constexpr, BT: tl.constexpr):
        b = tl.program_id(0)
        tb = tl.program_id(1)
        t = tb * BT + tl.arange(0, BT)
        c = tl.program_id(2) * BC + tl.arange(0, BC)
        cm = c < C
        tm = t < T
        base = b * T * C
        dy0 = tl.load(DY + base + t[:, None] * C + c[None, :], tm[:, None] & cm[None, :], 0.0).to(tl.float32)
        nblocks = tl.cdiv(T, BT)
        pid_r = b * nblocks + tb
        tl.store(DB + pid_r * C + c, tl.sum(dy0, 0), cm)
        dx = tl.zeros((BT, BC), tl.float32)
        for k in tl.static_range(4):
            w = tl.load(W + c * 4 + k, cm, 0.0).to(tl.float32)
            tk_in = t - 3 + k
            xv = tl.load(X + base + tk_in[:, None] * C + c[None, :], (tk_in[:, None] >= 0) & (tk_in[:, None] < T) & cm[None, :], 0.0).to(tl.float32)
            tl.store(DW + (pid_r * 4 + k) * C + c, tl.sum(dy0 * xv, 0), cm)
            tk_out = t + 3 - k
            dyk = tl.load(DY + base + tk_out[:, None] * C + c[None, :], (tk_out[:, None] >= 0) & (tk_out[:, None] < T) & cm[None, :], 0.0).to(tl.float32)
            dx += dyk * w[None, :]
        tl.store(DX + base + t[:, None] * C + c[None, :], dx, tm[:, None] & cm[None, :])

    @triton.jit
    def _layout_turbo(Z, Gates, Q, R, K, V, End, DZ, DG, DE, T: tl.constexpr, H: tl.constexpr,
                      P: tl.constexpr, SB: tl.constexpr, ST: tl.constexpr, BACK: tl.constexpr,
                      DE_TILES: tl.constexpr):
        n = tl.program_id(0)
        nc: tl.constexpr = tl.cdiv(T, 32)
        h = n // nc
        i, j = tl.arange(0, 32), tl.arange(0, P)
        t = (n % nc) * 32 + i
        g = ((h // H * T + t) * H + h % H) * 3
        x = h // H * SB + t[:, None] * ST + h % H * 5 * P + j[None, :]
        valid = t < T
        xg = tl.load(Gates + g + 2, valid, 0.0).to(tl.float32)
        sp = tl.maximum(xg, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(xg)))
        a = tl.exp(tl.cumsum(tl.where(valid, -sp / (1.0 + sp), 0.0), 0))
        u = tl.load(Z + x, valid[:, None], 0.0).to(tl.float32)
        off = (n * 32 + i[:, None]) * P + j[None, :]
        if BACK:
            dq = tl.load(Q + off).to(tl.float32)
            dl = tl.sum(_unit(u) * a[:, None] * dq, 1)
            tl.store(DZ + x, _unit_grad(u, dq * a[:, None]), valid[:, None])
        else:
            tl.store(End + n, tl.sum(tl.where(i == 31, a, 0.0), 0))
            tl.store(Q + off, _unit(u) * a[:, None])
        for r in tl.static_range(2):
            kx = x + (1 + r) * P
            vx = kx + 2 * P
            key = tl.load(Z + kx, valid[:, None], 0.0).to(tl.float32)
            val = tl.load(Z + vx, valid[:, None], 0.0).to(tl.float32)
            k = _unit(key)
            v = tl.where(tl.abs(val) < 0.01, val * (1.0 - val * val / 3.0), 2.0 * tl.sigmoid(2.0 * val) - 1.0)
            b = 2.0 * tl.sigmoid(tl.load(Gates + g + r, valid, 0.0).to(tl.float32))
            pos = (n * 64 + 2 * i[:, None] + r) * P + j[None, :]
            if BACK:
                dr = tl.load(R + pos).to(tl.float32)
                dk = tl.load(K + pos).to(tl.float32)
                dv = tl.load(V + pos).to(tl.float32)
                db = tl.sum(v * dv + k * a[:, None] * dr, 1)
                dl += tl.sum(k * ((a * b)[:, None] * dr - dk / a[:, None]), 1)
                tl.store(DG + g + r, db * b * (1.0 - 0.5 * b), valid)
                tl.store(DZ + kx, _unit_grad(key, dr * (a * b)[:, None] + dk / a[:, None]), valid[:, None])
                tl.store(DZ + vx, dv * b[:, None] * (1.0 - v * v), valid[:, None])
            else:
                tl.store(R + pos, k * (a * b)[:, None])
                tl.store(K + pos, k / a[:, None])
                tl.store(V + pos, v * b[:, None])
        if BACK:
            dg = tl.cumsum(dl, 0, reverse=True) + tl.sum(tl.load(DE + n * DE_TILES + tl.arange(0, DE_TILES)), 0)
            tl.store(DG + g + 2, -tl.sigmoid(xg) * dg / ((1.0 + sp) * (1.0 + sp)), valid)

    @triton.jit
    def _prepare_turbo(Q, R, K, A, G, P: tl.constexpr, FAST_TC: tl.constexpr, USE_FP16: tl.constexpr):
        n, tile = tl.program_id(0), tl.program_id(1)
        i, j = tl.arange(0, 32), tl.arange(0, 16)
        row, col = (tile + 1) // 2, tile // 2
        kk = tl.zeros((32, 32), tl.float32)
        qk = tl.zeros((16, 32), tl.float32)
        for r in tl.static_range(P // 16):
            d = r * 16 + j
            k = tl.load(K + ((2 * n + col) * 32 + i[:, None]) * P + d[None, :])
            r_blk = tl.load(R + ((2 * n + row) * 32 + i[:, None]) * P + d[None, :])
            q_blk = tl.load(Q + ((2 * n + row) * 16 + j[:, None]) * P + d[None, :])
            kk += _mma(r_blk, tl.trans(k), FAST_TC, USE_FP16)
            qk += _mma(q_blk, tl.trans(k), FAST_TC, USE_FP16)
        m = (3 * n + tile) * 32
        tl.store(G + (m // 2 + j[:, None]) * 32 + i[None, :], tl.where((tile == 1) | (j[:, None] >= i[None, :] // 2), qk, 0.0))
        if tile == 1:
            a = -kk
        else:
            a = _inv32_block(tl.where(i[:, None] > i[None, :], -kk, 0.0))
        tl.store(A + (m + i[:, None]) * 32 + i[None, :], a)

    @triton.jit
    def _halves_bv(x, BV: tl.constexpr):
        return tl.split(tl.reshape(x, (2, 32, BV)).permute(1, 2, 0))

    @triton.jit
    def _carry_turbo(Q, R, K, V, End, A, G, S, Out, Y, U, Hist, DS, DE,
                     T: tl.constexpr, H: tl.constexpr, N: tl.constexpr, P: tl.constexpr, BV: tl.constexpr,
                     BACK: tl.constexpr, SAVE: tl.constexpr, FAST_TC: tl.constexpr, USE_FP16: tl.constexpr):
        h, tile = tl.program_id(0), tl.program_id(1)
        b_idx = h // H
        h_idx = h % H
        i, j, d = tl.arange(0, 64), tl.arange(0, P), tile * BV + tl.arange(0, BV)
        l, t = tl.arange(0, 32), tl.arange(0, 16)
        sm = (h * P + d[None, :]) * P + j[:, None]
        s = tl.load(S + sm).to(tl.float32)
        ntiles: tl.constexpr = P // BV
        for step in tl.range(N):
            c_idx = N - 1 - step if BACK else step
            n = h * N + c_idx
            x = (n * 64 + i[:, None]) * P
            yq = (n * 32 + l[:, None]) * P
            t_l = c_idx * 32 + l
            tl_m = t_l < T
            y_out = ((b_idx * T + t_l[:, None]) * H + h_idx) * P + d[None, :]
            mat = A + (n * 96 + l[:, None]) * 32 + l[None, :]
            g = G + (n * 48 + t[:, None]) * 32 + l[None, :]
            pos = (n * P + j[:, None]) * P + d[None, :]
            hist = Hist + pos + h * P * P if SAVE else Hist
            end = tl.load(End + n)
            if BACK:
                h_next = tl.load(hist + P * P).to(tl.float32)
                tl.store(DE + n * ntiles + tile, tl.sum(s * h_next))
                s *= end
                tl.store(DS + pos, s)
                dy = tl.load(Y + y_out, tl_m[:, None], 0.0).to(tl.float32)
                dy0, dy1 = tl.split(tl.reshape(dy, (2, 16, BV)).permute(1, 2, 0))
                k_blk = tl.load(K + x + j[None, :])
                b0, b1 = _halves_bv(_mma(k_blk, s, FAST_TC, USE_FP16), BV)
                a0 = tl.load(mat)
                a10 = tl.load(mat + 1024)
                a1 = tl.load(mat + 2048)
                g0 = tl.load(g)
                g10 = tl.load(g + 512)
                g1 = tl.load(g + 1024)
                r1 = _mma(tl.trans(a1), b1 + _mma(tl.trans(g1), dy1, FAST_TC, USE_FP16), FAST_TC, USE_FP16)
                b0 += _mma(tl.trans(g0), dy0, FAST_TC, USE_FP16) + _mma(tl.trans(g10), dy1, FAST_TC, USE_FP16)
                r0 = _mma(tl.trans(a0), b0 + _mma(tl.trans(a10), r1, FAST_TC, USE_FP16), FAST_TC, USE_FP16)
                dr = tl.reshape(tl.join(r0, r1).permute(2, 0, 1), (64, BV))
                tl.store(U + x + d[None, :], dr)
                q_blk = tl.load(Q + yq + j[None, :])
                r_blk = tl.load(R + x + j[None, :])
                s += _mma(tl.trans(q_blk), dy, FAST_TC, USE_FP16) - _mma(tl.trans(r_blk), dr, FAST_TC, USE_FP16)
            else:
                if SAVE:
                    tl.store(hist, s)
                r_blk = tl.load(R + x + j[None, :])
                v_blk = tl.load(V + x + d[None, :]).to(tl.float32)
                b0, b1 = _halves_bv(v_blk - _mma(r_blk, s, FAST_TC, USE_FP16), BV)
                a0 = tl.load(mat)
                a10 = tl.load(mat + 1024)
                a1 = tl.load(mat + 2048)
                u0 = _mma(a0, b0, FAST_TC, USE_FP16)
                u1 = _mma(a1, b1 + _mma(a10, u0, FAST_TC, USE_FP16), FAST_TC, USE_FP16)
                u = tl.reshape(tl.join(u0, u1).permute(2, 0, 1), (64, BV))
                if SAVE:
                    tl.store(U + x + d[None, :], u)
                g0 = tl.load(g)
                g10 = tl.load(g + 512)
                g1 = tl.load(g + 1024)
                y0 = _mma(g0, u0, FAST_TC, USE_FP16)
                y1 = _mma(g10, u0, FAST_TC, USE_FP16) + _mma(g1, u1, FAST_TC, USE_FP16)
                local = tl.reshape(tl.join(y0, y1).permute(2, 0, 1), (32, BV))
                q_blk = tl.load(Q + yq + j[None, :])
                tl.store(Y + y_out, _mma(q_blk, s, FAST_TC, USE_FP16) + local, tl_m[:, None])
                k_blk = tl.load(K + x + j[None, :])
                s = (s + _mma(tl.trans(k_blk), u, FAST_TC, USE_FP16)) * end
        if SAVE and not BACK:
            tl.store(Hist + ((h * (N + 1) + N) * P + j[:, None]) * P + d[None, :], s)
        tl.store(Out + sm, s)

    @triton.jit
    def _local_turbo(U, DY, DR, AK, AQ, T: tl.constexpr, H: tl.constexpr, N: tl.constexpr,
                     P: tl.constexpr, FAST_TC: tl.constexpr, USE_FP16: tl.constexpr):
        n, tile = tl.program_id(0), tl.program_id(1)
        hh = n // N
        c_idx = n % N
        b_idx = hh // H
        h_idx = hh % H
        i, j = tl.arange(0, 32), tl.arange(0, 16)
        row = ((tile + 1) // 2) * 32
        col = (tile // 2) * 32
        t_j = c_idx * 32 + row // 2 + j
        tj_m = t_j < T
        ak = tl.zeros((32, 32), tl.float32)
        aq = tl.zeros((16, 32), tl.float32)
        for r in tl.static_range(P // 16):
            d = r * 16 + j
            u = tl.load(U + (n * 64 + col + i[:, None]) * P + d[None, :])
            dr = tl.load(DR + (n * 64 + row + i[:, None]) * P + d[None, :])
            dy = tl.load(DY + ((b_idx * T + t_j[:, None]) * H + h_idx) * P + d[None, :], tj_m[:, None], 0.0)
            ak -= _mma(dr, tl.trans(u), FAST_TC, USE_FP16)
            aq += _mma(dy, tl.trans(u), FAST_TC, USE_FP16)
        m = (3 * n + tile) * 32
        tl.store(AK + (m + i[:, None]) * 32 + i[None, :], tl.where((tile == 1) | (i[:, None] > i[None, :]), ak, 0.0))
        tl.store(AQ + (m // 2 + j[:, None]) * 32 + i[None, :], tl.where((tile == 1) | (j[:, None] >= i[None, :] // 2), aq, 0.0))

    @triton.jit
    def _grad_turbo(Q, R, K, U, DY, DR, S, DS, AK, AQ, DQ, DK, DRout,
                    T: tl.constexpr, H: tl.constexpr, N: tl.constexpr, P: tl.constexpr, BD: tl.constexpr,
                    FAST_TC: tl.constexpr, USE_FP16: tl.constexpr):
        n, dtile = tl.program_id(0), tl.program_id(1)
        hh = n // N
        c_idx = n % N
        b_idx = hh // H
        h_idx = hh % H
        l, t, j = tl.arange(0, 32), tl.arange(0, 16), tl.arange(0, P)
        d = dtile * BD + tl.arange(0, BD)
        sm = (n * P + d[:, None]) * P + j[None, :]
        s = tl.load(S + sm + hh * P * P)
        ds = tl.load(DS + sm)
        k0 = tl.load(K + (n * 64 + l[:, None]) * P + d[None, :])
        k1 = tl.load(K + (n * 64 + 32 + l[:, None]) * P + d[None, :])
        r0 = tl.load(R + (n * 64 + l[:, None]) * P + d[None, :])
        r1 = tl.load(R + (n * 64 + 32 + l[:, None]) * P + d[None, :])
        q0 = tl.load(Q + (n * 32 + t[:, None]) * P + d[None, :])
        q1 = tl.load(Q + (n * 32 + 16 + t[:, None]) * P + d[None, :])
        t0 = c_idx * 32 + t
        t1 = t0 + 16
        dy0 = tl.load(DY + ((b_idx * T + t0[:, None]) * H + h_idx) * P + j[None, :], t0[:, None] < T, 0.0)
        dy1 = tl.load(DY + ((b_idx * T + t1[:, None]) * H + h_idx) * P + j[None, :], t1[:, None] < T, 0.0)
        dr0 = tl.load(DR + (n * 64 + l[:, None]) * P + j[None, :])
        dr1 = tl.load(DR + (n * 64 + 32 + l[:, None]) * P + j[None, :])
        u0 = tl.load(U + (n * 64 + l[:, None]) * P + j[None, :])
        u1 = tl.load(U + (n * 64 + 32 + l[:, None]) * P + j[None, :])
        ak0 = tl.load(AK + (n * 96 + l[:, None]) * 32 + l[None, :])
        ak10 = tl.load(AK + (n * 96 + 32 + l[:, None]) * 32 + l[None, :])
        ak1 = tl.load(AK + (n * 96 + 64 + l[:, None]) * 32 + l[None, :])
        aq0 = tl.load(AQ + (n * 48 + t[:, None]) * 32 + l[None, :])
        aq10 = tl.load(AQ + (n * 48 + 16 + t[:, None]) * 32 + l[None, :])
        aq1 = tl.load(AQ + (n * 48 + 32 + t[:, None]) * 32 + l[None, :])
        dq0 = _mma(dy0, tl.trans(s), FAST_TC, USE_FP16) + _mma(aq0, k0, FAST_TC, USE_FP16)
        dq1 = _mma(dy1, tl.trans(s), FAST_TC, USE_FP16) + _mma(aq10, k0, FAST_TC, USE_FP16) + _mma(aq1, k1, FAST_TC, USE_FP16)
        tl.store(DQ + (n * 32 + t[:, None]) * P + d[None, :], dq0)
        tl.store(DQ + (n * 32 + 16 + t[:, None]) * P + d[None, :], dq1)
        drr0 = _mma(ak0, k0, FAST_TC, USE_FP16) - _mma(dr0, tl.trans(s), FAST_TC, USE_FP16)
        drr1 = _mma(ak10, k0, FAST_TC, USE_FP16) + _mma(ak1, k1, FAST_TC, USE_FP16) - _mma(dr1, tl.trans(s), FAST_TC, USE_FP16)
        tl.store(DRout + (n * 64 + l[:, None]) * P + d[None, :], drr0)
        tl.store(DRout + (n * 64 + 32 + l[:, None]) * P + d[None, :], drr1)
        dk0 = (_mma(u0, tl.trans(ds), FAST_TC, USE_FP16)
               + _mma(tl.trans(ak0), r0, FAST_TC, USE_FP16)
               + _mma(tl.trans(ak10), r1, FAST_TC, USE_FP16)
               + _mma(tl.trans(aq0), q0, FAST_TC, USE_FP16)
               + _mma(tl.trans(aq10), q1, FAST_TC, USE_FP16))
        dk1 = (_mma(u1, tl.trans(ds), FAST_TC, USE_FP16)
               + _mma(tl.trans(ak1), r1, FAST_TC, USE_FP16)
               + _mma(tl.trans(aq1), q1, FAST_TC, USE_FP16))
        tl.store(DK + (n * 64 + l[:, None]) * P + d[None, :], dk0)
        tl.store(DK + (n * 64 + 32 + l[:, None]) * P + d[None, :], dk1)

    @triton.jit
    def _affine(f, a, g, b):
        return f * g, b + g * a

    @triton.jit
    def _scan_write(FG, U, S, Y, T: tl.constexpr, D: tl.constexpr, BACK: tl.constexpr):
        n = tl.program_id(0)
        d = tl.program_id(1) * 16 + tl.arange(0, 16)
        i = tl.arange(0, 64)
        carry = tl.full((16,), 0.0, tl.float32) if BACK else tl.load(S + n * D + d)
        for r in tl.range(tl.cdiv(T, 64), num_stages=1):
            j = r * 64 + i
            t = T - 1 - j if BACK else j
            off = (n * T + t[:, None]) * D + d[None, :]
            f = tl.load(FG + off + D, (j[:, None] > 0) & (j[:, None] < T), 0.0) if BACK else tl.load(FG + off, j[:, None] < T, 1.0)
            u = tl.load(U + off, j[:, None] < T, 0.0)
            p, w = tl.associative_scan((f, u), 0, _affine)
            y = p * carry[None, :] + w
            tl.store(Y + off, y, j[:, None] < T)
            carry = tl.sum(tl.where(i[:, None] == 63, y, 0.0), 0)

    @triton.jit
    def _four(x, N: tl.constexpr):
        j, r = tl.arange(0, N), tl.arange(0, 4)
        for i in tl.static_range(4):
            v, k = tl.max(x, 1, return_indices=True)
            if i == 0:
                val = v[:, None] + 0.0 * r[None, :]
                idx = k[:, None] + 0 * r[None, :]
            else:
                val = tl.where(r[None, :] == i, v[:, None], val)
                idx = tl.where(r[None, :] == i, k[:, None], idx)
            x = tl.where(j[None, :] == k[:, None], -float("inf"), x)
        return val, idx

    @triton.jit
    def _mark(I, Bits, E: tl.constexpr, S: tl.constexpr, L: tl.constexpr):
        n = tl.program_id(0)
        e = tl.program_id(1) * 128 + tl.arange(0, 128)
        slot = tl.load(I + n * E + e, e < E, 0).to(tl.int32)
        t = tl.where(e < 4, e, 3 + e // 4)
        tl.atomic_or(Bits + (n * S + slot) * L + t // 32, 1 << (t % 32), e < E, sem="relaxed")

    @triton.jit
    def _links(I, Bits, Next, Prev, E: tl.constexpr, S: tl.constexpr, L: tl.constexpr, R: tl.constexpr):
        n = tl.program_id(0)
        e = tl.program_id(1) * R + tl.arange(0, R)
        slot = tl.load(I + n * E + e, e < E, 0).to(tl.int32)
        t = tl.where(e < 4, e, 3 + e // 4) + 1
        base = Bits + (n * S + slot) * L
        word = t // 32
        bits = tl.load(base + word, word < L, 0) & (-1 << (t % 32))
        more = (bits == 0) & (word + 1 < L) & (e < E)
        while tl.max(more.to(tl.int32), 0) != 0:
            j = word[:, None] + 1 + tl.arange(0, 16)[None, :]
            data = tl.load(base[:, None] + j, more[:, None] & (j < L), 0)
            first = tl.min(tl.where(data != 0, j, L), 1)
            word = tl.where(more, tl.minimum(first, word + 16), word)
            bits = tl.where(more, tl.load(base + word, more & (word < L), 0), bits)
            more = (bits == 0) & (word + 1 < L) & (e < E)
        low = (bits & -bits).to(tl.uint32).to(tl.float32)
        u = word * 32 + (low.to(tl.int32, bitcast=True) >> 23) - 127
        h = tl.arange(0, 4)
        cand = (u[:, None] - 3) * 4 + h[None, :]
        valid = (bits != 0) & (e < E)
        keys = tl.load(I + n * E + cand, (valid & (u >= 4))[:, None], -1)
        nxt = tl.where(u < 4, u, tl.max(tl.where(keys == slot[:, None], cand, -1), 1))
        tl.store(Next + n * E + e, tl.where(valid, nxt + 1, 0), e < E)
        tl.store(Prev + n * E + nxt, e + 1, valid)

    @triton.jit
    def _lru_cut_kernel(Prev, Next, Miss, E: tl.constexpr, K: tl.constexpr, STEP: tl.constexpr):
        b = tl.program_id(0)
        e = tl.program_id(1) + 4
        if e >= E:
            return
        base = b * E
        p = tl.load(Prev + base + e) - 1
        if p < 4:
            if p >= 0:
                tl.store(Miss + base + e, True)
            return
        g = (e // 4) * 4
        if g - p - 1 < K:
            return
        cnt = 0
        pos = p + 1
        offs = tl.arange(0, STEP)
        while (pos < g) and (cnt < K):
            j = pos + offs
            m = j < g
            pj = tl.load(Prev + base + j, m, E) - 1
            cnt += tl.sum((m & (pj < p)).to(tl.int32), 0)
            pos += STEP
        if cnt >= K:
            tl.store(Miss + base + e, True)

    @triton.jit
    def _lru_apply_cut(Prev, Next, Miss, E: tl.constexpr):
        b = tl.program_id(0)
        e = tl.program_id(1) * 128 + tl.arange(0, 128)
        m = e < E
        base = b * E
        miss = tl.load(Miss + base + e, m, False)
        if tl.max(miss.to(tl.int32), 0) != 0:
            p = tl.load(Prev + base + e, m & miss, 0) - 1
            tl.store(Prev + base + e, 0, m & miss)
            tl.store(Next + base + p, 0, m & miss & (p >= 0))

    @triton.jit
    def _sketch_scan_fwd(Beta, Keys, Start, Link, PriorK, C, Dot, Norm, E: tl.constexpr, USE_FP16: tl.constexpr):
        b = tl.program_id(0)
        e = tl.program_id(1) * 8 + tl.arange(0, 8)
        k = tl.arange(0, 32)
        live = (e < E) & (tl.load(Start + b * E + e, e < E, 1) == 0)
        a = tl.zeros((8, 32), tl.float32)
        while tl.max(live.to(tl.int32), 0) != 0:
            j = b * E + e
            row = j // 4
            q = tl.load(Keys + row[:, None] * 32 + k[None, :], live[:, None], 0.0).to(tl.float32)
            tl.store(PriorK + j[:, None] * 32 + k[None, :], a, live[:, None])
            read = live & (e >= 4)
            norm = tl.sqrt(tl.sum(a * a, 1))
            dot = tl.sum(a * q, 1) / (norm + 1.0e-7)
            c = tl.maximum(0.0, 2.0 * tl.minimum(dot, 1.0) - 1.0)
            r_idx = j - 4 * b - 4
            tl.store(C + r_idx, c, read)
            tl.store(Dot + r_idx, dot, read)
            tl.store(Norm + r_idx, norm, read)
            beta = tl.load(Beta + j, live, 0.0)[:, None]
            upd = (1.0 - beta) * a + beta * q
            a = upd.to(tl.float16).to(tl.float32) if USE_FP16 else upd
            nxt = tl.load(Link + j, live, 0) - 1
            e = nxt
            live = nxt >= 0

    @triton.jit
    def _val_scan_read_fwd(Beta, X, Q, C, Start, Link, PriorM, Y,
                           T: tl.constexpr, E: tl.constexpr, D: tl.constexpr,
                           V: tl.constexpr, USE_FP16: tl.constexpr):
        b, tile = tl.program_id(0), tl.program_id(2)
        d = tile * V + tl.arange(0, V)
        dm = d < D
        e = tl.program_id(1) * 8 + tl.arange(0, 8)
        live = (e < E) & (tl.load(Start + b * E + e, e < E, 1) == 0)
        a = tl.zeros((8, V), tl.float32)
        while tl.max(live.to(tl.int32), 0) != 0:
            j = b * E + e
            row = j // 4 - b
            use = live[:, None] & dm[None, :]
            tl.store(PriorM + j[:, None] * D + d[None, :], a, use)
            read = live & (e >= 4)
            r_idx = j - 4 * b - 4
            w_rd = tl.load(Q + r_idx, read, 0.0) * tl.load(C + r_idx, read, 0.0)
            rm = (read & (w_rd != 0.0))[:, None] & dm[None, :]
            tl.atomic_add(Y + (row[:, None] - 1) * D + d[None, :], w_rd[:, None] * a, rm, sem="relaxed")
            wr = live & (e < E - 4)
            x = tl.load(X + row[:, None] * D + d[None, :], wr[:, None] & dm[None, :], 0.0).to(tl.float32)
            beta = tl.load(Beta + j, wr, 0.0)[:, None]
            upd = (1.0 - beta) * a + beta * x
            a = upd.to(tl.float16).to(tl.float32) if USE_FP16 else upd
            nxt = tl.load(Link + j, live, 0) - 1
            e = nxt
            live = nxt >= 0

    @triton.jit
    def _val_scan_bwd(Beta, X, Q, C, DY, PriorM, Start, Link, DX, DB, DW_P,
                      T: tl.constexpr, E: tl.constexpr, D: tl.constexpr,
                      V: tl.constexpr, NT: tl.constexpr, USE_FP16: tl.constexpr):
        b, tile = tl.program_id(0), tl.program_id(2)
        d = tile * V + tl.arange(0, V)
        dm = d < D
        e = tl.program_id(1) * 8 + tl.arange(0, 8)
        live = (e < E) & (tl.load(Start + b * E + e, e < E, 1) == 0)
        a = tl.zeros((8, V), tl.float32)
        while tl.max(live.to(tl.int32), 0) != 0:
            j = b * E + e
            row = j // 4 - b
            use = live[:, None] & dm[None, :]
            old = tl.load(PriorM + j[:, None] * D + d[None, :], use, 0.0).to(tl.float32)
            wr = live & (e < E - 4)
            x = tl.load(X + row[:, None] * D + d[None, :], wr[:, None] & dm[None, :], 0.0).to(tl.float32)
            beta = tl.load(Beta + j, wr, 0.0)[:, None]
            tl.store(DB + j * NT + tile, tl.sum(a * (x - old), 1), live)
            tl.atomic_add(DX + row[:, None] * D + d[None, :], beta * a, wr[:, None] & dm[None, :], sem="relaxed")
            read = live & (e >= 4)
            r_idx = j - 4 * b - 4
            dy = tl.load(DY + (row[:, None] - 1) * D + d[None, :], read[:, None] & dm[None, :], 0.0).to(tl.float32)
            tl.store(DW_P + r_idx * NT + tile, tl.sum(old * dy, 1), read)
            w_rd = tl.load(Q + r_idx, read, 0.0) * tl.load(C + r_idx, read, 0.0)
            a = tl.where(read[:, None], w_rd[:, None] * dy, 0.0) + (1.0 - beta) * a
            nxt = tl.load(Link + j, live, 0) - 1
            e = nxt
            live = nxt >= 0

    @triton.jit
    def _sketch_scan_bwd(Beta, Keys, Q, DC, DW, Dot, Norm, PriorK, Start, Link,
                         DK_W, DK_R, DB_K, E: tl.constexpr, USE_FP16: tl.constexpr):
        b = tl.program_id(0)
        e = tl.program_id(1) * 8 + tl.arange(0, 8)
        k = tl.arange(0, 32)
        live = (e < E) & (tl.load(Start + b * E + e, e < E, 1) == 0)
        a = tl.zeros((8, 32), tl.float32)
        while tl.max(live.to(tl.int32), 0) != 0:
            j = b * E + e
            row = j // 4
            q = tl.load(Keys + row[:, None] * 32 + k[None, :], live[:, None], 0.0).to(tl.float32)
            old = tl.load(PriorK + j[:, None] * 32 + k[None, :], live[:, None], 0.0).to(tl.float32)
            beta = tl.load(Beta + j, live, 0.0)[:, None]
            tl.store(DB_K + j, tl.sum(a * (q - old), 1), live)
            tl.atomic_add(DK_W + row[:, None] * 32 + k[None, :], beta * a, live[:, None], sem="relaxed")
            read = live & (e >= 4)
            r_idx = j - 4 * b - 4
            dot = tl.load(Dot + r_idx, read, 0.0)
            norm = tl.load(Norm + r_idx, read, 0.0)
            dc = tl.load(DC + r_idx, read, 0.0) + tl.load(DW + r_idx, read, 0.0) * tl.load(Q + r_idx, read, 0.0)
            dd = tl.where(read & (dot > 0.5) & (dot <= 1.0), 2.0 * dc / (norm + 1.0e-7), 0.0)
            ds = dd[:, None] * (q - old * (dot / tl.maximum(norm, 1.0e-30))[:, None])
            tl.atomic_add(DK_R + (row[:, None] - b - 1) * 32 + k[None, :], dd[:, None] * old, read[:, None], sem="relaxed")
            a = ds + (1.0 - beta) * a
            nxt = tl.load(Link + j, live, 0) - 1
            e = nxt
            live = nxt >= 0

    @triton.jit
    def _route_epilogue(Out, InvNorm, I, Z, P, Key, Norm, T: tl.constexpr):
        t = tl.program_id(0) * 16 + tl.arange(0, 16)
        tm = t < T
        j, k = tl.arange(0, 128), tl.arange(0, 32)
        sk = tl.load(Out + t[:, None] * 160 + 128 + k[None, :], tm[:, None], 0.0).to(tl.float32)
        sq = tl.sum(sk * sk, 1)
        tl.store(Norm + t, tl.sqrt(sq), tm)
        tl.store(Key + t[:, None] * 32 + k[None, :], sk * tl.rsqrt(tl.maximum(sq, 1.0e-12))[:, None], tm[:, None])
        inv = tl.load(InvNorm + t, tm, 1.0)
        sc = tl.load(Out + t[:, None] * 160 + j[None, :], tm[:, None], 0.0).to(tl.float32) * inv[:, None]
        left, right = tl.split(tl.reshape(sc, (16, 2, 64)).permute(0, 2, 1))
        a, i = _four(left, 64)
        b, jj = _four(right, 64)
        z, rank = _four(tl.reshape(a[:, :, None] + b[:, None, :], (16, 16)), 16)
        ids = tl.gather(i, rank // 4, 1) * 64 + tl.gather(jj, rank % 4, 1)
        z3 = 3.0 * z
        u = z3 * tl.sigmoid(z3)
        u2 = u * u
        p = u2 * tl.rsqrt(tl.maximum(tl.sum(u2 * u2, 1), 1.0e-24))[:, None]
        off = t[:, None] * 4 + tl.arange(0, 4)[None, :]
        tl.store(I + off, ids, tm[:, None])
        tl.store(Z + off, z3, tm[:, None])
        tl.store(P + off, p, tm[:, None])

    @triton.jit
    def _route_bwd_prep(Ids, Z, P, DP, Key, Norm, DK, DScores, DSSk, BT: tl.constexpr):
        t = tl.program_id(0) * 16 + tl.arange(0, 16)
        tm = t < BT
        h = tl.arange(0, 4)
        k = tl.arange(0, 32)
        off4 = t[:, None] * 4 + h[None, :]
        z = tl.load(Z + off4, tm[:, None], 0.0).to(tl.float32)
        p = tl.load(P + off4, tm[:, None], 0.0).to(tl.float32)
        dp = tl.load(DP + off4, tm[:, None], 0.0).to(tl.float32)
        ids = tl.load(Ids + off4, tm[:, None], 0).to(tl.int32)
        sig = tl.sigmoid(z)
        u = z * sig
        unorm = tl.sqrt(tl.sum(u * u * u * u, 1))
        du = (dp - tl.where(unorm >= 1.0e-12, tl.sum(p * dp, 1), 0.0)[:, None] * p) / tl.maximum(unorm, 1.0e-12)[:, None]
        ds = 6.0 * du * u * sig * (1.0 + z * (1.0 - sig))
        tl.atomic_add(DScores + t[:, None] * 128 + (ids // 64), ds, tm[:, None], sem="relaxed")
        tl.atomic_add(DScores + t[:, None] * 128 + (64 + (ids % 64)), ds, tm[:, None], sem="relaxed")
        off32 = t[:, None] * 32 + k[None, :]
        key = tl.load(Key + off32, tm[:, None], 0.0).to(tl.float32)
        dk = tl.load(DK + off32, tm[:, None], 0.0).to(tl.float32)
        nrm = tl.load(Norm + t, tm, 1.0).to(tl.float32)
        dot = tl.sum(dk * key, 1)
        dsk = (dk - key * tl.where(nrm >= 1.0e-6, dot, 0.0)[:, None]) / tl.maximum(nrm, 1.0e-6)[:, None]
        tl.store(DSSk + off32, dsk, tm[:, None])

    @triton.jit
    def _route_bwd_proj(X, GRoute, DXSk, DX, BT: tl.constexpr, D: tl.constexpr, V: tl.constexpr):
        t = tl.program_id(0)
        d = tl.arange(0, V)
        dm = d < D
        off = t * D + d
        x = tl.load(X + off, dm, 0.0).to(tl.float32)
        g = tl.load(GRoute + off, dm, 0.0).to(tl.float32)
        sk = tl.load(DXSk + off, dm, 0.0).to(tl.float32)
        nrm = tl.sqrt(tl.sum(x * x, 0))
        inv = 1.0 / tl.maximum(nrm, 1.0e-12)
        unit = x * inv
        dx_r = (g - tl.where(nrm >= 1.0e-12, tl.sum(unit * g, 0), 0.0) * unit) * inv
        tl.store(DX + off, dx_r + sk, dm)

    @triton.jit
    def _pkm_gate_norm_fwd(U, Mix, C, Y, InvRms, D: tl.constexpr, V: tl.constexpr, EPS: tl.constexpr):
        r = tl.program_id(0)
        d = tl.arange(0, V)
        dm = d < D
        u = tl.load(U + r * D + d, dm, 0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(u * u, 0) / D + EPS)
        tl.store(InvRms + r, inv)
        mx = tl.load(Mix + r).to(tl.float32)
        m = 2.0 * tl.sigmoid(2.0 * mx) - 1.0
        a0 = 1.0 - tl.load(C + r * 4 + 0).to(tl.float32)
        a1 = 1.0 - tl.load(C + r * 4 + 1).to(tl.float32)
        a2 = 1.0 - tl.load(C + r * 4 + 2).to(tl.float32)
        a3 = 1.0 - tl.load(C + r * 4 + 3).to(tl.float32)
        g = m * (1.0 - (a0 * a1) * (a2 * a3))
        tl.store(Y + r * D + d, (g * inv) * u, dm)

    @triton.jit
    def _pkm_gate_norm_bwd(U, Mix, C, InvRms, DY, DU, DMix, DC, D: tl.constexpr, V: tl.constexpr):
        r = tl.program_id(0)
        d = tl.arange(0, V)
        dm = d < D
        u = tl.load(U + r * D + d, dm, 0.0).to(tl.float32)
        dy = tl.load(DY + r * D + d, dm, 0.0).to(tl.float32)
        inv = tl.load(InvRms + r)
        uhat = u * inv
        dot = tl.sum(dy * uhat, 0)
        mx = tl.load(Mix + r).to(tl.float32)
        m = 2.0 * tl.sigmoid(2.0 * mx) - 1.0
        a0 = 1.0 - tl.load(C + r * 4 + 0).to(tl.float32)
        a1 = 1.0 - tl.load(C + r * 4 + 1).to(tl.float32)
        a2 = 1.0 - tl.load(C + r * 4 + 2).to(tl.float32)
        a3 = 1.0 - tl.load(C + r * 4 + 3).to(tl.float32)
        a01 = a0 * a1
        a23 = a2 * a3
        conf = 1.0 - a01 * a23
        g = m * conf
        tl.store(DMix + r, dot * conf * (1.0 - m * m))
        gm = dot * m
        tl.store(DC + r * 4 + 0, gm * (a1 * a23))
        tl.store(DC + r * 4 + 1, gm * (a0 * a23))
        tl.store(DC + r * 4 + 2, gm * (a01 * a3))
        tl.store(DC + r * 4 + 3, gm * (a01 * a2))
        tl.store(DU + r * D + d, (g * inv) * (dy - uhat * (dot / D)), dm)

    @triton.jit
    def _trigram_lookup_fwd(X, S, Doc, G, I, Y, T: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
                            W: tl.constexpr, BW: tl.constexpr, USE_DOC: tl.constexpr):
        n = tl.program_id(0)
        t = n % T
        b_off = n - t
        off = tl.arange(0, BW)
        j = t - 1 - off
        d = tl.arange(0, BD)
        dm = d < D
        ok = (j >= 2) & (off < W)
        t_valid = t >= 2
        if USE_DOC:
            doc_t = tl.load(Doc + n)
            t_valid = t_valid & (tl.load(Doc + n - 2, t >= 2, -2) == doc_t)
            ok = ok & t_valid
            ok = ok & (tl.load(Doc + b_off + j - 2, ok, -1) == doc_t)
            ok = ok & (tl.load(Doc + b_off + j, ok, -1) == doc_t)
        else:
            ok = ok & t_valid
        for a in tl.static_range(3):
            ok = ok & (tl.load(S + b_off + j - a, ok, 0) == tl.load(S + n - a, t_valid, 0))
        win = tl.max(tl.where(ok, j + 1, -1), 0)
        bad = tl.zeros((BD,), dtype=tl.int32)
        for a in tl.static_range(3):
            v = tl.load(X + (b_off + win - 1 - a) * D + d, (win >= 0) & dm, 0.0)
            q = tl.load(X + (n - a) * D + d, (win >= 0) & dm, 0.0)
            bad = bad | (v != q).to(tl.int32)
        win = tl.where(tl.max(bad, 0) > 0, -2, win)
        tl.store(I + n, win)
        val = tl.load(X + (b_off + win) * D + d, (win >= 0) & dm, 0.0).to(tl.float32)
        tl.store(Y + n * D + d, tl.load(G + n) * val, dm)

    @triton.jit
    def _trigram_lookup_bwd(X, G, I, DY, DX, DG, T: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
        n = tl.program_id(0)
        t = n % T
        b_off = n - t
        d = tl.arange(0, BD)
        dm = d < D
        i = tl.load(I + n)
        pos = (b_off + i) * D + d
        m = (i >= 0) & dm
        g = tl.load(G + n)
        dy = tl.load(DY + n * D + d, dm, 0.0).to(tl.float32)
        val = tl.load(X + pos, m, 0.0).to(tl.float32)
        tl.atomic_add(DX + pos, g * dy, m, sem="relaxed")
        tl.store(DG + n, tl.sum(val * dy, 0))


class Conv4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        b, t, c = x.shape
        x = x.contiguous()
        w = weight.squeeze(1).contiguous()
        y = torch.empty_like(x)
        bt, bc = 32, 64
        _conv4_fwd[(b, triton.cdiv(t, bt), triton.cdiv(c, bc))](x, w, bias, y, t, c, bc, bt, num_warps=4, num_stages=2)
        ctx.save_for_backward(x, w)
        ctx.meta = (b, t, c, bt, bc)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        b, t, c, bt, bc = ctx.meta
        dy = dy.contiguous()
        nblocks = triton.cdiv(t, bt)
        dx = torch.empty_like(x)
        dw_p = torch.empty((b * nblocks, 4, c), device=x.device, dtype=torch.float32)
        db_p = torch.empty((b * nblocks, c), device=x.device, dtype=torch.float32)
        _conv4_bwd[(b, nblocks, triton.cdiv(c, bc))](x, w, dy, dx, dw_p, db_p, t, c, bc, bt, num_warps=4, num_stages=2)
        return dx, dw_p.sum(0).transpose(0, 1).unsqueeze(1).to(w.dtype), db_p.sum(0).to(w.dtype)


class WYTurboFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, gates, s, save, fast_tc):
        b, h, p, _ = s.shape
        t = z.size(1)
        z = z.contiguous()
        gates = gates.contiguous()
        n = triton.cdiv(t, 32)
        m = b * h * n
        cap = _sm_major(z.device)
        use_fp16 = cap < 8
        buf_dt = (torch.float16 if use_fp16 else torch.bfloat16) if fast_tc else torch.float32
        bv = min(32, p)
        ntiles = p // bv
        stages = 2 if cap >= 8 else 1
        q = torch.empty((m, 32, p), device=z.device, dtype=buf_dt)
        r = torch.empty((m, 64, p), device=z.device, dtype=buf_dt)
        k = torch.empty((m, 64, p), device=z.device, dtype=buf_dt)
        v = torch.empty((m, 64, p), device=z.device, dtype=buf_dt)
        a = torch.empty((m, 3, 32, 32), device=z.device, dtype=buf_dt)
        g = torch.empty((m, 3, 16, 32), device=z.device, dtype=buf_dt)
        end = torch.empty((m,), device=z.device, dtype=torch.float32)
        ctx.meta = (t, h, p, z.stride(0), z.stride(1), bv, ntiles, stages, fast_tc, use_fp16, buf_dt)
        _layout_turbo[(m,)](z, gates, q, r, k, v, end, None, None, None,
                            t, h, p, z.stride(0), z.stride(1), False, ntiles, num_warps=4, num_stages=stages)
        _prepare_turbo[(m, 3)](q, r, k, a, g, p, fast_tc, use_fp16, num_warps=4, num_stages=stages)
        out = torch.empty_like(s)
        y = torch.empty((b, t, h, p), device=z.device, dtype=buf_dt)
        hist = torch.empty((m + b * h, p, p), device=z.device, dtype=buf_dt) if save else None
        u = torch.empty((m, 64, p), device=z.device, dtype=buf_dt) if save else None
        ctx.grid = (b * h, ntiles)
        _carry_turbo[ctx.grid](q, r, k, v, end, a, g, s, out, y, u, hist, None, None,
                               t, h, n, p, bv, False, save, fast_tc, use_fp16, num_warps=4, num_stages=stages)
        if save:
            ctx.save_for_backward(z, gates, q, r, k, end, a, g, u, hist)
        return y, out

    @staticmethod
    def backward(ctx, dy, ds):
        z, gates, q, r, k, end, a, g, u, hist = ctx.saved_tensors
        t, h, p, sb, st, bv, ntiles, stages, fast_tc, use_fp16, buf_dt = ctx.meta
        n, m = triton.cdiv(t, 32), len(q)
        dy = (dy if dy.dtype == buf_dt else dy.to(buf_dt)).contiguous()
        ds0 = torch.empty_like(ds)
        dr = torch.empty_like(u)
        after = torch.empty((m, p, p), device=z.device, dtype=buf_dt)
        de = torch.empty((m, ntiles), device=z.device, dtype=torch.float32)
        _carry_turbo[ctx.grid](q, r, k, None, end, a, g, ds.contiguous(), ds0, dy, dr, hist, after, de,
                               t, h, n, p, bv, True, True, fast_tc, use_fp16, num_warps=4, num_stages=stages)
        ak = torch.empty((m, 3, 32, 32), device=z.device, dtype=buf_dt)
        aq = torch.empty((m, 3, 16, 32), device=z.device, dtype=buf_dt)
        _local_turbo[(m, 3)](u, dy, dr, ak, aq, t, h, n, p, fast_tc, use_fp16, num_warps=4, num_stages=stages)
        bd = min(32, p)
        dq, dk, drr = torch.empty_like(q), torch.empty_like(k), torch.empty_like(r)
        _grad_turbo[(m, p // bd)](q, r, k, u, dy, dr, hist, after, ak, aq, dq, dk, drr,
                                  t, h, n, p, bd, fast_tc, use_fp16, num_warps=4, num_stages=stages)
        dz, dg = torch.empty_like(z), torch.empty_like(gates)
        _layout_turbo[(m,)](z, gates, dq, drr, dk, dr, None, dz, dg, de,
                            t, h, p, sb, st, True, ntiles, num_warps=4, num_stages=stages)
        return dz, dg, ds0, None, None


def stateless_lru_plan(ids, capacity=816):
    b, e = ids.shape
    l = triton.cdiv(e // 4 + 4, 32)
    bits = torch.zeros((b, 4096, l), device=ids.device, dtype=torch.int32)
    nxt = torch.zeros((b, e), device=ids.device, dtype=torch.int32)
    prev = torch.zeros((b, e), device=ids.device, dtype=torch.int32)
    _mark[(b, triton.cdiv(e, 128))](ids, bits, e, 4096, l, num_warps=4, num_stages=1)
    _links[(b, triton.cdiv(e, 32))](ids, bits, nxt, prev, e, 4096, l, 32, num_warps=4, num_stages=1)
    miss = torch.zeros((b, e), device=ids.device, dtype=torch.bool)
    if e > 4:
        _lru_cut_kernel[(b, e - 4)](prev, nxt, miss, e, capacity, 128, num_warps=4, num_stages=1)
        _lru_apply_cut[(b, triton.cdiv(e, 128))](prev, nxt, miss, e, num_warps=4, num_stages=1)
    return prev, nxt


class RouteFastFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, proj, fast_tc):
        b, t, d = x.shape
        bt = b * t
        x2d = x.reshape(bt, d)
        w_all = torch.cat((c.flatten(0, 1), proj), 0)
        if fast_tc:
            out = F.linear(x2d, w_all.to(x2d.dtype)).contiguous()
            inv_norm = torch.linalg.vector_norm(x2d, dim=-1, dtype=torch.float32).clamp_min(1e-12).reciprocal()
        else:
            xf = x2d.float()
            out = F.linear(xf, w_all.float()).contiguous()
            inv_norm = torch.rsqrt(xf.square().sum(-1).clamp_min(1e-24))
        ids = torch.empty((b, t, 4), device=x.device, dtype=torch.int32)
        z = torch.empty((b, t, 4), device=x.device, dtype=torch.float32)
        p = torch.empty((b, t, 4), device=x.device, dtype=torch.float32)
        key = torch.empty((b, t, 32), device=x.device, dtype=torch.float32)
        norm = torch.empty((b, t, 1), device=x.device, dtype=torch.float32)
        _route_epilogue[(triton.cdiv(bt, 16),)](out, inv_norm, ids, z, p, key, norm, bt, num_warps=4, num_stages=1)
        ctx.save_for_backward(x, c, proj, ids, p, z, key, norm)
        ctx.fast_tc = fast_tc
        return ids, p, key

    @staticmethod
    def backward(ctx, di, dp, dk):
        x, c, proj, ids, p, z, key, norm = ctx.saved_tensors
        b, t, d = x.shape
        bt = b * t
        d_scores = torch.zeros((bt, 128), device=x.device, dtype=torch.float32)
        ds_sk = torch.empty((bt, 32), device=x.device, dtype=torch.float32)
        _route_bwd_prep[(triton.cdiv(bt, 16),)](ids, z, p, dp.contiguous(), key, norm, dk.contiguous(),
                                                d_scores, ds_sk, bt, num_warps=4, num_stages=1)
        w_c = c.flatten(0, 1)
        if ctx.fast_tc:
            dt = x.dtype
            g_route = d_scores.to(dt) @ w_c.to(dt)
            dx_sk = ds_sk.to(dt) @ proj.to(dt)
        else:
            g_route = d_scores @ w_c.float()
            dx_sk = ds_sk @ proj.float()
        dx = torch.empty_like(x)
        _route_bwd_proj[(bt,)](x.contiguous(), g_route.contiguous(), dx_sk.contiguous(), dx,
                               bt, d, triton.next_power_of_2(d), num_warps=4, num_stages=1)
        return dx, None, None, None


class FusedPKMScanReadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, keys, q, beta, prev, nxt, use_fp16):
        b, t, d = x.shape
        e = prev.size(1)
        p_dt = torch.float16 if use_fp16 else torch.float32
        prior_k = torch.empty((b, e, 32), device=x.device, dtype=p_dt)
        c = torch.empty((b, t, 4), device=x.device, dtype=torch.float32)
        dot = torch.empty_like(c)
        norm = torch.empty_like(c)
        _sketch_scan_fwd[(b, triton.cdiv(e, 8))](beta, keys, prev, nxt, prior_k, c, dot, norm, e, use_fp16, num_warps=4, num_stages=1)
        v = min(128, triton.next_power_of_2(d))
        nt = triton.cdiv(d, v)
        prior_m = torch.empty((b, e, d), device=x.device, dtype=p_dt)
        y = torch.zeros((b, t, d), device=x.device, dtype=torch.float32)
        _val_scan_read_fwd[(b, triton.cdiv(e, 8), nt)](beta, x, q, c, prev, nxt, prior_m, y, t, e, d, v, use_fp16, num_warps=4, num_stages=1)
        ctx.save_for_backward(x, keys, q, c, beta, prev, nxt, prior_m, prior_k, dot, norm)
        ctx.meta = (b, t, d, e, v, nt, use_fp16)
        return y, c

    @staticmethod
    def backward(ctx, dy, dc):
        x, keys, q, c, beta, prev, nxt, prior_m, prior_k, dot, norm = ctx.saved_tensors
        b, t, d, e, v, nt, use_fp16 = ctx.meta
        dx = torch.zeros((b, t, d), device=x.device, dtype=torch.float32)
        db_m = torch.empty((b, e, nt), device=x.device, dtype=torch.float32)
        dw_p = torch.empty((b, t, 4, nt), device=x.device, dtype=torch.float32)
        _val_scan_bwd[(b, triton.cdiv(e, 8), nt)](beta, x, q, c, dy.contiguous(), prior_m, nxt, prev, dx, db_m, dw_p,
                                                  t, e, d, v, nt, use_fp16, num_warps=4, num_stages=1)
        dw = dw_p.sum(-1)
        dq = dw * c
        dk_w = torch.zeros_like(keys)
        dk_r = torch.zeros((b, t, 32), device=x.device, dtype=torch.float32)
        db_k = torch.empty((b, e), device=x.device, dtype=torch.float32)
        _sketch_scan_bwd[(b, triton.cdiv(e, 8))](beta, keys, q, dc.contiguous(), dw, dot, norm, prior_k, nxt, prev,
                                                 dk_w, dk_r, db_k, e, use_fp16, num_warps=4, num_stages=1)
        dk_w[:, 1:] += dk_r
        return dx.to(x.dtype), dk_w, dq, db_m.sum(-1) + db_k, None, None, None


class PKMGateNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, mix, c):
        b, t, d = u.shape
        bt = b * t
        u_c, mix_c, c_c = u.contiguous(), mix.contiguous(), c.contiguous()
        y = torch.empty_like(u_c)
        inv = torch.empty((bt,), device=u.device, dtype=torch.float32)
        v = triton.next_power_of_2(d)
        _pkm_gate_norm_fwd[(bt,)](u_c, mix_c, c_c, y, inv, d, v, 0.125 ** 2, num_warps=4, num_stages=1)
        ctx.save_for_backward(u_c, mix_c, c_c, inv)
        ctx.meta = (bt, d, v)
        return y

    @staticmethod
    def backward(ctx, dy):
        u_c, mix_c, c_c, inv = ctx.saved_tensors
        bt, d, v = ctx.meta
        du, dmix, dc = torch.empty_like(u_c), torch.empty_like(mix_c), torch.empty_like(c_c)
        _pkm_gate_norm_bwd[(bt,)](u_c, mix_c, c_c, inv, dy.contiguous(), du, dmix, dc, d, v, num_warps=4, num_stages=1)
        return du, dmix, dc


class AxisWriteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, f, u, s):
        n, t, d = f.shape
        y = torch.empty_like(f)
        _scan_write[(n, d // 16)](f, u.contiguous(), s, y, t, d, False, num_warps=4)
        ctx.save_for_backward(f, s, y)
        return y

    @staticmethod
    def backward(ctx, dy):
        f, s, y = ctx.saved_tensors
        n, t, d = f.shape
        du = torch.empty_like(f)
        _scan_write[(n, d // 16)](f, dy.contiguous(), s, du, t, d, True, num_warps=4)
        return du * torch.cat((s, y[:, :-1]), 1), du, du[:, :1] * f[:, :1]


def axis_write(b: torch.Tensor, v: torch.Tensor, s: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    f = 1.0 - 2.0 * (5.0 * b.float()).sigmoid()
    u = (1.0 - f.abs()) * v.float()
    if use_triton and accelerated(f) and f.size(1) > 1:
        return AxisWriteFn.apply(f.contiguous(), u, s.contiguous())
    cur = s.float()
    out = []
    for a, w in zip(f.split(1, 1), u.split(1, 1)):
        cur = a * cur + w
        out.append(cur)
    return torch.cat(out, 1)


def trigram_signature(x: torch.Tensor) -> torch.Tensor:
    dt = torch.float16 if x.dtype == torch.float16 else torch.bfloat16
    return x[..., :4].to(dt).contiguous().view(torch.long).squeeze(-1)


class TrigramLookupFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, doc, window):
        b, t, d = x.shape
        bd = triton.next_power_of_2(d)
        bw = triton.next_power_of_2(window)
        sig = trigram_signature(x)
        use_doc = doc is not None
        doc_c = doc.to(torch.int32).contiguous() if use_doc else torch.empty((1,), device=x.device, dtype=torch.int32)
        ids = torch.empty((b, t), device=x.device, dtype=torch.int32)
        y = torch.empty_like(x, dtype=torch.float32)
        _trigram_lookup_fwd[(b * t,)](
            x, sig, doc_c, g, ids, y, t, d, bd, window, bw, use_doc, num_warps=4
        )
        ctx.save_for_backward(x, g, ids)
        ctx.bd = bd
        return y

    @staticmethod
    def backward(ctx, dy):
        x, g, ids = ctx.saved_tensors
        b, t, d = x.shape
        dx = torch.zeros_like(x, dtype=torch.float32)
        dg = torch.empty_like(g)
        _trigram_lookup_bwd[(b * t,)](x, g, ids, dy.contiguous(), dx, dg, t, d, ctx.bd, num_warps=4)
        return dx.to(x.dtype), dg, None, None


def torch_trigram_read(x: torch.Tensor, g: torch.Tensor, doc: torch.Tensor | None, window: int) -> torch.Tensor:
    b, t, d = x.shape
    sig = trigram_signature(x)
    idx_out = torch.full((b, t), -1, device=x.device, dtype=torch.long)
    for pos in range(3, t):
        lo = max(2, pos - window)
        js = torch.arange(lo, pos, device=x.device)
        ok = (
            (sig[:, js] == sig[:, pos : pos + 1])
            & (sig[:, js - 1] == sig[:, pos - 1 : pos])
            & (sig[:, js - 2] == sig[:, pos - 2 : pos - 1])
        )
        if doc is not None:
            doc_t = doc[:, pos : pos + 1]
            t_same = doc[:, pos - 2 : pos - 1] == doc_t
            ok = ok & t_same & (doc[:, js - 2] == doc_t) & (doc[:, js] == doc_t)
        cand = torch.where(ok, js[None, :], torch.full_like(ok, -1, dtype=torch.long)).max(dim=1).values
        valid = cand >= 0
        if valid.any():
            bi = torch.arange(b, device=x.device)[valid]
            c = cand[valid]
            exact = (
                (x[bi, c] == x[bi, pos]).all(-1)
                & (x[bi, c - 1] == x[bi, pos - 1]).all(-1)
                & (x[bi, c - 2] == x[bi, pos - 2]).all(-1)
            )
            idx_out[bi, pos] = torch.where(exact, c + 1, torch.full_like(c, -2))
    hit = idx_out >= 0
    gather_idx = idx_out.clamp_min(0).unsqueeze(-1).expand(-1, -1, d)
    val = x.gather(1, gather_idx).float()
    return torch.where(hit.unsqueeze(-1), g.unsqueeze(-1) * val, torch.zeros_like(val))


def trigram_read(
    x: torch.Tensor, g: torch.Tensor, doc: torch.Tensor | None, window: int, use_triton: bool = True
) -> torch.Tensor:
    if use_triton and accelerated(x) and x.size(1) > 1:
        return TrigramLookupFn.apply(x.contiguous(), g.contiguous(), doc, window)
    return torch_trigram_read(x, g, doc, window)
