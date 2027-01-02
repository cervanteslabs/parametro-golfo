"""Ajuste exploratorio de módulos a posteriori sobre una caché de cache_cal.py (E3 ck_050, filas de entreno limpias).

Divide por filas en orden: el primer 80 % ajusta y el último 20 % valida. Mide BPB por lengua, ponderado
0,4 ES + 0,2 CA + 0,2 GL + 0,2 EU, sin objetivos EOS. No usa nada del examen.

Módulos:
- OGRD-lite: la masa de la memoria de frases se reparte ∝ n_v·core_v^γ_L en vez de ∝ n_v, con opción nula y
  desplazamiento de la compuerta por cubo de longitud de coincidencia. Renormalización exacta con Zc.
- CR: refinador de la cohorte de las 64 mejores candidatas finales; conserva su masa total (la del resto no cambia).
"""
import argparse, glob, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DROP = {"p": 0.0, "on": False}   # dropout del refinador: solo activo dentro del bucle de ajuste
WD = {"wd": 0.0}                 # weight decay (AdamW) del refinador
GEN = {"on": False}              # solo rasgos genéricos (prueba de lo que valdría el CR sobre otra tubería)
COS = {"on": False, "min": 0.1}  # lr con descenso coseno hasta min·lr a lo largo de todo el ajuste

LANGS = ("es", "ca", "gl", "eu")
LW = (0.4, 0.2, 0.2, 0.2)
PEN = 7.0
EDGES = (0, 5, 7, 9, 12, 16, 24, 1000)        # cubos de longitud de la coincidencia más larga
NB = len(EDGES) - 1


def gpt2_u2b():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def tokens_info(tok_path):
    q = json.loads(Path(tok_path).read_text(encoding="utf-8"))
    u2b = gpt2_u2b()
    V = len(q["model"]["vocab"])
    nb = np.zeros(V, np.int64)
    bt = [b""] * V
    for sym, idx in q["model"]["vocab"].items():
        if idx >= 2:
            b = bytes(u2b[c] for c in sym)
            nb[idx] = len(b)
            bt[idx] = b
    canon = {}
    cid = np.zeros(V, np.int64)
    for i, b in enumerate(bt):
        k = b.decode("utf-8", errors="ignore").strip().lower() if b else f"<{i}>"
        cid[i] = canon.setdefault(k or f"<{i}>", len(canon))
    return nb, bt, cid


def prefix_matrix(bt, dev):
    """P[a, b] = True si los bytes de a son prefijo propio de los de b."""
    V = len(bt)
    by_first = {}
    for i, b in enumerate(bt):
        if b:
            by_first.setdefault(b[:1], []).append(i)
    P = torch.zeros(V, V, dtype=torch.bool)
    for i, b in enumerate(bt):
        if not b:
            continue
        for j in by_first.get(b[:1], ()):
            bj = bt[j]
            if len(bj) > len(b) and bj.startswith(b):
                P[i, j] = True
    return P.to(dev)


def doc_feats(ids, topf, chunk=125):
    """Memoria del documento para las 64 candidatas de cada posición (misma función en el modelo).

    ids [T] tokens de la ventana; topf [T, 64] candidatas para el token siguiente a cada posición t.
    Documento = tramo entre EOS (id 1), como en feature_pack. Devuelve [T, 64, 4]:
      log1p(veces que la candidata sale en el documento hasta t) / 3
      exp(-(t - última aparición) / 50), 0 si no ha salido
      log1p(veces que una aparición anterior del token actual va seguida de la candidata) / 2      (bigrama)
      log1p(lo mismo con los dos últimos tokens) / 2                                                (trigrama)
    """
    T = ids.numel()
    dev = ids.device
    d = (ids == 1).int().cumsum(0)
    s = torch.arange(T, device=dev)
    nxt = torch.cat([ids[1:], ids.new_full((1,), -1)])
    prv = torch.cat([ids.new_full((1,), -2), ids[:-1]])
    out = torch.zeros(T, topf.size(1), 4, device=dev)
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        t = s[a:b]
        same = d[a:b, None] == d[None, :]
        cand = topf[a:b, :, None]
        occ = (ids[None, None, :] == cand) & (same & (s[None, :] <= t[:, None]))[:, None, :]
        n1 = occ.sum(-1).float()
        last = torch.where(occ, s[None, None, :], torch.full_like(s, -1)[None, None, :]).amax(-1)
        rec = torch.where(last >= 0, torch.exp(-(t[:, None] - last).float() / 50), torch.zeros_like(n1))
        a2 = (ids[None, :] == ids[a:b, None]) & same & (s[None, :] < t[:, None])
        hit = nxt[None, None, :] == cand
        n2 = (hit & a2[:, None, :]).sum(-1).float()
        a3 = a2 & (prv[None, :] == prv[a:b, None]) & (s[None, :] >= 1) & (t[:, None] >= 1)
        n3 = (hit & a3[:, None, :]).sum(-1).float()
        out[a:b] = torch.stack([torch.log1p(n1) / 3, rec, torch.log1p(n2) / 2, torch.log1p(n3) / 2], -1)
    return out


def add_doc(d, filas_npz, dev):
    """Añade d["doc"] [R, 1000, 64, 4] (fp16) a partir de los tokens de las filas de la caché."""
    z = np.load(filas_npz)
    first, toks = int(z["primera"]), z["tokens"]
    R = d["y"].shape[0]
    out = np.zeros((R, 1000, 64, 4), np.float16)
    for r in range(R):
        row = int(d["row"][r, 0])
        x = torch.from_numpy(toks[row - first].astype(np.int64)).to(dev)
        assert (x[1:1001].cpu().numpy() == d["y"][r].astype(np.int64)).all(), row
        out[r] = doc_feats(x[:1000], torch.from_numpy(d["topf"][r].astype(np.int64)).to(dev)).half().cpu().numpy()
    d["doc"] = out


def load(dirp, keys):
    files = sorted(glob.glob(str(Path(dirp) / "bloque_*.npz")))
    out = {k: [] for k in keys}
    for f in files:
        z = np.load(f)
        for k in keys:
            out[k].append(z[k])
    return {k: np.concatenate(v) for k, v in out.items()}, len(files)


POR_POSICION = ("y", "lpy", "gi", "u32", "c32", "uc", "adm32", "admy", "topf", "tlf", "doc", "xf", "seenf", "admf",
                "lang", "pos", "bytes", "wpos", "bucket", "completo", "fr_feats", "iy", "l0")


class Lote:
    """Minilote en la GPU de un Datos guardado en la CPU (mismos nombres de campo, ya indexados)."""
    def __init__(self, D, idx):
        for k in POR_POSICION:
            v = getattr(D, k, None)
            self.__dict__[k] = None if v is None else v[idx].to(D.dev, non_blocking=True)
        self.tbytes = D.tbytes
        self.N = idx.numel()
        self.dev = D.dev
        self.en_cpu = False


class Datos:
    def __init__(self, d, rows, nb, dev, en_cpu=False):
        # rows: (inicio, fin) o un array de índices de fila. Con en_cpu los campos por posición se quedan en la RAM
        # y cada minilote se copia a la GPU (para cachés que no caben en la VRAM).
        sl = rows if isinstance(rows, np.ndarray) else slice(rows[0], rows[1])
        self.dev, self.en_cpu = dev, en_cpu
        sd = "cpu" if en_cpu else dev
        y = d["y"][sl].astype(np.int64)
        keep = (y != 1).reshape(-1)
        def f(k, dt=None):
            a = d[k][sl]
            a = a.reshape((-1,) + a.shape[2:])[keep]
            t = torch.from_numpy(np.ascontiguousarray(a))
            t = t.to(sd) if dt is None else t.to(sd, dt)
            return t
        self.y = f("y", torch.long)
        self.lpy = f("lpy", torch.float32)
        self.gi = f("gi", torch.float32)
        self.u32 = f("u32", torch.int32 if en_cpu else torch.long)
        self.c32 = f("c32", torch.float32)
        self.uc = f("uc", torch.float16 if en_cpu else torch.float32)
        self.adm32 = f("adm32", torch.float16 if en_cpu else torch.float32)
        self.admy = f("admy", torch.float32)
        self.topf = f("topf", torch.int32 if en_cpu else torch.long)
        self.tlf = f("tlf")  # fp16 en cache_050, fp32 en cache_100
        self.doc = f("doc") if "doc" in d else None
        self.xf = f("xf", torch.float16) if "xf" in d else None   # estado final de la red (fp16 en la caché)
        self.seenf = f("seenf", torch.float16)
        self.admf = f("admf", torch.float16)
        self.lang = f("lang", torch.long)
        self.pos = f("pos", torch.float32)
        self.bytes = torch.from_numpy(nb).to(sd)[self.y].float()
        self.N = self.y.numel()
        tot = torch.zeros(4, device=sd).index_add_(0, self.lang, self.bytes)
        self.wpos = torch.tensor(LW, device=sd)[self.lang] / tot[self.lang] / math.log(2)   # nats → BPB ponderado
        L = self.gi[:, 6]
        self.bucket = torch.bucketize(L, torch.tensor(EDGES[1:-1], device=sd, dtype=torch.float32), right=True)
        self.completo = (self.c32.sum(-1) - self.gi[:, 5]).abs() < 0.5
        self.tbytes = torch.from_numpy(nb).to(dev).float()
        # Rasgos de las continuaciones de frase (Astra, ronda 12): cuota de la mayoritaria, entropía y margen 1.º–2.º
        tot = self.c32.sum(-1, keepdim=True).clamp_min(1)
        sh = self.c32 / tot
        top2 = sh.topk(2, -1).values
        self.fr_feats = torch.stack([top2[:, 0], top2[:, 0] - top2[:, 1],
                                     -(sh * sh.clamp_min(1e-9).log()).sum(-1)], -1)
        # Posición de y en la cohorte (o −1)
        hit = self.topf == self.y[:, None]
        self.iy = torch.where(hit.any(1), hit.float().argmax(1), torch.full_like(self.y, -1))

    def lote(self, idx):
        return Lote(self, idx)

    def bpb(self, lp):
        out = {}
        tot = 0.0
        lp = lp.to(self.lang.device)
        for li, k in enumerate(LANGS):
            s = self.lang == li
            v = float((-lp[s]).sum() / self.bytes[s].sum() / math.log(2))
            out[k] = v
            tot += LW[li] * v
        out["ponderado"] = tot
        return out


class OGRD(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(NB))
        self.nul = nn.Parameter(torch.full((NB,), -8.0))
        self.beta = nn.Parameter(torch.zeros(NB))

    def mezcla(self, D, idx):
        """Devuelve w_eff [n], freq' [n,32] y Z [n] para las posiciones idx."""
        w = D.gi[idx, 4]
        b = D.bucket[idx]
        c = D.c32[idx]
        valid = c > 0
        logit = torch.where(valid, c.clamp_min(1e-9).log() + self.gamma[b][:, None] * D.uc[idx], torch.full_like(c, -1e30))
        fr = torch.softmax(logit, -1) * valid
        has = (w > 0) & valid.any(1)
        wl = torch.logit(w.clamp(1e-6, 1 - 1e-6)) + self.beta[b]
        w2 = torch.where(has, torch.sigmoid(wl), torch.zeros_like(w))
        w_eff = w2 * (1 - torch.sigmoid(self.nul[b]))
        Z = (1 - w_eff) * D.gi[idx, 7] + w_eff * (fr * torch.exp(-PEN * D.adm32[idx])).sum(-1)
        return w_eff, fr, Z

    def lp_y(self, D, idx):
        w_eff, fr, Z = self.mezcla(D, idx)
        core_y = D.lpy[idx, 4].exp()
        fy = (fr * (D.u32[idx] == D.y[idx][:, None])).sum(-1)
        q = (1 - w_eff) * core_y + w_eff * fy
        new = q.clamp_min(1e-38).log() - PEN * D.admy[idx] - Z.log()
        # La caché guarda solo las 32 continuaciones más frecuentes: donde se recortó, se deja la salida original.
        return torch.where(D.completo[idx], new, D.lpy[idx, 0])

    def lp_cohorte(self, D, idx):
        w_eff, fr, Z = self.mezcla(D, idx)
        t = D.topf[idx]
        core = D.tlf[idx, :, 4].float().exp()
        m = (t[:, :, None] == D.u32[idx][:, None, :]).float()          # [n,64,32]
        ft = (m * fr[:, None, :]).sum(-1)
        q = (1 - w_eff[:, None]) * core + w_eff[:, None] * ft
        new = q.clamp_min(1e-38).log() - PEN * D.admf[idx].float() - Z.log()[:, None]
        return torch.where(D.completo[idx][:, None], new, D.tlf[idx, :, 0].float())


def _rms(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


NDESAC = 13


def desacuerdo(src):
    """Rasgos de desacuerdo entre fuentes por posición (Astra, ronda 16), renormalizando cada fuente en la cohorte.
    src [n,64,5] log-probs (final, compuerta, n-gramas, red, núcleo). Devuelve [n,13]: 5 entropías, 4 acuerdos del
    1.º con la final y 4 log1p(KL(final || fuente))."""
    lp = torch.log_softmax(src.clamp_min(-30), 1)
    p = lp.exp()
    H = -(p * lp).sum(1)                                              # [n,5]
    am = lp.argmax(1)                                                 # [n,5]
    acu = (am[:, 1:] == am[:, :1]).float()                            # [n,4]
    kl = (p[..., :1] * (lp[..., :1] - lp[..., 1:])).sum(1).clamp_min(0)   # [n,4]
    return torch.cat([H / 4, acu, torch.log1p(kl)], -1)


class CR(nn.Module):
    def __init__(self, extra_rel=True, h=64, usa_lengua=False, doc=False, film=False, emb=False, desac=False, esp=0,
                 att=False):
        super().__init__()
        self.rank = nn.Embedding(64, 8)
        self.extra_rel = extra_rel
        # En el examen el modelo no sabe la lengua del documento: por defecto no se usa (la 1.ª prueba sí la usaba).
        self.usa_lengua = usa_lengua
        self.doc = doc
        self.con_film, self.con_emb = film, emb
        self.con_desac, self.esp = desac, esp
        nin = (5 + 8 + 4 + (4 if extra_rel else 0) + 10 + (4 if usa_lengua else 0) + 1 + 2 + 3 + (4 if doc else 0)
               + (16 if emb else 0) + (NDESAC if desac else 0))
        self.nin, self.h = nin, h
        self.mlp = nn.Sequential(nn.Linear(nin, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, max(1, esp)))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        if esp:
            # Especialistas: la última capa da esp correcciones por candidata y una compuerta causal por posición
            # (rasgos de posición + desacuerdo entre fuentes) las mezcla. La compuerta empieza con pesos pequeños
            # aleatorios (rompe la simetría) y, con cabezas iguales, la salida inicial es la del refinador de partida.
            self.gate = nn.Sequential(nn.Linear(14 + NDESAC, 32), nn.SiLU(), nn.Linear(32, esp))
            nn.init.normal_(self.gate[-1].weight, std=1e-2)
            nn.init.zeros_(self.gate[-1].bias)
        self.con_att = att
        if att:
            # Atención competitiva entre las 64 candidatas (idea de EG-CLR, #302), 4 cabezas, con sesgo por relaciones
            # léxicas (misma forma canónica, prefijo en bytes en los dos sentidos) y por la log-prob de la otra
            # candidata. La salida entra en la 1.ª capa oculta con proyección a cero: arranca siendo la identidad.
            self.nh = 4
            self.qkv = nn.Linear(h, 3 * h)
            self.rel = nn.Parameter(torch.zeros(4, self.nh))
            self.ao = nn.Linear(h, h)
            nn.init.zeros_(self.ao.weight)
            nn.init.zeros_(self.ao.bias)
        if film:
            # FiLM desde el estado final de la red sobre la 1.ª capa oculta; a cero, empieza siendo la identidad.
            self.film = nn.Linear(512, 2 * h)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        if emb:
            # Geometría congelada del vocabulario (cabeza + embeddings de entrada) proyectada a 16; la proyección
            # empieza aleatoria y sus columnas receptoras en la 1.ª capa, a cero (Astra, ronda 14).
            self.eproj = nn.Linear(1024, 16, bias=False)
            self.G = None

    def vocab16(self):
        return _rms(self.eproj(self.G))

    def forward(self, D, idx, l_in, P, cid):
        """l_in: log-probs de la cohorte [n,64] (las finales, o las de OGRD). Devuelve las nuevas."""
        n = idx.numel()
        t = D.topf[idx].long()
        src = D.tlf[idx].float()                                       # [n,64,5]
        src = torch.cat([l_in[..., None], src[..., 1:]], -1)
        r = self.rank.weight[None].expand(n, -1, -1)
        u = D.u32[idx].long()
        m = (t[:, :, None] == u[:, None, :])
        cnt = (m.float() * D.c32[idx][:, None, :]).sum(-1)
        tot = D.c32[idx].sum(-1, keepdim=True).clamp_min(1)
        if GEN["on"]:
            # Solo rasgos genéricos (calculables sobre cualquier tubería, p. ej. picaro-v7): sin conteos de frases
            # ni rasgos internos de nuestra compuerta; se quedan H_final y la posición.
            cnt = torch.zeros_like(cnt)
        lin0 = l_in.logsumexp(-1, keepdim=True)
        feats = [src.clamp_min(-30) / 10, r,
                 D.seenf[idx].float()[..., None], D.admf[idx].float()[..., None],
                 torch.log1p(cnt)[..., None] / 3, (cnt / tot)[..., None],
                 ((l_in - lin0).clamp_min(-30) / 10)[..., None], (D.tbytes[t] / 8)[..., None]]
        if self.extra_rel:
            p = l_in.exp()
            same = (cid[t][:, :, None] == cid[t][:, None, :]).float()
            eye = torch.eye(64, device=t.device)[None]
            g_same = ((same - eye).clamp_min(0) * p[:, None, :]).sum(-1)
            pre = P[t[:, :, None], t[:, None, :]].float()             # i prefijo de k
            g_pref_of = (pre * p[:, None, :]).amax(-1)                # mayor p de una candidata que me extiende
            g_has_pref = (pre.transpose(1, 2) * p[:, None, :]).amax(-1)   # mayor p de un prefijo mío
            feats += [torch.log1p(g_same * 50)[..., None], g_pref_of[..., None] * 3, g_has_pref[..., None] * 3,
                      (g_same > 0).float()[..., None]]
        gi = D.gi[idx]
        pf = torch.stack([gi[:, 0] * 5, gi[:, 1], gi[:, 2] / 4, gi[:, 3] / 4, gi[:, 4], torch.log1p(gi[:, 5]) / 3,
                          gi[:, 6] / 16, torch.log(gi[:, 7].clamp_min(1e-9)), gi[:, 8] / 5, gi[:, 9] / 5], -1)
        extra = [F.one_hot(D.lang[idx], 4).float()] if self.usa_lengua else []
        frf = D.fr_feats[idx]
        if GEN["on"]:
            pf = torch.cat([torch.zeros_like(pf[:, :9]), pf[:, 9:]], -1)
            frf = torch.zeros_like(frf)
        pf = torch.cat([pf] + extra + [(D.pos[idx] / 1000)[:, None], frf], -1)
        feats.append(pf[:, None, :].expand(-1, 64, -1))
        if self.doc:
            feats.append(D.doc[idx].float())
        if self.con_emb:
            feats.append(self.vocab16()[t])
        dz = desacuerdo(src) if (self.con_desac or self.esp) else None
        if self.con_desac:
            feats.append(dz[:, None, :].expand(-1, 64, -1))   # al final: las columnas nuevas del init van a cero
        x = torch.cat(feats, -1)
        hdn = self.mlp[1](self.mlp[0](x))
        if self.con_film:
            sc, sh = self.film(_rms(D.xf[idx].float())).chunk(2, -1)
            hdn = hdn * (1 + 0.5 * torch.tanh(sc))[:, None, :] + sh[:, None, :]
        if self.con_att:
            dh = self.h // self.nh
            q, k, v = self.qkv(hdn).view(n, 64, 3, self.nh, dh).unbind(2)             # [n,64,nh,dh]
            s = torch.einsum("nihd,njhd->nhij", q, k) / math.sqrt(dh)
            lj = ((l_in - lin0).clamp_min(-30) / 10)[:, None, :].expand(-1, 64, -1)
            R = torch.stack([same, pre, pre.transpose(1, 2), lj], -1)                  # [n,64,64,4]
            s = s + torch.einsum("nijr,rh->nhij", R, self.rel)
            o = torch.einsum("nhij,njhd->nihd", torch.softmax(s, -1), v).reshape(n, 64, self.h)
            hdn = hdn + self.ao(o)
        if DROP["on"] and DROP["p"]:
            hdn = F.dropout(hdn, DROP["p"], True)
        h2 = self.mlp[3](self.mlp[2](hdn))
        if DROP["on"] and DROP["p"]:
            h2 = F.dropout(h2, DROP["p"], True)
        d = self.mlp[4](h2)
        if self.esp:
            pi = torch.softmax(self.gate(torch.cat([pf, dz], -1)), -1)    # [n,esp]
            d = (d * pi[:, None, :]).sum(-1)
        else:
            d = d.squeeze(-1)
        lin = l_in.logsumexp(-1, keepdim=True)
        unew = l_in + d
        return unew - unew.logsumexp(-1, keepdim=True) + lin


def lp_final(D, idx, ogrd=None, cr=None, P=None, cid=None):
    if ogrd is None and cr is None:
        return D.lpy[idx, 0]
    lpy = ogrd.lp_y(D, idx) if ogrd is not None else D.lpy[idx, 0]
    if cr is None:
        return lpy
    if ogrd is not None:
        l_in = ogrd.lp_cohorte(D, idx)
    elif getattr(D, "l0", None) is not None:
        l_in = D.l0[idx]                      # salida de un CR congelado (CR residual, --base-cr)
    else:
        l_in = D.tlf[idx, :, 0].float()
    lnew = cr(D, idx, l_in, P, cid)
    iy = D.iy[idx]
    inside = iy >= 0
    got = lnew.gather(1, iy.clamp_min(0)[:, None]).squeeze(1)
    return torch.where(inside, got, lpy)


EVAL_BS = {"bs": 32768}   # con --att baja a 2048 (los tensores de atención son [n,4,64,64])


def evalua(D, fn, bs=None):
    bs = bs or EVAL_BS["bs"]
    out = torch.empty(D.N, device=D.y.device)
    with torch.no_grad():
        for s in range(0, D.N, bs):
            idx = torch.arange(s, min(s + bs, D.N), device=D.y.device)
            out[idx] = fn(idx)
    return D.bpb(out)


def evalua2(D, fn, bs=None):
    """Como evalua, pero fn(i, D): sirve también para un Datos guardado en la CPU (minilotes copiados a la GPU)."""
    bs = bs or EVAL_BS["bs"]
    out = torch.empty(D.N, device=D.dev)
    with torch.no_grad():
        for s in range(0, D.N, bs):
            e = min(s + bs, D.N)
            if getattr(D, "en_cpu", False):
                out[s:e] = fn(torch.arange(e - s, device=D.dev), D.lote(torch.arange(s, e)))
            else:
                idx = torch.arange(s, e, device=D.dev)
                out[idx] = fn(idx, D)
    return D.bpb(out)


def aplica_cr(D, cr1, P, cid, bs=None):
    """Base de un CR residual: guarda en D.l0 (fp32) la cohorte que da un CR congelado y pone su log-prob de y en
    D.lpy[:, 0]. El CR nuevo parte de ahí; el resto de fuentes y rasgos no cambia."""
    bs = bs or EVAL_BS["bs"]
    D.l0 = torch.empty(D.N, 64, dtype=torch.float32, device=D.lpy.device)
    with torch.no_grad():
        for s in range(0, D.N, bs):
            e = min(s + bs, D.N)
            if getattr(D, "en_cpu", False):
                sub, ii = D.lote(torch.arange(s, e)), torch.arange(e - s, device=D.dev)
            else:
                sub, ii = D, torch.arange(s, e, device=D.dev)
            lnew = cr1(sub, ii, sub.tlf[ii, :, 0].float(), P, cid)
            iy = sub.iy[ii]
            got = torch.where(iy >= 0, lnew.gather(1, iy.clamp_min(0)[:, None]).squeeze(1), sub.lpy[ii, 0])
            D.l0[s:e] = lnew.to(D.l0.device)
            D.lpy[s:e, 0] = got.to(D.lpy.device)


FLOPS = {"total": 0.0}
SECUENCIAL = {"si": False}  # los preajustes en cache_050 barajaron los minilotes (semilla 101); el ajuste final no


def flops_cr(cr, n_pos, entreno):
    """FLOPs del MLP del refinador sobre n_pos posiciones (64 candidatas): 2 por MAC, x3 si hay retropropagación.
    Los rasgos relacionales (64x64 comparaciones y productos) se cuentan aparte con 6 operaciones por par."""
    macs = cr.nin * cr.h + cr.h * cr.h + cr.h
    f = 2.0 * macs * 64 * n_pos + 6.0 * 64 * 64 * n_pos
    if getattr(cr, "con_film", False):
        f += 2.0 * 512 * 2 * cr.h * n_pos
    if getattr(cr, "con_emb", False):
        f += 2.0 * 16384 * 1024 * 16 * n_pos / 4096   # proyección del vocabulario una vez por minilote (bs >= 4096)
    esp = getattr(cr, "esp", 0)
    if esp or getattr(cr, "con_desac", False):
        f += 20.0 * 64 * 5 * n_pos                     # softmax, entropías y KL de las 5 fuentes en la cohorte
    if esp:
        f += 2.0 * cr.h * (esp - 1) * 64 * n_pos + 2.0 * ((14 + NDESAC) * 32 + 32 * esp) * n_pos + 4.0 * esp * 64 * n_pos
    if getattr(cr, "con_att", False):
        # qkv y salida (4 h² por candidata), productos q·k y a·v (2·64·h cada uno por candidata), sesgos y softmax
        f += (2.0 * 4 * cr.h * cr.h * 64 + 2.0 * 2 * 64 * 64 * cr.h + 20.0 * 64 * 64 * cr.nh) * n_pos
    return f * (3.0 if entreno else 1.0)


def entrena(Dtr, Dva, params, fn, epochs, lr, bs, nombre, cr=None):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=WD["wd"]) if WD["wd"] else torch.optim.Adam(params, lr=lr)
    best = (evalua2(Dva, fn)["ponderado"], None)
    if cr is not None:
        FLOPS["total"] += flops_cr(cr, Dva.N, False)
    print(f"[{nombre}] val inicial {best[0]:.6f}", flush=True)
    g = torch.Generator(device="cpu").manual_seed(101)
    paso, total = 0, epochs * ((Dtr.N + bs - 1) // bs)
    for ep in range(epochs):
        if cr is not None:
            FLOPS["total"] += flops_cr(cr, Dtr.N, True) + flops_cr(cr, Dva.N, False)
        # Orden secuencial de las posiciones (como en las filas) salvo que se pida barajar los minilotes.
        perm = (torch.arange(Dtr.N) if SECUENCIAL["si"] else torch.randperm(Dtr.N, generator=g)).to(Dtr.y.device)
        t0 = time.time()
        DROP["on"] = True
        for s in range(0, Dtr.N, bs):
            idx = perm[s:s + bs]
            if getattr(Dtr, "en_cpu", False):
                sub = Dtr.lote(idx)
                ii = torch.arange(idx.numel(), device=Dtr.dev)
                lp, w = fn(ii, sub), sub.wpos
            else:
                lp, w = fn(idx, Dtr), Dtr.wpos[idx]
            loss = -(lp * w).sum() * (Dtr.N / idx.numel())
            if COS["on"]:
                f = COS["min"] + 0.5 * (1 - COS["min"]) * (1 + math.cos(math.pi * paso / total))
                for gr in opt.param_groups:
                    gr["lr"] = lr * f
            paso += 1
            opt.zero_grad()
            loss.backward()
            opt.step()
        DROP["on"] = False
        v = evalua2(Dva, fn)
        print(f"[{nombre}] época {ep + 1}: val {v['ponderado']:.6f} {json.dumps({k: round(x, 5) for k, x in v.items()})} "
              f"({time.time() - t0:.0f} s)", flush=True)
        if v["ponderado"] < best[0]:
            best = (v["ponderado"], [p.detach().clone() for p in params])
    if best[1] is not None:
        with torch.no_grad():
            for p, b in zip(params, best[1]):
                p.copy_(b)
    return best[0]


def main_cr(a):
    """Solo el refinador (sin lengua): ajuste desde cero o desde --init, y guardado de pesos para el modelo."""
    dev = a.dev
    tok = a.tok or str(Path(a.cache) / "tokenizer.json")
    nb, bt, cid_np = tokens_info(tok)
    keys = ("y", "lpy", "gi", "u32", "c32", "uc", "adm32", "admy", "topf", "tlf", "seenf", "admf", "lang", "pos", "row")
    if a.film:
        keys = keys + ("xf",)
    d, nf = load(a.cache, keys)
    G = None
    if a.emb:
        G = torch.load(a.emb, map_location=dev)["G"].float()
        assert G.shape == (16384, 1024), G.shape
    if a.doc:
        t0 = time.time()
        add_doc(d, a.doc, dev)
        npos = d["y"].size
        FLOPS["total"] += 10 * 64 * 1000 * npos   # ~10 operaciones por (posición, candidata, posición anterior)
        print(f"memoria de documento calculada ({time.time() - t0:.0f} s)", flush=True)
    del d["row"]
    R = d["y"].shape[0]
    cut = int(round(R * a.frac))
    print(f"cache: {R} filas en {nf} bloques; ajuste 0-{cut}, validacion {cut}-{R}", flush=True)
    ini_aj = max(0, cut - a.max_ajuste) if a.max_ajuste else 0
    if a.val_filas:
        # Rangos explícitos sobre el orden de la caché (p. ej. validación fija en medio y ajuste a ambos lados).
        def rangos(s):
            return np.concatenate([np.arange(int(x), int(y)) for x, y in (p.split(":") for p in s.split(","))])
        va = rangos(a.val_filas)
        tr = rangos(a.ajuste_filas) if a.ajuste_filas else np.setdiff1d(np.arange(R), va)
        assert not np.intersect1d(va, tr).size
        if a.pliegues:
            return ensemble_pliegues(a, d, tr, va, nb, bt, cid_np, dev)
        print(f"filas explícitas: ajuste {tr.size} ({a.ajuste_filas or 'resto'}), validación {va.size} ({a.val_filas})",
              flush=True)
        Dtr = Datos(d, tr, nb, dev, en_cpu=a.en_cpu)
        Dva = Datos(d, va, nb, dev, en_cpu=a.en_cpu)
        aj_desc, va_desc = a.ajuste_filas or "resto", a.val_filas
    else:
        if ini_aj:
            print(f"curva de datos: ajuste solo con las filas {ini_aj}-{cut} ({cut - ini_aj})", flush=True)
        Dtr = Datos(d, (ini_aj, cut), nb, dev, en_cpu=a.en_cpu)
        Dva = Datos(d, (cut, R), nb, dev, en_cpu=a.en_cpu)
        aj_desc, va_desc = [ini_aj, cut], [cut, R]
    del d
    cid = torch.from_numpy(cid_np).to(dev)
    P = prefix_matrix(bt, dev)
    res = {"cache": a.cache, "filas": R, "ajuste": aj_desc, "validacion": va_desc, "posiciones_ajuste": Dtr.N,
           "posiciones_validacion": Dva.N}
    res["base"] = evalua2(Dva, lambda i, D: D.lpy[i, 0])
    print("base val", json.dumps({k: round(v, 6) for k, v in res["base"].items()}), flush=True)
    if a.base_cr:
        st = torch.load(a.base_cr, map_location=dev)
        c1 = st["config"]
        cr1 = CR(h=c1["h"], doc=bool(c1.get("doc")), film=bool(c1.get("film")), emb=bool(c1.get("emb")),
                 desac=bool(c1.get("desac")), esp=c1.get("esp") or 0, att=bool(c1.get("att"))).to(dev)
        cr1.load_state_dict(st["cr"])
        cr1.eval()
        for p in cr1.parameters():
            p.requires_grad_(False)
        for D in (Dtr, Dva):
            aplica_cr(D, cr1, P, cid)
            FLOPS["total"] += flops_cr(cr1, D.N, False)
        res["base_cr"] = a.base_cr
        res["base_original"] = res["base"]
        res["base"] = evalua2(Dva, lambda i, D: D.lpy[i, 0])
        print(f"base tras el CR congelado {a.base_cr}:", json.dumps({k: round(v, 6) for k, v in res["base"].items()}),
              f"({1000 * (res['base']['ponderado'] - res['base_original']['ponderado']):+.3f} mBPB)", flush=True)
    resultados = {}
    variantes = []
    if a.init:
        variantes.append(("transferido", a.init, 0))
        variantes.append(("afinado", a.init, a.epochs))
    if a.desde_cero or not a.init:
        variantes.append(("desde_cero", None, a.epochs))
    estados = {}
    for nombre, ini, ep in variantes:
        torch.manual_seed(101)
        cr = CR(h=a.h, doc=bool(a.doc), film=a.film, emb=bool(a.emb), desac=a.desac, esp=a.esp, att=a.att).to(dev)
        if a.emb:
            cr.G = G
        if ini:
            sd = torch.load(ini, map_location=dev)["cr"]
            w0 = sd["mlp.0.weight"]
            if w0.shape[1] < cr.nin:
                # Rasgos nuevos al final, con pesos a cero: la función de partida es la misma que la del preajuste.
                sd["mlp.0.weight"] = torch.cat([w0, torch.zeros(w0.shape[0], cr.nin - w0.shape[1], device=dev)], 1)
                print(f"init ampliado de {w0.shape[1]} a {cr.nin} entradas (nuevas a cero)", flush=True)
            if a.esp and sd["mlp.4.weight"].shape[0] == 1:
                # Cabezas especialistas = copias exactas de la cabeza de partida.
                sd["mlp.4.weight"] = sd["mlp.4.weight"].repeat(a.esp, 1)
                sd["mlp.4.bias"] = sd["mlp.4.bias"].repeat(a.esp)
                print(f"cabeza replicada en {a.esp} especialistas", flush=True)
            falta, sobra = cr.load_state_dict(sd, strict=False)
            assert not sobra and set(falta) <= {"film.weight", "film.bias", "eproj.weight", "gate.0.weight",
                                                "gate.0.bias", "gate.2.weight", "gate.2.bias", "qkv.weight",
                                                "qkv.bias", "rel", "ao.weight", "ao.bias"}, (falta, sobra)
            if falta:
                print("parámetros nuevos (no estaban en el init):", sorted(falta), flush=True)
        if ep:
            entrena(Dtr, Dva, list(cr.parameters()), lambda i, D: lp_final(D, i, None, cr, P, cid), ep, a.lr, a.bs, nombre, cr)
        r = evalua2(Dva, lambda i, D: lp_final(D, i, None, cr, P, cid))
        FLOPS["total"] += flops_cr(cr, Dva.N, False)
        resultados[nombre] = r
        estados[nombre] = {k: v.detach().cpu() for k, v in cr.state_dict().items()}
        print(f"{nombre}: ponderado {r['ponderado']:.6f} delta {1000 * (r['ponderado'] - res['base']['ponderado']):+.3f} mBPB "
              + " ".join(f"{l} {r[l]:.5f} ({1000 * (r[l] - res['base'][l]):+.2f})" for l in LANGS), flush=True)
    res["resultados"] = resultados
    mejor = min(resultados, key=lambda k: resultados[k]["ponderado"])
    res["mejor"] = mejor
    res["flops_ajuste"] = FLOPS["total"]
    res["config_cr"] = {"h": a.h, "nin": CR(h=a.h, doc=bool(a.doc), emb=bool(a.emb), desac=a.desac).nin,
                        "usa_lengua": False, "extra_rel": True, "cohorte": 64, "doc": bool(a.doc), "film": bool(a.film),
                        "emb": bool(a.emb), "desac": bool(a.desac), "esp": a.esp, "att": bool(a.att),
                        "max_ajuste": a.max_ajuste, "bs": a.bs, "lr": a.lr, "wd": a.wd, "drop": a.drop, "generico": bool(a.generico),
                        "secuencial": bool(a.secuencial), "cos": bool(a.cos), "base_cr": a.base_cr}
    print(f"mejor: {mejor}; FLOPs de esta ejecucion (MLP + rasgos): {FLOPS['total']:.3e}", flush=True)
    if a.salida:
        Path(a.salida).write_text(json.dumps(res, indent=1), encoding="utf-8")
        torch.save({"cr": estados[mejor], "todas": estados, "config": res["config_cr"]}, Path(a.salida).with_suffix(".pt"))


def ensemble_pliegues(a, d, tr, va, nb, bt, cid_np, dev):
    """Ensemble de K pliegues (como EG-CLR V2 de picaro-v8): las filas de ajuste se parten en K tramos seguidos; cada
    miembro se ajusta con K-1 y elige época con el tramo que deja fuera. En la validación se promedian las
    probabilidades de y (todos conservan la masa de la cohorte y no tocan lo de fuera, así que la media es exacta)."""
    K = a.pliegues
    cid = torch.from_numpy(cid_np).to(dev)
    P = prefix_matrix(bt, dev)
    Dva = Datos(d, va, nb, dev, en_cpu=a.en_cpu)
    res = {"cache": a.cache, "ajuste": a.ajuste_filas, "validacion": a.val_filas, "pliegues": K, "epochs": a.epochs,
           "base": evalua2(Dva, lambda i, D: D.lpy[i, 0]), "miembros": []}
    print("base val", json.dumps({k: round(v, 6) for k, v in res["base"].items()}), flush=True)
    trozos = np.array_split(tr, K)
    lps = []
    for k in range(K):
        t0 = time.time()
        fuera = trozos[k]
        dentro = np.concatenate([trozos[j] for j in range(K) if j != k])
        Dtr = Datos(d, dentro, nb, dev, en_cpu=a.en_cpu)
        Dho = Datos(d, fuera, nb, dev, en_cpu=a.en_cpu)
        torch.manual_seed(101 + k)
        cr = CR(h=a.h, doc=bool(a.doc), att=a.att).to(dev)
        fn = lambda i, D: lp_final(D, i, None, cr, P, cid)
        ho = entrena(Dtr, Dho, list(cr.parameters()), fn, a.epochs, a.lr, a.bs, f"miembro{k}", cr)
        out = torch.empty(Dva.N, device=dev)
        with torch.no_grad():
            bs = EVAL_BS["bs"]
            for s in range(0, Dva.N, bs):
                e = min(s + bs, Dva.N)
                if getattr(Dva, "en_cpu", False):
                    out[s:e] = fn(torch.arange(e - s, device=dev), Dva.lote(torch.arange(s, e)))
                else:
                    out[s:e] = fn(torch.arange(s, e, device=dev), Dva)
        FLOPS["total"] += flops_cr(cr, Dva.N, False)
        lps.append(out.cpu())
        rv = Dva.bpb(out)
        res["miembros"].append({"fuera": [int(fuera[0]), int(fuera[-1]) + 1], "val_fuera": ho, "val": rv})
        print(f"miembro {k}: val {rv['ponderado']:.6f} ({1000 * (rv['ponderado'] - res['base']['ponderado']):+.3f} mBPB)"
              f" ({time.time() - t0:.0f} s)", flush=True)
        del Dtr, Dho
        ens = Dva.bpb((torch.stack(lps).logsumexp(0) - math.log(len(lps))).to(dev))
        print(f"ensemble de {len(lps)}: val {ens['ponderado']:.6f} "
              f"({1000 * (ens['ponderado'] - res['base']['ponderado']):+.3f} mBPB)", flush=True)
    res["ensemble"] = ens
    res["media_miembros"] = float(np.mean([m["val"]["ponderado"] for m in res["miembros"]]))
    res["flops_ajuste"] = FLOPS["total"]
    print(f"ensemble {ens['ponderado']:.6f} frente a la media de los miembros {res['media_miembros']:.6f} "
          f"({1000 * (ens['ponderado'] - res['media_miembros']):+.3f} mBPB); FLOPs {FLOPS['total']:.3e}", flush=True)
    if a.salida:
        Path(a.salida).write_text(json.dumps(res, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=r"C:\llm7\golfo\paola_casa\cache_050")
    ap.add_argument("--tok", default=None)
    ap.add_argument("--frac", type=float, default=0.8)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--salida", default=None)
    ap.add_argument("--modo", default="todo", choices=("todo", "cr"))
    ap.add_argument("--init", default=None)
    ap.add_argument("--desde-cero", action="store_true")
    ap.add_argument("--h", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--doc", default=None, help="filas_XXX.npz con los tokens de las filas de la caché")
    ap.add_argument("--secuencial", action="store_true", help="minilotes en el orden de las filas, sin barajar")
    ap.add_argument("--film", action="store_true", help="FiLM desde el estado final de la red (xf de la caché)")
    ap.add_argument("--emb", default=None, help=".pt con G = [cabeza | embeddings de entrada] [16384, 1024]")
    ap.add_argument("--bs", type=int, default=16384)
    ap.add_argument("--desac", action="store_true", help="13 rasgos de desacuerdo entre fuentes (Astra, ronda 16)")
    ap.add_argument("--esp", type=int, default=0, help="n.º de especialistas con compuerta causal (0 = sin)")
    ap.add_argument("--att", action="store_true", help="atención entre candidatas con sesgo léxico (estilo EG-CLR)")
    ap.add_argument("--val-filas", default=None, help="rangos de validación en el orden de la caché, p. ej. 1120:1400")
    ap.add_argument("--ajuste-filas", default=None, help="rangos de ajuste, p. ej. 0:1120,1400:2520 (defecto: el resto)")
    ap.add_argument("--en-cpu", action="store_true", help="datos en la RAM y minilotes a la GPU (cachés grandes)")
    ap.add_argument("--wd", type=float, default=0.0, help="weight decay (AdamW) del refinador; 0 = Adam")
    ap.add_argument("--drop", type=float, default=0.0, help="dropout en las capas ocultas del refinador al ajustar")
    ap.add_argument("--generico", action="store_true",
                    help="sin conteos de frases ni rasgos internos de la compuerta (lo trasladable a picaro-v7)")
    ap.add_argument("--max-ajuste", type=int, default=0,
                    help="usa solo las últimas N filas de la parte de ajuste (curva de datos); 0 = todas")
    ap.add_argument("--cos", action="store_true", help="lr con descenso coseno hasta 0,1·lr")
    ap.add_argument("--dev", default="cuda", help="dispositivo del modo cr (cpu para pruebas de humo)")
    ap.add_argument("--pliegues", type=int, default=0, help="ensemble de K pliegues (como EG-CLR V2); 0 = sin")
    ap.add_argument("--base-cr", default=None, help=".pt de un CR congelado: el nuevo CR se ajusta sobre su salida")
    a = ap.parse_args()
    COS["on"] = a.cos
    SECUENCIAL["si"] = a.secuencial
    DROP["p"], WD["wd"], GEN["on"] = a.drop, a.wd, a.generico
    if a.att:
        EVAL_BS["bs"] = 2048
    if a.modo == "cr":
        return main_cr(a)
    dev = "cuda"
    tok = a.tok or str(Path(a.cache) / "tokenizer.json")
    nb, bt, cid_np = tokens_info(tok)
    keys = ("y", "lpy", "gi", "u32", "c32", "uc", "adm32", "admy", "topf", "tlf", "seenf", "admf", "lang", "pos")
    t0 = time.time()
    d, nf = load(a.cache, keys)
    R = d["y"].shape[0]
    cut = int(R * a.frac)
    print(f"caché: {R} filas en {nf} bloques ({time.time() - t0:.0f} s); ajuste 0–{cut}, validación {cut}–{R}", flush=True)
    Dtr = Datos(d, (0, cut), nb, dev)
    Dva = Datos(d, (cut, R), nb, dev)
    del d
    cid = torch.from_numpy(cid_np).to(dev)
    P = prefix_matrix(bt, dev)
    res = {"filas": R, "ajuste": [0, cut], "validacion": [cut, R]}

    # 0) Base y comprobación de la reconstrucción exacta de la capa de frases
    base_va = evalua(Dva, lambda i: Dva.lpy[i, 0])
    og0 = OGRD().to(dev)
    with torch.no_grad():
        og0.nul.fill_(-1e4)
        idx = torch.arange(min(Dva.N, 200000), device=dev)
        err = (og0.lp_y(Dva, idx) - Dva.lpy[idx, 0]).abs()
        errc = (og0.lp_cohorte(Dva, idx) - Dva.tlf[idx, :, 0].float()).abs()
    print("base val", json.dumps({k: round(v, 6) for k, v in base_va.items()}), flush=True)
    print(f"reconstrucción: y max {float(err.max()):.2e} p99 {float(err.quantile(.99)):.2e}; "
          f"cohorte max {float(errc.max()):.2e} p99 {float(errc.flatten()[:2000000].quantile(.99)):.2e}", flush=True)
    print(f"y dentro de la cohorte top-64: ajuste {float((Dtr.iy >= 0).float().mean()):.4f}, "
          f"validación {float((Dva.iy >= 0).float().mean()):.4f}", flush=True)
    res["base"] = base_va
    res["reconstruccion_max"] = float(err.max())

    # 1) OGRD-lite
    og = OGRD().to(dev)
    v = entrena(Dtr, Dva, list(og.parameters()), lambda i, D: og.lp_y(D, i), a.epochs, 0.05, 262144, "OGRD")
    res["ogrd"] = evalua(Dva, lambda i: og.lp_y(Dva, i))
    res["ogrd_params"] = {k: p.detach().cpu().tolist() for k, p in og.named_parameters()}
    print("OGRD params", json.dumps({k: [round(x, 3) for x in p] for k, p in res["ogrd_params"].items()}), flush=True)

    # 2) CR solo, sobre la salida final
    torch.manual_seed(101)
    cr = CR().to(dev)
    v = entrena(Dtr, Dva, list(cr.parameters()), lambda i, D: lp_final(D, i, None, cr, P, cid), a.epochs, 2e-3, 16384, "CR")
    res["cr"] = evalua(Dva, lambda i: lp_final(Dva, i, None, cr, P, cid))

    # 3) OGRD + CR (CR ajustado sobre la salida de OGRD congelado)
    for p in og.parameters():
        p.requires_grad_(False)
    torch.manual_seed(101)
    cr2 = CR().to(dev)
    v = entrena(Dtr, Dva, list(cr2.parameters()), lambda i, D: lp_final(D, i, og, cr2, P, cid), a.epochs, 2e-3, 16384, "OGRD+CR")
    res["ogrd_cr"] = evalua(Dva, lambda i: lp_final(Dva, i, og, cr2, P, cid))

    for k in ("base", "ogrd", "cr", "ogrd_cr"):
        r = res[k]
        print(f"{k:8s} ponderado {r['ponderado']:.6f}  delta {1000 * (r['ponderado'] - res['base']['ponderado']):+.3f} mBPB  "
              + " ".join(f"{l} {r[l]:.5f}" for l in LANGS), flush=True)
    if a.salida:
        Path(a.salida).write_text(json.dumps(res, indent=1), encoding="utf-8")
        torch.save({"ogrd": og.state_dict(), "cr": cr.state_dict(), "cr2": cr2.state_dict()}, Path(a.salida).with_suffix(".pt"))


if __name__ == "__main__":
    main()
