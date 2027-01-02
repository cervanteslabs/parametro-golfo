"""Monta E5 = E4 + refinador de la cohorte de las 64 candidatas finales (Paola), solo en ck_100.

No toca E4: crea paola_casa/e5/ck_100 con enlaces duros a los safetensors de E4 (que son los de E3), el
modeling_w7ngj.py de E4 con el refinador al final de la tubería y refinador.safetensors (pesos del refinador y tablas
fijas del tokenizador: bytes por token, forma canónica y prefijos BPE como mapa de bits).

El refinador se aplica en cada pasada de la tubería (las tres rutas de W' y la rama de ck_075) antes de mezclar.
Reparte de nuevo la masa de las 64 candidatas finales y conserva su total; el resto no cambia.

Uso: python hace_e5.py <cr.pt> [destino]
"""
import hashlib, json, os, shutil, sys
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, r"C:\llm7\golfo\paola_casa\c2")
import ajusta_modulos as am  # noqa: E402

SRC = Path(r"C:\llm7\golfo\paola_casa\e4\ck_100")
CR_PT = Path(sys.argv[1])
DST = Path(sys.argv[2] if len(sys.argv) > 2 else r"C:\llm7\golfo\paola_casa\e5\ck_100")
DST.mkdir(parents=True, exist_ok=True)

for name in ("model.safetensors", "previous.safetensors"):
    d = DST / name
    if not d.exists():
        os.link(SRC / name, d)
for name in ("tokenizer.json", "tokenizer_config.json", "LICENSE"):
    shutil.copy2(SRC / name, DST / name)
notice = (SRC / "NOTICE").read_text(encoding="utf-8")
if "refinador" not in notice:
    notice += ("\nPaola E5: refinador de la cohorte de candidatas finales (código propio, Apache-2.0), ajustado solo con "
               "filas del prefijo de entreno.\n")
(DST / "NOTICE").write_text(notice, encoding="utf-8")

# 1) Pesos del refinador y tablas del tokenizador
st = torch.load(CR_PT, map_location="cpu")
cfg_cr = st["config"]
assert not cfg_cr["usa_lengua"] and cfg_cr["extra_rel"] and cfg_cr["cohorte"] == 64
CON_DOC = bool(cfg_cr.get("doc", False))
CON_FILM = bool(cfg_cr.get("film", False))
CON_EMB = bool(cfg_cr.get("emb", False))
assert cfg_cr["nin"] == 37 + (4 if CON_DOC else 0) + (16 if CON_EMB else 0), cfg_cr
nb, bt, cid = am.tokens_info(str(SRC / "tokenizer.json"))
V = len(bt)
P = am.prefix_matrix(bt, "cpu").numpy()
bits = np.packbits(P, axis=1, bitorder="little")
assert bits.shape == (V, V // 8)
rng = np.random.default_rng(101)
ia, ib = rng.integers(0, V, 2_000_000), rng.integers(0, V, 2_000_000)
ia, ib = np.concatenate([ia, np.nonzero(P)[0]]), np.concatenate([ib, np.nonzero(P)[1]])
chk = (bits[ia, ib >> 3].astype(np.int64) >> (ib & 7)) & 1
assert (chk.astype(bool) == P[ia, ib]).all()
tensores = {f"cr.{k}": v.float().contiguous() for k, v in st["cr"].items() if not k.startswith("eproj.")}
tensores.update(tbytes=torch.from_numpy(nb.astype(np.float32)), cid=torch.from_numpy(cid.astype(np.int64)),
                pref_bits=torch.from_numpy(bits))
if CON_EMB:
    # Geometría del vocabulario ya proyectada (la misma cuenta que CR.vocab16 en el ajuste, con los pesos de W').
    Gw = torch.load(r"C:\llm7\golfo\paola_casa\c2\G_w.pt", map_location="cpu")["G"].float()
    from safetensors import safe_open
    with safe_open(str(SRC / "model.safetensors"), framework="pt") as f:
        G2 = torch.cat([f.get_tensor("head.weight"), f.get_tensor("tokens.weight")], 1).float()
    assert torch.equal(Gw, G2), "G_w.pt no es la geometría de este model.safetensors"
    with torch.no_grad():
        gv = am._rms(Gw @ st["cr"]["eproj.weight"].float().t())
    tensores["gv"] = gv.contiguous()
save_file(tensores, str(DST / "refinador.safetensors"))
sha = hashlib.sha256((DST / "refinador.safetensors").read_bytes()).hexdigest()

# 2) Código
txt = (SRC / "modeling_w7ngj.py").read_text(encoding="utf-8")

# 2a) Tablas de la memoria conjunta en la CPU (3,17 GiB menos de VRAM; E4 no cabía en 12 GB con la mezcla de rutas).
#     Hash, búsquedas y lecturas son de enteros y dan lo mismo en CPU; el producto y la suma siguen en la GPU.
B1 = '''    def _ng_tabs(self):
        return {n: b for n, b in self.named_buffers() if n.startswith("ng_")}
'''
B1n = '''    def _ng_tabs(self):
        tabs = {n: b for n, b in self.named_buffers() if n.startswith("ng_")}
        if getattr(self.config, "paola_tablas_cpu", False) and any(b.device.type != "cpu" for b in tabs.values()):
            for n, b in tabs.items():
                self._buffers[n] = b.cpu()
            tabs = {n: self._buffers[n] for n in tabs}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return tabs
'''
B2 = "            (f, B, S, _), hs = ng_feats(tabs, self.ng_orders, input_ids)\n"
B2n = ("            dt = next(iter(tabs.values())).device\n"
       "            (f_t, B, S, _), hs = ng_feats(tabs, self.ng_orders, input_ids.to(dt))\n"
       "            f, B, S = f_t.to(lp.device), B.to(lp.device), S.to(lp.device)\n")
B3 = "                h, fi = hs[i], f[..., i]\n"
B3n = "                h, fi = hs[i], f_t[..., i]\n"
B4 = "                rows = torch.repeat_interleave(torch.arange(b * t, device=input_ids.device), n)\n"
B4n = "                rows = torch.repeat_interleave(torch.arange(b * t, device=dt), n)\n"
B5 = ("                idx = lo.flatten()[rows] + (torch.arange(tot, device=input_ids.device) - start)\n"
      "                tok = pk[idx] & _NG_LOW\n"
      "                val = pa[idx].float() * (w[..., 1 + i] / B[..., i]).flatten()[rows]\n")
B5n = ("                idx = lo.flatten()[rows] + (torch.arange(tot, device=dt) - start)\n"
       "                tok = (pk[idx] & _NG_LOW).to(lp.device)\n"
       "                val = pa[idx].float().to(lp.device)\n"
       "                rows = rows.to(lp.device)\n"
       "                val = val * (w[..., 1 + i] / B[..., i]).flatten()[rows]\n")
for s, n_ in ((B1, B1n), (B2, B2n), (B3, B3n), (B4, B4n), (B5, B5n)):
    assert txt.count(s) == 1, s
    txt = txt.replace(s, n_)
A1 = "        lp, x_final, mix = w7_dist_full(self, input_ids)\n        lp = lp.float()\n"
A2 = "        idx = dict(position=self.position,offset=self.offset,corpus=self.corpus)\n        pack = feature_pack(input_ids,lp,idx)\n"
A3 = "        lp = self._readout(lp,pack,self.config.readout_mode)\n"
A4 = "        lp=(lp-self.config.pair_penalty*self._admissible[input_ids]).log_softmax(-1)\n"
for s in (A1, A2, A3, A4):
    assert txt.count(s) == 1, s
txt = txt.replace(A1, "        self._ng_tabs()  # Paola E5: con paola_tablas_cpu, las tablas salen de la GPU antes de la red\n"
                  + A1 + "        lp_red = lp\n")
txt = txt.replace(A2, "        lp_ng = lp\n" + A2)
txt = txt.replace(A3, A3 + "        lp_comp = lp\n")
txt = txt.replace(A4, A4 + '''        if getattr(self.config, "paola_refinador", None) and not self.training:
            lp = _paola_refina(self, input_ids, lp, lp_comp, lp_ng, lp_red, pack, x_final)
''')
txt += '''

# Paola E5 · refinador de la cohorte de las 64 candidatas finales (código propio, Apache-2.0).
# Ajustado solo con filas del prefijo de entreno (nunca con el examen); ver config.paola_refinador["receta"].
# Reparte de nuevo la masa de las 64 candidatas y conserva su total; fuera de la cohorte nada cambia.
class _PaolaRefinador(nn.Module):
    def __init__(self, nin, h, film=False):
        super().__init__()
        self.rank = nn.Embedding(64, 8)
        self.mlp = nn.Sequential(nn.Linear(nin, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        if film:
            self.film = nn.Linear(512, 2 * h)


def _paola_rms(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _paola_refinador(m, device):
    r = m.__dict__.get("_paola_ref")
    if r is not None and r[0].rank.weight.device == device:
        return r
    from pathlib import Path
    from safetensors.torch import load_file
    cfg = m.config.paola_refinador
    path = Path(m.config._name_or_path) / cfg["archivo"]
    require(path, cfg["sha256"])
    t = load_file(str(path), device="cpu")
    net = _PaolaRefinador(cfg["nin"], cfg["h"], cfg.get("film", False))
    net.load_state_dict({k[3:]: v for k, v in t.items() if k.startswith("cr.")}, strict=True)
    net = net.to(device).eval().requires_grad_(False)
    gv = t["gv"].to(device) if cfg.get("emb", False) else None
    r = (net, t["tbytes"].to(device), t["cid"].to(device), t["pref_bits"].to(device), gv)
    object.__setattr__(m, "_paola_ref", r)
    return r


def _paola_refina(m, ids, fin, lp_gate, lp_ng, lp_net, pack, x_final=None):
    assert ids.size(0) == 1 and m.config.readout_mode == "full"
    net, tbytes, cid, bits, gv = _paola_refinador(m, fin.device)
    features, prior, cnt, tok, freq, seen = pack
    temp, copy, bias = m._readout.controls(pack)
    core = (lp_ng * (1 + temp[..., None]) + copy[..., None] * seen).log_softmax(-1)
    wg = (prior + bias).sigmoid().clamp_max(.91) * (cnt > 0)
    pen = m.config.pair_penalty * m._admissible[ids].float()
    zc = (core.exp() * torch.exp(-pen)).sum(-1)
    hc = -(core.exp() * core).sum(-1)
    hf = -(fin.exp() * fin).sum(-1)
    gi = torch.stack([temp, copy, bias, prior, wg, cnt.float(), (features[..., 5] * 10.0).float(), zc, hc, hf], -1)[0]
    f0 = fin[0]
    T, V = f0.shape
    dev = f0.device
    tie = torch.arange(V, device=dev, dtype=torch.float32) * (-1e-7 / V)
    topf = (f0 + tie).topk(64, -1).indices
    src = torch.stack([s[0].gather(1, topf) for s in (fin, lp_gate, lp_ng, lp_net, core)], -1)
    admf = m._admissible[ids[0]].gather(1, topf).float()
    seenf = (seen[0] > 0.5).gather(1, topf).float()
    # Continuaciones distintas de la coincidencia más larga: las 32 con más posiciones que las apoyan
    tk = torch.where(freq[0] > 0, tok[0], V)
    S = tk.size(-1)
    srt, _ = tk.sort(-1)
    new = torch.ones_like(srt, dtype=torch.bool)
    new[:, 1:] = srt[:, 1:] != srt[:, :-1]
    gid = new.long().cumsum(-1) - 1
    cnts = torch.zeros(T, S, device=dev).scatter_add_(1, gid, (srt < V).float())
    vals = torch.full((T, S), V, device=dev, dtype=srt.dtype).scatter_(1, gid, srt)
    c32, i32 = cnts.topk(32, -1)
    u32 = torch.where(c32 > 0, vals.gather(1, i32), V)
    tot = c32.sum(-1, keepdim=True).clamp_min(1)
    sh = c32 / tot
    top2 = sh.topk(2, -1).values
    frf = torch.stack([top2[:, 0], top2[:, 0] - top2[:, 1], -(sh * sh.clamp_min(1e-9).log()).sum(-1)], -1)
    l_in = src[..., 0]
    cntc = ((topf[:, :, None] == u32[:, None, :]).float() * c32[:, None, :]).sum(-1)
    lin0 = l_in.logsumexp(-1, keepdim=True)
    feats = [src.clamp_min(-30) / 10, net.rank.weight[None].expand(T, -1, -1), seenf[..., None], admf[..., None],
             torch.log1p(cntc)[..., None] / 3, (cntc / tot)[..., None],
             ((l_in - lin0).clamp_min(-30) / 10)[..., None], (tbytes[topf] / 8)[..., None]]
    p = l_in.exp()
    ct = cid[topf]
    same = (ct[:, :, None] == ct[:, None, :]).float()
    g_same = ((same - torch.eye(64, device=dev)[None]).clamp_min(0) * p[:, None, :]).sum(-1)
    a_ = topf[:, :, None].expand(-1, -1, 64)
    b_ = topf[:, None, :].expand(-1, 64, -1)
    pre = ((bits[a_, b_ >> 3].long() >> (b_ & 7)) & 1).float()   # pre[t, i, k]: la candidata i es prefijo propio de k
    g_pref_of = (pre * p[:, None, :]).amax(-1)
    g_has_pref = (pre.transpose(1, 2) * p[:, None, :]).amax(-1)
    feats += [torch.log1p(g_same * 50)[..., None], g_pref_of[..., None] * 3, g_has_pref[..., None] * 3,
              (g_same > 0).float()[..., None]]
    pf = torch.stack([gi[:, 0] * 5, gi[:, 1], gi[:, 2] / 4, gi[:, 3] / 4, gi[:, 4], torch.log1p(gi[:, 5]) / 3,
                      gi[:, 6] / 16, torch.log(gi[:, 7].clamp_min(1e-9)), gi[:, 8] / 5, gi[:, 9] / 5], -1)
    pos = torch.arange(T, device=dev, dtype=torch.float32) / 1000
    pf = torch.cat([pf, pos[:, None], frf], -1)
    feats.append(pf[:, None, :].expand(-1, 64, -1))
    if m.config.paola_refinador.get("doc", False):
        feats.append(_paola_doc(ids[0], topf).half().float())   # en el ajuste se guardaron en fp16
    if gv is not None:
        feats.append(gv[topf])
    hdn = net.mlp[1](net.mlp[0](torch.cat(feats, -1)))
    if m.config.paola_refinador.get("film", False):
        xf = x_final[0].half().float()   # la caché del ajuste guardaba el estado final en fp16
        sc, sh = net.film(_paola_rms(xf)).chunk(2, -1)
        hdn = hdn * (1 + 0.5 * torch.tanh(sc))[:, None, :] + sh[:, None, :]
    d = net.mlp[4](net.mlp[3](net.mlp[2](hdn))).squeeze(-1)
    unew = l_in + d
    newc = unew - unew.logsumexp(-1, keepdim=True) + l_in.logsumexp(-1, keepdim=True)
    return f0.scatter(1, topf, newc).log_softmax(-1)[None]


def _paola_doc(ids, topf, chunk=125):
    """Memoria del documento para las 64 candidatas (misma función que doc_feats en el ajuste). [T, 64, 4]."""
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
'''
(DST / "modeling_w7ngj.py").write_text(txt, encoding="utf-8")

cfg = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
cfg["paola_tablas_cpu"] = True
cfg["paola_refinador"] = {"archivo": "refinador.safetensors", "sha256": sha, "nin": cfg_cr["nin"], "h": cfg_cr["h"],
                          "cohorte": 64, "doc": CON_DOC, "film": CON_FILM, "emb": CON_EMB, "origen": str(CR_PT.name),
                          "receta": st.get("receta", "ver BITACORA: preajuste en ck_050 y ajuste fino en ck_100 sin tramo 4")}
(DST / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
print("E5 montado en", DST, "refinador", sha[:16], "nin", cfg_cr["nin"], "h", cfg_cr["h"])
