"""Caché de calibración en ck_100 (W' de E3, ruta normal, sin la mezcla con ck_075), con memoria que no ha visto las filas.

Filas [264.992, 265.632): por donde seguiría la 2.ª época de #287, dentro del tramo 4 [249.600, 312.000).
La memoria conjunta usa las tablas L4 (todas las filas menos el tramo 4, como en la 2.ª pasada del entreno de #287),
y el índice de frases y las excepciones BPE se construyen sin el tramo 4 (indice_l4.py). Guarda lo mismo que
cache_cal.py. Con --verifica, carga un paquete con el refinador y compara su salida con la del ajuste.

El modelo se importa directamente desde el fichero del paquete (sin AutoModel), para no tocar la caché de módulos
de transformers que comparten todos los paquetes llamados ck_100.
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, r"C:\llm7\golfo\paola_casa\c2")
import cache_cal as cc  # noqa: E402

cc.HALF = False

W = Path(r"C:\llm7\golfo\paola_casa")
L4_PT = W / "tablas_l4" / "L4.pt"
IX_PT = W / "tablas_l4" / "indice_l4.pt"


def carga(pkg, nombre):
    spec = importlib.util.spec_from_file_location(nombre, Path(pkg) / "modeling_w7ngj.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = mod
    spec.loader.exec_module(mod)
    cfg = mod.Gen27W7NGJConfig.from_pretrained(str(pkg))
    m = mod.Gen27W7NGJForCausalLM.from_pretrained(str(pkg), config=cfg, dtype=torch.float32).eval()
    L4 = torch.load(L4_PT)
    mine = {k for k in m._buffers if k.startswith("ng_")}
    assert mine == set(L4), sorted(mine ^ set(L4))
    for k, v in L4.items():
        assert m._buffers[k].dtype == v.dtype, k
        m._buffers[k] = v
    del L4
    m = m.to("cuda")
    ix = torch.load(IX_PT)
    for k in ("corpus", "offset", "position", "invalid_bpe"):
        setattr(m, k, ix[k])  # el índice se queda en la CPU, como en el paquete
    m._admissible = ix["admissible"].to("cuda")
    del ix
    return mod, m


def construye(a):
    mod, m = carga(W / "e3" / "ck_100", "paola_e3_cal100")
    tab = pq.read_table(cc.PARQ, columns=["lang", "source"])
    langs = tab.column("lang").to_pylist()
    srcs = tab.column("source").to_pylist()
    tok = np.load(cc.TOK, mmap_mode="r")
    rows = list(range(a.primera, a.primera + a.filas))
    assert 249_600 <= rows[0] and rows[-1] < 312_000
    q = json.loads((W / "e3" / "ck_100" / "tokenizer.json").read_text(encoding="utf-8"))
    V = len(q["model"]["vocab"])
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(ck=str(W / "e3" / "ck_100"), red="W' (ruta normal, sin mezcla con ck_075)", tablas="L4 (sin tramo 4)",
                indice="sin tramo 4", primera=a.primera, filas=a.filas, V=V, pair_penalty=float(m.config.pair_penalty),
                fuentes=["final", "gate", "ng", "net", "core"])
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    t0 = time.time()
    buf, first = {}, rows[0]
    with torch.no_grad():
        for n, r in enumerate(rows):
            ids_all = torch.tensor(np.asarray(tok[r][:1001], dtype=np.int64), device="cuda")
            ids, tgt = ids_all[None, :1000], ids_all[1:1001]
            if n == 0:
                ref = mod.Gen27W7NGJForCausalLM.forward(m, input_ids=ids).logits[0].float()
            st = cc.pipeline(m, mod, ids)
            if n == 0:
                err = (st["final"][0] - ref).abs().max().item()
                print("comprobacion frente a forward:", err, flush=True)
                assert err < 1e-4, err
                del ref
            s = cc.summarize(m, ids, tgt, st, V)
            s = {k: v.cpu().numpy() for k, v in s.items()}
            s["row"] = np.full(1000, r, np.int32)
            s["lang"] = np.full(1000, cc.LANGS.index(cc.lang_code(langs[r])), np.int8)
            s["wiki"] = np.full(1000, srcs[r] == "wiki", np.bool_)
            s["pos"] = np.arange(1000, dtype=np.int16)
            for k, v in s.items():
                buf.setdefault(k, []).append(v)
            del st
            if (n + 1) % a.bloque == 0 or n + 1 == len(rows):
                np.savez(out / f"bloque_{first}.npz", **{k: np.stack(v) for k, v in buf.items()})
                print(f"{n + 1}/{len(rows)} filas  {(time.time() - t0) / 60:.1f} min  pico "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
                buf, first = {}, r + 1
    print("FIN", flush=True)


def verifica(a):
    """Compara log p(y) del paquete con refinador (forward de una ruta, mismas tablas) con el ajuste sobre la caché."""
    import ajusta_modulos as am
    mod, m = carga(Path(a.paquete), "paola_e5_verifica")
    cache = Path(a.salida)
    files = sorted(cache.glob("bloque_*.npz"))
    st = torch.load(a.cr, map_location="cuda")
    con_doc = bool(st["config"].get("doc", False))
    con_film = bool(st["config"].get("film", False))
    con_emb = bool(st["config"].get("emb", False))
    keys = ("y", "lpy", "gi", "u32", "c32", "uc", "adm32", "admy", "topf", "tlf", "seenf", "admf", "lang", "pos", "row")
    if con_film:
        keys = keys + ("xf",)
    d = {k: np.concatenate([np.load(f)[k] for f in files]) for k in keys}
    R = d["y"].shape[0]
    sel = list(range(R - a.n_verifica, R))
    nb, bt, cid_np = am.tokens_info(str(W / "e3" / "ck_100" / "tokenizer.json"))
    P = am.prefix_matrix(bt, "cuda")
    cid = torch.from_numpy(cid_np).to("cuda")
    if con_doc:
        am.add_doc(d, str(W / "c2" / "filas_100.npz"), "cuda")
    cr = am.CR(h=st["config"]["h"], doc=con_doc, film=con_film, emb=con_emb).to("cuda")
    if con_emb:
        cr.G = torch.load(str(W / "c2" / "G_w.pt"), map_location="cuda")["G"].float()
    cr.load_state_dict(st["cr"])
    tok = np.load(cc.TOK, mmap_mode="r")
    difs, nll_a, nll_b, nll_0 = [], 0.0, 0.0, 0.0
    with torch.no_grad():
        for i in sel:
            D = am.Datos({k: v for k, v in d.items() if k != "row"}, (i, i + 1), nb, "cuda")
            idx = torch.arange(D.N, device="cuda")
            la = am.lp_final(D, idx, None, cr, P, cid)
            r = int(d["row"][i, 0])
            ids_all = torch.tensor(np.asarray(tok[r][:1001], dtype=np.int64), device="cuda")
            lp = mod.Gen27W7NGJForCausalLM.forward(m, input_ids=ids_all[None, :1000]).logits[0].float()
            y = ids_all[1:1001]
            keep = y != 1
            lb = lp[keep].gather(1, y[keep][:, None])[:, 0]
            difs.append(float((la - lb).abs().max()))
            nll_a += float(-la.sum())
            nll_b += float(-lb.sum())
            nll_0 += float(-D.lpy[:, 0].sum())
            print(f"fila {r}: max |ajuste - paquete| {difs[-1]:.2e}  nll ajuste {float(-la.sum()):.3f} "
                  f"paquete {float(-lb.sum()):.3f} sin refinador {float(-D.lpy[:, 0].sum()):.3f}", flush=True)
    ok = max(difs) < a.tol and abs(nll_a - nll_b) / nll_b < 1e-4
    print(f"VERIFICA_{'OK' if ok else 'FALLO'} max {max(difs):.2e}; nll ajuste {nll_a:.3f} paquete {nll_b:.3f} "
          f"sin refinador {nll_0:.3f}", flush=True)
    if not ok:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primera", type=int, default=264_992)
    ap.add_argument("--filas", type=int, default=640)
    ap.add_argument("--bloque", type=int, default=128)
    ap.add_argument("--salida", default=str(W / "cache_100"))
    ap.add_argument("--verifica", action="store_true")
    ap.add_argument("--paquete", default=str(W / "e5" / "ck_100"))
    ap.add_argument("--cr", default=None)
    ap.add_argument("--n-verifica", type=int, default=3)
    ap.add_argument("--tol", type=float, default=2e-3)
    a = ap.parse_args()
    verifica(a) if a.verifica else construye(a)


if __name__ == "__main__":
    main()
