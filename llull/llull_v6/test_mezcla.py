"""Pruebas de llull-mezcla con dos modelos de juguete (sin pesos reales).

1. alpha = 0: salida idéntica bit a bit a la del modelo final.
2. alpha = 1: salida idéntica a la del modelo previo.
3. alpha = 0,05: igual a log((1-a) p_f + a p_p) calculado a mano; normalizada (logsumexp = 0).
4. Causalidad: cambiar tokens futuros no cambia las posiciones anteriores.
5. Lote: una fila sola da lo mismo que dentro de un lote.
6. log_softmax (lo que aplica lm-eval) deja la salida igual.
7. Carga con AutoModelForCausalLM(trust_remote_code=True) desde la carpeta montada.
Con --real FINAL PREV se comprueba además la prueba 1 con los modelos reales (GPU).
"""
import argparse
import os
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))

TOY = r'''
import torch
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

class ToyConfig(PretrainedConfig):
    model_type = "toy_causal"
    def __init__(self, vocab_size=64, hidden=16, **kw):
        super().__init__(**kw)
        self.vocab_size = vocab_size
        self.hidden = hidden

class ToyForCausalLM(PreTrainedModel):
    config_class = ToyConfig
    def __init__(self, config):
        super().__init__(config)
        self.emb = nn.Embedding(config.vocab_size, config.hidden)
        self.out = nn.Linear(config.hidden, config.vocab_size)
    def forward(self, input_ids, labels=None, **kw):
        h = self.emb(input_ids).cumsum(1) / torch.arange(1, input_ids.size(1) + 1, device=input_ids.device)[None, :, None]
        return CausalLMOutput(logits=self.out(torch.tanh(h)).log_softmax(-1))
'''


def make_toy(d, seed):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "modeling_toy.py"), "w") as fh:
        fh.write(TOY)
    sys.path.insert(0, d)
    import importlib

    mod = importlib.import_module("modeling_toy")
    importlib.reload(mod)
    sys.path.pop(0)
    torch.manual_seed(seed)
    m = mod.ToyForCausalLM(mod.ToyConfig())
    m.config.auto_map = {"AutoConfig": "modeling_toy.ToyConfig", "AutoModelForCausalLM": "modeling_toy.ToyForCausalLM"}
    m.save_pretrained(d)
    return m


def build(tmp, alpha, fin, prev, online=False):
    out = os.path.join(tmp, f"mix_{alpha}" + ("_online" if online else ""))
    subprocess.check_call([sys.executable, os.path.join(HERE, "montar_mezcla.py"), "--final", fin, "--prev", prev,
                           "--out", out, "--alpha", str(alpha)] + (["--online"] if online else []),
                          stdout=subprocess.DEVNULL)
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True, dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs=2, default=None)
    ap.add_argument("--rutas", default=None, help="carpeta del modelo final real (GPU)")
    ap.add_argument("--rutas-prev", default=None, help="carpeta del modelo previo real (GPU)")
    ap.add_argument("--marea", nargs=2, default=None, help="FINAL PREV de estilo marea (GPU)")
    args = ap.parse_args()

    if args.rutas:
        rutas_check(args.rutas)
        return
    if args.rutas_prev:
        rutas_prev_check(args.rutas_prev)
        return
    if args.marea:
        marea_check(*args.marea)
        return

    if args.real:
        real_check(*args.real)
        return

    tmp = tempfile.mkdtemp()
    fin_d, prev_d = os.path.join(tmp, "fin"), os.path.join(tmp, "prev")
    make_toy(fin_d, 1)
    make_toy(prev_d, 2)
    from transformers import AutoModelForCausalLM

    F = AutoModelForCausalLM.from_pretrained(fin_d, trust_remote_code=True).eval()
    P = AutoModelForCausalLM.from_pretrained(prev_d, trust_remote_code=True).eval()
    x = torch.randint(0, 64, (3, 20))
    with torch.no_grad():
        lf, lpv = F(input_ids=x).logits, P(input_ids=x).logits

        m0 = build(tmp, 0.0, fin_d, prev_d)
        assert m0.prev is None
        assert torch.equal(m0(input_ids=x).logits, lf.float()), "alpha=0 no es idéntico"
        print("1 ok alpha=0 identico bit a bit")

        m1 = build(tmp, 1.0, fin_d, prev_d)
        assert torch.equal(m1(input_ids=x).logits, lpv.float()), "alpha=1 no es idéntico al previo"
        print("2 ok alpha=1 identico al previo")

        a = 0.05
        m = build(tmp, a, fin_d, prev_d)
        lm = m(input_ids=x).logits
        ref = torch.log((1 - a) * lf.exp() + a * lpv.exp())
        assert torch.allclose(lm, ref, atol=1e-6), (lm - ref).abs().max()
        assert torch.allclose(lm.logsumexp(-1), torch.zeros(3, 20), atol=1e-5)
        print("3 ok mezcla correcta y normalizada", float((lm - ref).abs().max()))

        y = x.clone()
        y[:, 12:] = torch.randint(0, 64, (3, 8))
        ly = m(input_ids=y).logits
        assert torch.equal(lm[:, :12], ly[:, :12]), "fuga del futuro"
        print("4 ok causal")

        l1 = m(input_ids=x[1:2]).logits
        assert torch.allclose(l1, lm[1:2], atol=1e-6)
        print("5 ok lote")

        assert torch.allclose(lm.log_softmax(-1), lm, atol=1e-6)
        print("6 ok log_softmax no cambia nada")

        labels = x.clone()
        loss = m(input_ids=x, labels=labels).loss
        man = -lm[:, :-1].gather(2, x[:, 1:, None]).mean()
        assert torch.allclose(loss, man, atol=1e-6)
        print("7 ok carga AutoModel + perdida")

        import glob
        out = os.path.join(tmp, "mix_0.05")
        top = sorted(os.path.basename(f) for f in glob.glob(os.path.join(out, "*")))
        assert not any(os.path.isdir(os.path.join(out, f)) for f in top), top
        assert glob.glob(os.path.join(out, "*.safetensors")), top
        print("8 ok carpeta plana con pesos en la raiz:", top)

        # --- Mezclador en línea (apagado por defecto: las pruebas 1-8 ya cubren online=False) ---
        assert m.config.online is False
        mo = build(tmp, a, fin_d, prev_d, online=True)
        assert mo.config.online is True
        lo = mo(input_ids=x).logits
        assert torch.allclose(lo.logsumexp(-1), torch.zeros(3, 20), atol=1e-5)
        print("9 ok online normalizado")

        ex = torch.stack([lf, lpv, (lf / 0.9).log_softmax(-1), (lf / 1.1).log_softmax(-1)]).float()
        w0 = torch.tensor([0.91, 0.05, 0.02, 0.02], dtype=torch.float64)
        ref0 = torch.logsumexp(ex[:, :, 0] + w0.log().float()[:, None, None], 0)
        assert torch.allclose(lo[:, 0], ref0, atol=1e-6), "posición 0 debe usar w0"
        print("10 ok posicion 0 = mezcla fija con w0")

        # Referencia escalar: simulación token a token con la misma regla (como elegir_mezclador.py).
        import math
        for b in range(3):
            w = w0.clone()
            for t in range(20):
                q = torch.logsumexp(ex[:, b, t] + w.log().float()[:, None], 0)
                assert torch.allclose(q, lo[b, t], atol=1e-5), (b, t, float((q - lo[b, t]).abs().max()))
                if t + 1 < 20:
                    pt = ex[:, b, t, x[b, t + 1]].double().exp()
                    w = w * pt
                    w = w / w.sum()
                    w = (1 - 0.001) * w + 0.001 * w0
                    if int(x[b, t + 1]) == 1:
                        w = w0.clone()
        print("11 ok igual a la simulacion escalar token a token")

        lyo = mo(input_ids=y).logits
        assert torch.equal(lo[:, :12], lyo[:, :12]), "fuga del futuro (online)"
        print("12 ok online causal")

        l1o = mo(input_ids=x[1:2]).logits
        assert torch.allclose(l1o, lo[1:2], atol=1e-6)
        print("13 ok online lote")

        z = x.clone()
        z[:, 8] = 1
        lz = mo(input_ids=z).logits
        refz = torch.logsumexp(torch.stack([F(input_ids=z).logits, P(input_ids=z).logits,
                                            (F(input_ids=z).logits / 0.9).log_softmax(-1),
                                            (F(input_ids=z).logits / 1.1).log_softmax(-1)]).float()[:, :, 8]
                               + w0.log().float()[:, None, None], 0)
        assert torch.allclose(lz[:, 8], refz, atol=1e-6), "tras <eos> debe volver a w0"
        print("14 ok reinicio tras <eos>")
    print("ALL MEZCLA TESTS PASSED")


def real_check(fin, prev):
    """alpha=0 con los modelos reales: igual al modelo final cargado por su cuenta.

    El modelo final no es determinista bit a bit en GPU (dos pasadas del mismo modelo difieren
    ~5e-7), así que se exige |diff| <= 1e-5, 10 veces más estricto que TOLERANCIA_LOGITS (1e-4, PR #149).
    """
    from transformers import AutoModelForCausalLM

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    tmp = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(fin)))
    out = os.path.join(tmp, "mix0")
    subprocess.check_call([sys.executable, os.path.join(HERE, "montar_mezcla.py"), "--final", fin, "--prev", prev,
                           "--out", out, "--alpha", "0", "--link"])
    torch.manual_seed(0)
    x = torch.randint(2, 16384, (2, 256))
    x[:, 0] = 1
    with torch.no_grad():
        F = AutoModelForCausalLM.from_pretrained(fin, trust_remote_code=True, dtype=torch.float32).to(dev).eval()
        lf = F(input_ids=x.to(dev)).logits.float().cpu()
        lf2 = F(input_ids=x.to(dev)).logits.float().cpu()
        print("REAL ruido propio del modelo final max|diff| =", float((lf2 - lf).abs().max()))
        del F
        torch.cuda.empty_cache()
        M = AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True, dtype=torch.float32).to(dev).eval()
        lm = M(input_ids=x.to(dev)).logits.float().cpu()
    d = float((lm - lf).abs().max())
    print("REAL alpha=0 max|diff| =", d)
    assert d <= 1e-5, d
    print("REAL TEST PASSED")




def rutas_check(fin):
    """Con la receta Inner3 (0,5 base, 0,25 swap67, 0,25 top7) nuestra mezcla de rutas debe igualar a la del modelo."""
    import importlib.util
    sys.path.insert(0, HERE)
    import modeling_llull_mezcla as mm
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_pretrained(fin, trust_remote_code=True, dtype=torch.float32).to("cuda:0").eval()
    x = torch.randint(2, 16000, (2, 256), device="cuda:0")
    with torch.no_grad():
        a = m(input_ids=x).logits.float()
        a2 = m(input_ids=x).logits.float()
        mm._instalar_rutas(m, [[None, None, 0.5], ["swap67", None, 0.25], ["top7", None, 0.25]])
        b = m(input_ids=x).logits.float()
        mm._instalar_rutas(m, [[None, None, 1.0]])
        c = m(input_ids=x).logits.float()
        mm._instalar_rutas(m, [[None, 8, 1.0]])
        d8 = m(input_ids=x).logits.float()
        mm._instalar_rutas(m, [[None, None, 0.5], ["swap67", None, 0.125], ["top7", None, 0.125], [None, 8, 0.125], [None, 5, 0.125]])
        e = m(input_ids=x).logits.float()
    fin_ = lambda t: t.clamp_min(-50)
    ruido = float((fin_(a) - fin_(a2)).abs().max())
    d_inner = float((fin_(a) - fin_(b)).abs().max())
    d_uno = float((fin_(a) - fin_(c)).abs().max())
    d_top8 = float((fin_(c) - fin_(d8)).abs().max())
    print(f"ruido propio {ruido:.3e} | receta Inner3 vs modelo {d_inner:.3e} | 1 ruta vs Inner3 {d_uno:.3e} | top8 vs top6 {d_top8:.3e}")
    assert d_inner <= 1e-4, "la receta Inner3 no reproduce la del modelo"
    assert d_uno > 1e-3 and d_top8 > 1e-3, "los modos no cambian nada"
    assert torch.allclose(e.logsumexp(-1), torch.zeros_like(e[..., 0]), atol=1e-3)
    print("RUTAS TEST PASSED")


def marea_check(fin, prev):
    """Con la receta 0,5/0,25/0,25 (rutas 0/1/2) nuestra lectura debe igualar la del modelo; normalizada."""
    sys.path.insert(0, HERE)
    import modeling_llull_mezcla as mm
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    x = torch.randint(2, 16000, (2, 200), device="cuda:0")
    m = AutoModelForCausalLM.from_pretrained(fin, trust_remote_code=True, dtype=torch.float32).to("cuda:0").eval()
    c = lambda t: t.clamp_min(-50)
    with torch.no_grad():
        a = m(input_ids=x).logits.float()
        a2 = m(input_ids=x).logits.float()
        mm._instalar_rutas_marea(m, [[0, None, 0.5], [1, None, 0.25], [2, None, 0.25]])
        b = m(input_ids=x).logits.float()
        mm._instalar_rutas_marea(m, [[0, None, 0.5], [1, None, 0.125], [2, None, 0.125], [0, 10, 0.125], [0, 7, 0.125]])
        e = m(input_ids=x).logits.float()
    print(f"final: ruido {float((c(a) - c(a2)).abs().max()):.3e} | receta 3 rutas vs modelo {float((c(a) - c(b)).abs().max()):.3e} | 5 rutas vs modelo {float((c(a) - c(e)).abs().max()):.3e}")
    assert float((c(a) - c(b)).abs().max()) <= 1e-4
    assert float((c(a) - c(e)).abs().max()) > 1e-3
    assert torch.allclose(e.logsumexp(-1), torch.zeros_like(e[..., 0]), atol=1e-3)
    del m
    p = AutoModelForCausalLM.from_pretrained(prev, trust_remote_code=True, dtype=torch.float32).to("cuda:0").eval()
    with torch.no_grad():
        a = p(input_ids=x).logits.float()
        mm._instalar_rutas_marea(p, [[0, None, 1.0]])
        b = p(input_ids=x).logits.float()
        mm._instalar_rutas_marea(p, [[0, None, 0.5], [0, 9, 1 / 6], [0, 10, 1 / 6], [0, 7, 1 / 6]])
        e = p(input_ids=x).logits.float()
    print(f"previo: 1 ruta vs modelo {float((c(a) - c(b)).abs().max()):.3e} | receta vs modelo {float((c(a) - c(e)).abs().max()):.3e} | lse {float(a.logsumexp(-1).abs().max()):.2e}")
    assert float((c(a) - c(b)).abs().max()) <= 1e-4
    assert torch.allclose(e.logsumexp(-1), torch.zeros_like(e[..., 0]), atol=1e-3)
    print("MAREA TEST PASSED")


def rutas_prev_check(prev):
    """En el previo: receta de una sola ruta = modelo sin tocar; top-8 cambia la salida; normalizada."""
    sys.path.insert(0, HERE)
    import modeling_llull_mezcla as mm
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_pretrained(prev, trust_remote_code=True, dtype=torch.float32).to("cuda:0").eval()
    x = torch.randint(2, 16000, (2, 256), device="cuda:0")
    with torch.no_grad():
        a = m(input_ids=x).logits.float()
        a2 = m(input_ids=x).logits.float()
        orig = m._base_dist_full_v6
        mm._instalar_topks(m, [[None, 1.0]])
        b = m(input_ids=x).logits.float()
        m._base_dist_full_v6 = orig
        mm._instalar_topks(m, [[None, 0.5], [7, 1 / 6], [8, 1 / 6], [5, 1 / 6]])
        e = m(input_ids=x).logits.float()
    c = lambda t: t.clamp_min(-50)
    print(f"ruido {float((c(a) - c(a2)).abs().max()):.3e} | 1 ruta vs modelo {float((c(a) - c(b)).abs().max()):.3e} | receta vs modelo {float((c(a) - c(e)).abs().max()):.3e}")
    assert float((c(a) - c(b)).abs().max()) <= 1e-4
    assert float((c(a) - c(e)).abs().max()) > 1e-3
    assert torch.allclose(e.logsumexp(-1), torch.zeros_like(e[..., 0]), atol=1e-3)
    print("RUTAS PREV TEST PASSED")


if __name__ == "__main__":
    main()
