"""Monta E4 = E3 + mezcla de rutas de expertos (receta de VictorUceda, PR #304/#305, Apache-2.0) solo en ck_100.

No toca E3: crea paola_casa/e4/ck_100 con enlaces duros a los safetensors de E3 y un modeling_w7ngj.py parcheado.
Salida de la tubería W' = 0,5·p(ruta normal) + 0,25·p(6.º experto por el 7.º) + 0,25·p(7 expertos), en probabilidad;
después la mezcla de E3 con la tubería de ck_075 (0,95 / 0,05), que va con la ruta normal.
"""
import json, os, shutil, sys
from pathlib import Path

SRC = Path(r"C:\llm7\golfo\paola_casa\e3\ck_100")
DST = Path(sys.argv[1] if len(sys.argv) > 1 else r"C:\llm7\golfo\paola_casa\e4\ck_100")
DST.mkdir(parents=True, exist_ok=True)

for name in ("model.safetensors", "previous.safetensors"):
    d = DST / name
    if not d.exists():
        os.link(SRC / name, d)
for name in ("tokenizer.json", "tokenizer_config.json", "LICENSE", "NOTICE"):
    shutil.copy2(SRC / name, DST / name)

txt = (SRC / "modeling_w7ngj.py").read_text(encoding="utf-8")
L1 = "        k = self.moe_topk\n"
L2 = "        _, top_idx = sel_scores.topk(k, dim=-1)  # [N, K]\n"
L3 = "        now = super().forward(input_ids=input_ids).logits\n"
for s in (L1, L2, L3):
    assert txt.count(s) == 1, s
txt = txt.replace(L1, '        k = _RUTA["k"] or self.moe_topk\n')
txt = txt.replace(L2, "        top_idx = _RUTA_PICK(sel_scores, k)\n")
txt = txt.replace(L3, '''        if getattr(self.config, "mezcla_rutas", False) and not self.training:
            # Mezcla de rutas de expertos (VictorUceda, PR #304/#305): tres pasadas completas de la tubería W'.
            p = super().forward(input_ids=input_ids).logits.exp() * _PESO_NORMAL
            try:
                for k_ruta, tau_ruta in _RUTAS_EXTRA:
                    _RUTA.update(k=k_ruta, tau=tau_ruta)
                    p = p + super().forward(input_ids=input_ids).logits.exp() * ((1.0 - _PESO_NORMAL) / len(_RUTAS_EXTRA))
            finally:
                _RUTA.update(k=None, tau=None)
            now = p.clamp_min(1e-35).log()
            now = now - now.logsumexp(-1, keepdim=True)
        else:
            now = super().forward(input_ids=input_ids).logits
''')
txt += '''

# Paola E4 · mezcla de rutas de expertos (VictorUceda, PR #304/#305, Apache-2.0). Sin parámetros nuevos.
# Ruta normal: los 6 expertos mejor puntuados. Rutas extra: el 6.º sustituido por el 7.º, y 7 expertos.
_RUTA = {"k": None, "tau": None}
_RUTAS_EXTRA = ((None, float("inf")), (7, None))
_PESO_NORMAL = 0.5


def _RUTA_PICK(sel, k):
    v, idx = sel.topk(k + 1, dim=-1)
    top = idx[:, :k]
    if _RUTA["tau"] is None:
        return top
    cambia = (v[:, k - 1] - v[:, k]) < _RUTA["tau"]
    top = top.clone()
    top[:, k - 1] = torch.where(cambia, idx[:, k], top[:, k - 1])
    return top
'''
(DST / "modeling_w7ngj.py").write_text(txt, encoding="utf-8")

cfg = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
cfg["mezcla_rutas"] = True
cfg["mezcla_rutas_receta"] = "W': 0,5 ruta normal + 0,25 sexto experto por el septimo + 0,25 siete expertos; luego 0,95 W' + 0,05 ck_075 (ruta normal)"
(DST / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
print("E4 montado en", DST)
