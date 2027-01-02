# Copyright 2027 Neorichi. Licencia: Apache-2.0.
# E7+M: E7 (modeling_fin_texto.py, sin cambios) con la mezcla 0,95/0,05 con el ck_075 publicado de GolfoUltra v8
# (ikergarcia1996, #334/#335). La mezcla con el corte anterior es la de llull-v6 (Greg3001, #329; idea de CalvoSeko,
# #288/#289). modeling_golfo_ultra.py y configuration_golfo_ultra.py se usan sin cambios.
"""La salida modela la continuación dentro de un texto, con la mezcla de llull-v6.

En cada posición: log p = log(0,95·p100 + 0,05·p075), renormalizada; después ln 256 a <bos>/<eos> (ids 0 y 1) y
renormalización, como en E7. p100 es la salida publicada de ck_100 (6 rutas) y p075 la del ck_075 publicado tal cual
(su config, su ruta única y sus compuertas).

Carpeta plana, como la de la #329, para que leaderboard/verificar.py la descargue entera (solo baja config.json,
*.safetensors* y *.py): el ck_075 va como prev__model.safetensors, byte a byte, y su config.json va dentro del nuestro,
en e7_prev_config. Sin la clave e7_mezcla_prev, o con 0, el modelo es E7 exacto.
"""
import json
import math
import os
import tempfile

import torch
import torch.nn.functional as F

from .modeling_fin_texto import GolfoUltraFinTexto
from .modeling_golfo_ultra import GolfoUltraForCausalLM, GolfoUltraOutput

PREFIJO = "prev__"
N_ESPECIALES = 2  # ids 0 (<bos>) y 1 (<eos>) del tokenizador oficial


def _prepara_prev(raiz, cfg_prev):
    """Carpeta temporal con la forma del ck_075 publicado: enlace al safetensors y su config.json."""
    origen = os.path.join(raiz, PREFIJO + "model.safetensors")
    if not os.path.isfile(origen):
        raise FileNotFoundError(f"falta {origen}: E7+M necesita la carpeta local completa de ck_100")
    tmp = tempfile.mkdtemp(prefix="e7m_prev_")
    os.symlink(os.path.abspath(origen), os.path.join(tmp, "model.safetensors"))
    with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg_prev, fh)
    return tmp


class GolfoUltraFinTextoMezcla(GolfoUltraFinTexto):
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        cargado = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        modelo = cargado[0] if isinstance(cargado, tuple) else cargado
        if float(getattr(modelo.config, "e7_mezcla_prev", 0.0) or 0.0) > 0.0:
            ruta = _prepara_prev(str(pretrained_model_name_or_path), modelo.config.e7_prev_config)
            prev = GolfoUltraForCausalLM.from_pretrained(ruta, dtype=torch.float32).eval()
            # Submódulo: .to()/.cuda() de lm-eval lo mueven con el resto. Su _apply propio deja sus tablas en la CPU
            # en las tarjetas de menos de 40e9 B, igual que en el ck_075 publicado.
            modelo.prev075 = prev
            prev.to(modelo.embed_tokens.weight.device)
        return cargado

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        a = float(getattr(self.config, "e7_mezcla_prev", 0.0) or 0.0)
        if a <= 0.0:
            return super().forward(input_ids, attention_mask, labels, **kwargs)  # E7 exacto
        lp = GolfoUltraForCausalLM.forward(self, input_ids, attention_mask, None, **kwargs).logits  # ck_100 publicado
        lq = self.prev075(input_ids).logits.to(lp.device)                                          # ck_075 publicado
        lp = torch.logaddexp(lp + math.log1p(-a), lq + math.log(a))
        lp = lp - lp.logsumexp(-1, keepdim=True)
        pen = float(getattr(self.config, "e7_pen_especiales", 0.0) or 0.0)
        if pen > 0.0:
            d = torch.zeros(lp.size(-1), device=lp.device, dtype=lp.dtype)
            d[:N_ESPECIALES] = pen
            lp = lp - d
            lp = lp - lp.logsumexp(-1, keepdim=True)
        loss = None if labels is None else F.nll_loss(
            lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return GolfoUltraOutput(loss=loss, logits=lp)
