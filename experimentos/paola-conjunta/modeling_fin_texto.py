# Copyright 2027 Neorichi. Licencia: Apache-2.0.
# Envoltorio de GolfoUltraForCausalLM (ikergarcia1996, #334/#335, Apache-2.0). modeling_golfo_ultra.py y
# configuration_golfo_ultra.py se usan sin cambios, byte a byte como en Iker/golfo-ultra-v8-posthoc-s101@0605821d.
# La penalización finita de log(256) a los dos símbolos especiales es la de la #325 (FranciscoAndreo,
# lectura.py:113-116, «We model continuation inside a text»).
"""La salida modela la continuación dentro de un texto.

Tras la tubería completa de GolfoUltra (red, n-gramas, frases, BPE y mezcla de 6 rutas), resta
``config.e7_pen_especiales`` nats a <bos> (id 0) y <eos> (id 1) y renormaliza. Sin la clave, o con 0, llama al
forward publicado tal cual. No añade parámetros ni lee datos.
"""
import torch
import torch.nn.functional as F

from .modeling_golfo_ultra import GolfoUltraForCausalLM, GolfoUltraOutput

N_ESPECIALES = 2  # ids 0 (<bos>) y 1 (<eos>) del tokenizador oficial


class GolfoUltraFinTexto(GolfoUltraForCausalLM):
    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        pen = float(getattr(self.config, "e7_pen_especiales", 0.0) or 0.0)
        if pen <= 0.0:
            return super().forward(input_ids, attention_mask, labels, **kwargs)  # salida publicada
        lp = super().forward(input_ids, attention_mask, None, **kwargs).logits
        d = torch.zeros(lp.size(-1), device=lp.device, dtype=lp.dtype)
        d[:N_ESPECIALES] = pen
        lp = lp - d
        lp = lp - lp.logsumexp(-1, keepdim=True)
        loss = None if labels is None else F.nll_loss(
            lp[:, :-1].reshape(-1, lp.size(-1)), labels[:, 1:].reshape(-1))
        return GolfoUltraOutput(loss=loss, logits=lp)
