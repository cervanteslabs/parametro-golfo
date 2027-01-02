"""Diagnóstico de la prueba de la PR #149: separa el ruido no determinista de la GPU de una fuga del futuro.

Con la misma entrada y la misma forma de lote que pr149.py (semilla 123, 4×128, futuro cambiado desde la 64):
- ruido: la misma entrada dos veces (no debería cambiar nada; lo que cambie es ruido de la GPU);
- futuro: la entrada con el futuro cambiado, en las posiciones < 64 (una fuga se vería aquí y no en el ruido);
- dónde está la diferencia por posición y qué fracción de valores cambia (el ruido toca ~1 %; una fuga, casi todos).
Con --determinista activa torch.use_deterministic_algorithms (warn_only) para ver si la diferencia desaparece.

Uso: python diag149.py RUTA_CK SALIDA.json [--determinista]
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM

ck, salida = sys.argv[1], sys.argv[2]
det = "--determinista" in sys.argv
if det:
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
m = AutoModelForCausalLM.from_pretrained(ck, trust_remote_code=True, dtype=torch.float32).cuda().eval()
torch.manual_seed(123)
x = torch.randint(2, 16384, (4, 128), device="cuda")
x_fut = x.clone()
x_fut[:, 64:] = torch.randint(2, 16384, (4, 64), device="cuda")
with torch.no_grad():
    a = m(x).logits
    b = m(x).logits
    f = m(x_fut).logits
    f2 = m(x_fut).logits
ruido = (a[:, :64] - b[:, :64]).abs()
ruido_f = (f[:, :64] - f2[:, :64]).abs()
fut = (a[:, :64] - f[:, :64]).abs()
por_pos = fut.amax(dim=(0, 2))
ruido_pos = torch.maximum(ruido, ruido_f).amax(dim=(0, 2))
n = fut.numel()
res = {
    "ck": ck, "determinista": det,
    "ruido_max_logp": float(ruido.max()), "ruido_fut_max_logp": float(ruido_f.max()),
    "ruido_max_p": float((a[:, :64].exp() - b[:, :64].exp()).abs().max()),
    "future_diff": float(fut.max()),
    "future_diff_p": float((a[:, :64].exp() - f[:, :64].exp()).abs().max()),
    "frac_cambia_ruido": float((ruido > 0).sum()) / n,
    "frac_cambia_futuro": float((fut > 0).sum()) / n,
    "frac_futuro_sobre_1e-6": float((fut > 1e-6).sum()) / n,
    "pos_max_futuro": int(por_pos.argmax()),
    "futuro_pos_56_63": [float(v) for v in por_pos[56:64]],
    "ruido_pos_56_63": [float(v) for v in ruido_pos[56:64]],
    "futuro_pos_0_7": [float(v) for v in por_pos[:8]],
    "pos_futuro_mayor_que_4x_ruido": int((por_pos > 4 * ruido_pos.clamp_min(1e-7)).sum()),
    "batch_logsumexp_err": float(a.logsumexp(dim=-1).abs().max()),
}
open(salida, "w").write(json.dumps(res, indent=2) + "\n")
print("DIAG149", json.dumps(res))
