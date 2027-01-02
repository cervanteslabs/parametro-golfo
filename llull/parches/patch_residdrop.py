"""Añade dropout residual (flag de config `resid_drop`, por defecto 0.0 = sin cambio) a la salida de atención y de FFN/MoE de cada bloque.

En eval no hace nada. Activación: --cfg-override '{"resid_drop": 0.03}'.
Uso: python3 patch_residdrop.py <dir con modeling_gen27.py>
"""
import sys

p = f"{sys.argv[1]}/modeling_gen27.py"
s = open(p).read()

old = "        lex_drop: float = 0.0,"
assert s.count(old) == 1, "firma lex_drop (aplica antes patch_lexdrop.py)"
s = s.replace(old, "        resid_drop: float = 0.0,      # dropout residual en entrenamiento (0 = off)\n" + old, 1)
old = "        self.lex_drop = lex_drop\n"
assert s.count(old) == 1
s = s.replace(old, old + "        self.resid_drop = resid_drop\n", 1)

old = "        a_out, v0_out = self._attention(z, cos, sin, v0, attn_mask)\n        x = x + a_out\n"
assert s.count(old) == 1, "attn residual"
s = s.replace(old, "        a_out, v0_out = self._attention(z, cos, sin, v0, attn_mask)\n        _rd = getattr(self, \"_resid_drop\", 0.0)\n        if _rd > 0.0 and self.training:\n            a_out = F.dropout(a_out, _rd, True)\n        x = x + a_out\n", 1)

old = "            return x + self.ffn(zn), v0_out, x.new_zeros((), dtype=torch.float32)\n"
assert s.count(old) == 1
s = s.replace(old, "            _f = self.ffn(zn)\n            if _rd > 0.0 and self.training:\n                _f = F.dropout(_f, _rd, True)\n            return x + _f, v0_out, x.new_zeros((), dtype=torch.float32)\n", 1)

old = "        extra, bal = self._route_moe(zn, tok_bal_w=tok_bal_w)\n        return x + out + extra, v0_out, bal\n"
assert s.count(old) == 1
s = s.replace(old, "        extra, bal = self._route_moe(zn, tok_bal_w=tok_bal_w)\n        if _rd > 0.0 and self.training:\n            return x + F.dropout(out + extra, _rd, True), v0_out, bal\n        return x + out + extra, v0_out, bal\n", 1)
open(p, "w").write(s)
print("resid_drop patched")
