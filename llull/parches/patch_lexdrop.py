"""Añade dropout por tabla a la memoria léxica lex_v4/v5 (flag de config `lex_drop`, por defecto 0.0 = sin cambio).

En entrenamiento, para cada token y cada tabla k, anula la salida de esa tabla con probabilidad p y
escala el resto por 1/(1-p). Afecta a la inyección de capa 0 y a la PLE (las dos usan lex_raw_parts).
En eval (model.eval()) no hace nada. Activación: --cfg '{"lex_drop": 0.1}'.

Uso: python3 patch_lexdrop.py <dir con modeling_gen27.py>
"""
import sys

p = f"{sys.argv[1]}/modeling_gen27.py"
s = open(p).read()

old = "        lex_ple_rank: int = 0,"
assert s.count(old) == 1, "firma lex_ple_rank"
s = s.replace(old, "        lex_drop: float = 0.0,        # dropout por tabla léxica en entrenamiento (0 = off)\n" + old, 1)

old = "        self.lex_ple_rank = lex_ple_rank\n"
assert s.count(old) == 1, "asignación lex_ple_rank"
s = s.replace(old, old + "        self.lex_drop = lex_drop\n", 1)

old = "            lex_raw_parts = [rms_norm(tbl(ix)) for tbl, ix in zip(self.lex_v4_embs, all_idxs[: c.lex_v4_tables])]\n"
assert s.count(old) == 1, "lex_raw_parts"
s = s.replace(old, old + """            if self.training and getattr(c, "lex_drop", 0.0) > 0.0:
                keep = 1.0 - c.lex_drop
                m_lex = (torch.rand(ids.shape[0], ids.shape[1], c.lex_v4_tables, device=ids.device) < keep)
                m_lex = m_lex.to(lex_raw_parts[0].dtype) / keep
                lex_raw_parts = [p_k * m_lex[..., k : k + 1] for k, p_k in enumerate(lex_raw_parts)]
""", 1)

open(p, "w").write(s)
print("lex_drop patched")
