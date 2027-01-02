"""Adaptación de la inferencia de #267. Conserva entrenamiento, tablas y pesos."""
import hashlib
from pathlib import Path
import argparse

ORIGINAL="9d2e1c4e34b3b51a3b02d75178c9ac00ad98a11e41899af65b1954c1b6bab2d3"

def compacto(s):
    if hashlib.sha256(s.encode()).hexdigest()!=ORIGINAL:
        raise ValueError("Se esperaba exactamente modeling_w7ngj.py de #267")
    i=s.index("                w_u_sel = self.w_up[top_idx]")
    j=s.index("            else:",i)
    s=s[:i]+'''                # Paola: FP32 por bloques. Evita reunir dos tensores de ~2 GB por fila.
                parts = []
                for off in range(0, n_tok, 128):
                    sl = slice(off, off+128)
                    ids_exp = top_idx[sl]
                    mid = torch.einsum("nd,nkhd->nkh", x[sl].float(), self.w_up[ids_exp].float())
                    mid = apply_spline_kan7(mid, self.moe_spline_coeff)
                    sel = torch.einsum("nkh,nkdh->nkd", mid, self.w_down[ids_exp].float())
                    parts.append((sel * top_w[sl].float().unsqueeze(-1)).sum(dim=1).to(x.dtype))
                out = torch.cat(parts,dim=0)
''' + s[j:]
    needle="        lp, x_final, mix = w7_dist_full(self, input_ids)"
    if s.count(needle)!=1: raise ValueError("forward distinto")
    return s.replace(needle,'''        if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= 1000:
            raise ValueError("Ventana fuera de 1..1000")
        if input_ids.size(0)>1:
            # Llamada explícita al padre: evita aplicar dos veces el filtro de la subclase.
            lp=torch.cat([Gen27W7NGJForCausalLM.forward(self,row.contiguous()).logits
                          for row in input_ids.split(1)],dim=0)
            loss = None if labels is None else F.nll_loss(
                lp[:,:-1].reshape(-1,lp.size(-1)),labels[:,1:].reshape(-1))
            return CausalLMOutput(logits=lp,loss=loss)
        lp, x_final, mix = w7_dist_full(self, input_ids)''')

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("raiz",type=Path)
    args=a.parse_args()
    for c in ("010","025","050","075","100"):
        p=args.raiz/("ck_"+c)/"modeling_w7ngj.py"
        out=compacto(p.read_text(encoding="utf8"))
        p.write_text(out,encoding="utf8",newline="\n")
