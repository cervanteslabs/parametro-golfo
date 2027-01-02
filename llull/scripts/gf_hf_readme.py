"""Write README (with per-checkpoint BPB rows) + run metadata to the HF repo; print final commit sha."""
import sys, glob, os
from huggingface_hub import HfApi
run, repo, tag, ov, seed = sys.argv[1:6]
rows, header = [], ""
for c in ("010", "025", "050", "075", "100"):
    p = f"/workspace/eval_{tag}_ck{c}/tabla_bpb.md"
    if os.path.exists(p):
        lines = [l for l in open(p, encoding="utf-8").read().splitlines() if l.startswith("|")]
        if not header and len(lines) >= 2: header = lines[0] + "\n" + lines[1]
        rows += [l for l in lines if f"ck_{c}" in l]
tbl = header + "\n" + "\n".join(rows)
readme = f"""---
language: [es, ca, gl, eu]
license: apache-2.0
tags: [parametro-golfo, minigolfo]
---
# minigolfo-llull-s{seed}

`llull` — envío de Parámetro Minigolfo (CervantesLabs) de Greg3001.
Primeras 500.000 filas del dataset común, en orden, sin filas repetidas; ≤ 3 × 10¹⁷ FLOPs; ventana fija de 1.000 tokens.

Parte de `alberti-v3` (Iznardo, PR #159, commit `140f9d5`). Override sobre el preset `alberti_v3`: `{ov}` · semilla `{seed}`.
Engram multicapa: idea de engram-moe-20m (hsilvosa, PR #124).

Cada carpeta `ck_XXX` es el checkpoint al XXX % del cómputo. Cargar con `trust_remote_code=True`.

## BPB en el examen (bpb_heldout)

{tbl}
"""
api = HfApi()
open(os.path.join(run, "README.md"), "w", encoding="utf-8").write(readme)
info = api.upload_folder(folder_path=run, repo_id=repo, repo_type="model",
                         allow_patterns=["README.md", "receta.json", "resumen.json", "log.jsonl", "proxy_eval.json"],
                         commit_message=f"llull seed {seed}: README + metadata")
print("HF_FINAL", repo, getattr(info, "oid", info), flush=True)
