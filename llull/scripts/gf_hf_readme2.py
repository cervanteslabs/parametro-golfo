"""Write a generic llull-vN README (per-checkpoint BPB) + run metadata to the HF repo; print the final commit sha.
Usage: gf_hf_readme2.py RUN REPO TAG NAME BASE_TEXT OV_JSON SEED"""
import sys, os
from huggingface_hub import HfApi
run, repo, tag, name, base, ov, seed = sys.argv[1:8]
rows, header = [], ""
for c in ("010", "025", "050", "075", "100"):
    p = f"/workspace/eval_{tag}_ck{c}/tabla_bpb.md"
    if os.path.exists(p):
        lines = [l for l in open(p, encoding="utf-8").read().splitlines() if l.startswith("|")]
        if not header and len(lines) >= 2: header = lines[0] + "\n" + lines[1]
        rows += [l for l in lines if f"ck_{c}" in l]
readme = f"""---
language: [es, ca, gl, eu]
license: apache-2.0
tags: [parametro-golfo, minigolfo]
---
# minigolfo-{name}-s{seed}

`{name}`: envío de Parámetro Minigolfo (CervantesLabs) de Greg3001. Primeras 500.000 filas del dataset común, en orden (las repeticiones se declaran en el envío); ≤ 3 × 10¹⁷ FLOPs; ventana fija de 1.000 tokens.

{base} Override sobre el preset: `{ov}` · semilla `{seed}`.

Código: https://github.com/Greg3001/parametro-golfo/tree/llull/llull

## BPB oficial (lm-eval, max_length=1000, FP32)

{header}
{chr(10).join(rows)}

Cada carpeta `ck_XXX` es un modelo de Hugging Face con su código (`trust_remote_code=True`) y el tokenizador oficial.
"""
api = HfApi()
api.upload_file(path_or_fileobj=readme.encode(), path_in_repo="README.md", repo_id=repo, repo_type="model", commit_message=f"{name}: README")
for f in ("receta.json", "resumen.json", "log.jsonl"):
    p = os.path.join(run, f)
    if os.path.exists(p):
        api.upload_file(path_or_fileobj=p, path_in_repo=f, repo_id=repo, repo_type="model", commit_message=f"{name}: {f}")
sha = api.model_info(repo).sha
print("HF_FINAL", repo, sha, flush=True)
