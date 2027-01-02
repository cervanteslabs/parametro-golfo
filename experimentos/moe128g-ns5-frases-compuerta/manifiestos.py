"""Rehace receta/scores/manifest-ck_*.json y la segunda columna de PINS con NUESTROS resultados de lm-eval (formato de la #284).

Uso: python manifiestos.py CARPETA_EXPERIMENTO REPO_PARAMETRO_GOLFO EVAL_REF RESULTADOS_INSTANCIA
Así, `montar_kit.py --out KIT` y `verify_release.py --kit KIT --results . --fits .` comprueban de punta a punta nuestra exportación.
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

E, repo, ref, R = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
WEIGHTS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
EXAM = ("evals/bpb_heldout/tools/bpb_ponderado.py", "evals/bpb_heldout/data/manifest.json", "evals/bpb_heldout/tasks/bpb_data.py",
        "evals/bpb_heldout/tasks/spanislm_bpb_heldout.yaml", "evals/bpb_heldout/tasks/spanislm_bpb_es.yaml",
        "evals/bpb_heldout/tasks/spanislm_bpb_ca.yaml", "evals/bpb_heldout/tasks/spanislm_bpb_gl.yaml",
        "evals/bpb_heldout/tasks/spanislm_bpb_eu.yaml")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


exam = {}
for rel in EXAM:
    b = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{rel}"], check=True, capture_output=True).stdout
    exam[Path(rel).name] = sha_bytes(b)
torch_v = next(l.split("==")[1] for l in (R / "pip_freeze.txt").read_text().splitlines() if l.startswith("torch=="))
pins = {}
for cut in CUTS:
    raw_path = E / f"results_{cut}.json"
    raw = raw_path.read_bytes()
    r = json.loads(raw)
    assert r["config"]["model_args"]["prefix_token_id"] == 1 and str(r["config"]["batch_size"]) == "2"
    by = {l: r["results"][f"spanislm_bpb_{l}"]["bits_per_byte,none"] for l in WEIGHTS}
    man = {"inputs": {"model": json.loads((E / "receta/assets" / cut / "hashes.json").read_text()), "exam": exam,
                      "batch": 2, "device": "cuda", "smoke": False, "lm_eval": r["lm_eval_version"],
                      "transformers": r["transformers_version"], "torch": torch_v},
           "smoke": False, "result": f"results_{cut}.json", "sha256": sha_bytes(raw),
           "weighted_bpb": sum(WEIGHTS[k] * v for k, v in by.items()), "by_language": by,
           "official": (R / "eval" / cut / "BPB.txt").read_text().strip()}
    (E / "receta/scores" / f"manifest-{cut}.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    pins[cut] = sha_bytes(raw)
    print(cut, round(man["weighted_bpb"], 6), pins[cut][:12])
def fuente(rel):
    if rel == "assets/tokenizer.json":
        return E.parents[1] / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    if rel.startswith("scores/"):
        return E / "receta/scores" / ("manifest-" + Path(rel).name)
    return E / "receta" / rel


checks = json.loads((E / "receta/checks.json").read_text())
for rel in checks:
    checks[rel] = sha_bytes(fuente(rel).read_bytes())
(E / "receta/checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
vr = (E / "verify_release.py").read_text()
for cut in CUTS:
    vr, n = re.subn(rf'("{cut}": \("[0-9a-f]{{64}}",\n\s+")[0-9a-f]{{64}}(")', rf"\g<1>{pins[cut]}\g<2>", vr, count=1)
    assert n == 1, cut
vr = vr.replace('"""Verify the published 0.940893 Minigolfo evidence without running model code."""',
                '"""Verify the published Minigolfo evidence without running model code (PINS: moe128g-ns5-frases-compuerta)."""')
(E / "verify_release.py").write_text(vr)
print("manifiestos y PINS actualizados")
