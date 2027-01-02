#!/usr/bin/env bash
# Run in the research container, from the official repo root. One stage per call.
# This script has no billing controls. Set an external absolute deadline first.
set -euo pipefail
stage=${1:?choose cache, tables, prefix, primary, control, or pack}
exp="experimentos/joint-ns5-s101"
base=${RESEARCH_ROOT:-resultados/joint-ns5-s101}
cache=${MINIGOLFO_CACHE:-resultados/joint-ns5-s101/datos}
seed=${SEED:-101}
run="$base/s$seed"
tables="$base/tables"
[[ "$seed" =~ ^[0-9]+$ && -f "$exp/train_w7ng.py" ]] || exit 2
if [[ -z "${STAGE_DEADLINE_UNIX:-}" || ! "$STAGE_DEADLINE_UNIX" =~ ^[0-9]+$ ]]; then
    echo "Missing STAGE_DEADLINE_UNIX. Set an explicit Unix deadline before calling stages.sh." >&2
    exit 2
fi
# The wrapper must ALSO kill this entire process group at the same deadline.
remain=$(( STAGE_DEADLINE_UNIX - $(date +%s) ))
(( remain > 10 )) || exit 2
train=(python -u "$exp/train_w7ng.py" --cache-dir "$cache" --ngram-dir "$tables"
       --preset alberti_v4_b_moe128g --seed "$seed" --max-rows 765000 --wrap-rows 500000
       --batch 64 --micro 32 --cuts 10,25,50,75,100 --ademamix --ema-rate 0.0020
       --expert-ns-iters 5 --ngram-net-w 0.5 --snapshot-seconds 300)
case "$stage" in
cache)
  PYTHONPATH="$exp" python - <<'PY'
import os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from modeling_w7ngj import _grouped_mm_fn
from train_w7ng import DATA_REPO, DATA_REV, SHARD_SHAS, ensure_shard_cache, ensure_tokenizer, sha256_file
assert torch.cuda.is_available()
fn = _grouped_mm_fn()
assert fn is not None
x = torch.ones(32, 16, device='cuda', dtype=torch.bfloat16, requires_grad=True)
w = torch.ones(2, 16, 16, device='cuda', dtype=torch.bfloat16, requires_grad=True)
y = fn(x, w.transpose(-1, -2), offs=torch.tensor([16,32], device='cuda', dtype=torch.int32))
y.backward(torch.ones_like(y))
assert x.grad is not None and w.grad is not None
cache = Path(os.environ.get("MINIGOLFO_CACHE", "resultados/joint-ns5-s101/datos"))
tok_json = ensure_tokenizer(cache)
tok_f, lang_f, wiki_f, rows = ensure_shard_cache(cache)
assert rows == 500000 and tok_f.stat().st_size == rows * 1001 * 2
assert lang_f.stat().st_size == wiki_f.stat().st_size == rows
# Full provenance verification against pinned Parquet SHA and contents
pq_path = Path(hf_hub_download(DATA_REPO, "data/train-00000-of-00004.parquet",
                               repo_type="dataset", revision=DATA_REV))
got_sha = sha256_file(pq_path)
assert got_sha == SHARD_SHAS[0], f"Parquet SHA mismatch: {got_sha}"
tbl = pq.read_table(pq_path, columns=["tokens", "lang", "source"])
ref_tok = tbl.column("tokens").combine_chunks().flatten().to_numpy().reshape(-1, 1001).astype(np.uint16)
assert ref_tok.shape == (500000, 1001)
lmap = {"es": 0, "ca": 1, "gl": 2, "eu": 3}
ref_lang = np.array([lmap[str(l).lower()] for l in tbl.column("lang").combine_chunks().to_pylist()], dtype=np.int8)
ref_wiki = np.array([1 if "wiki" in str(s).lower() else 0 for s in tbl.column("source").combine_chunks().to_pylist()], dtype=np.uint8)
got_tok = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(rows, 1001))
got_lang = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(rows,))
got_wiki = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(rows,))
assert np.array_equal(got_tok, ref_tok), "Cached tokens mismatch pinned Parquet!"
assert np.array_equal(got_lang, ref_lang), "Cached lang mismatch pinned Parquet!"
assert np.array_equal(got_wiki, ref_wiki), "Cached wiki mismatch pinned Parquet!"
assert int(got_tok.min()) >= 0 and int(got_tok.max()) < 16384
assert set(np.unique(got_lang).tolist()) == {0, 1, 2, 3}
assert set(np.unique(got_wiki).tolist()) == {0, 1}
print("Ready & verified provenance:", torch.__version__, torch.cuda.get_device_name(),
      rows, "tok_range", int(got_tok.min()), int(got_tok.max()),
      "lang_counts", np.bincount(got_lang).tolist(),
      "wiki_counts", np.bincount(got_wiki).tolist(), flush=True)
PY
  ;;
tables)
  # Pass a subset as argument 2 to build and commit in independent groups.
  sets=${2:-S1,S2,S3,S4,S5,S6,S7,S8,L0,L1,L2,L3,L4,R}
  python -u "$exp/tablas_gpu.py" --tokens "$cache/shard_0_tokens.uint16" --salida "$tables" --juegos "$sets"
  for name in ${sets//,/ }; do
    [[ -s "$tables/$name.pt" && -s "$tables/$name.json" ]] || exit 1
  done
  ;;
prefix)
  last=${2:-7813}
  [[ "$last" =~ ^[0-9]+$ ]] && ((last >= 1 && last <= 7813)) || exit 2
  "${train[@]}" --out "$run/prefix" --stop-at-step "$last"
  ;;
primary|control)
  fork="$run/prefix/_resume"
  [[ -s "$fork/state.pt" && -s "$fork/state.json" ]] || exit 1
  python -c 'import json,sys; assert json.load(open(sys.argv[1]))["step"] == 7813' "$fork/state.json"
  floor=0
  if [[ "$stage" == primary ]]; then floor=0.18; fi
  "${train[@]}" --out "$run/$stage" --fork-from "$fork/state.pt" --repeat-memory-dropout-floor "$floor"
  ;;
pack)
  arm=${2:?choose primary or control}
  [[ "$arm" == primary || "$arm" == control ]] || exit 2
  dst="$run/packed-$arm"
  # This is the plain EMA model before any final interpolation or postprocessing.
  [[ -s "$run/$arm/resumen.json" && ! -e "$dst" ]] || exit 1
  python "$exp/empaqueta_ngj.py" --run "$run/prefix" --tablas "$tables" --salida "$dst" --cortes ck_010,ck_025,ck_050
  python "$exp/empaqueta_ngj.py" --run "$run/$arm" --tablas "$tables" --salida "$dst" --cortes ck_075,ck_100
  cp "$run/$arm/resumen.json" "$dst/resumen.json"
  ;;
*) echo "Unknown stage" >&2; exit 2 ;;
esac
