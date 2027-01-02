# DPCNet 5:1 para Parámetro Golfo

Propuesta híbrida subcuadrática (**10 capas DPCNet + 2 capas Softmax RoPE GQA-4** en las capas `5` y `10`, proporción `5:1`) con **93.974.178** parámetros totales y activos, embeddings compartidos y **18× menos KV-cache** que el baseline GPT-98M (`2.048 B/tok` en BF16 frente a `36.864 B/tok`, más `14,76 MB` de estado recurrente fijo `O(1)`).

## Arquitectura

Cada capa **DPCNet** (`W = 0`, estrictamente `O(1)` en memoria) suma tres ramas paralelas causales antes del bloque `SwiGLU`:

1. **Rama A — DeltaProduct `R = 2` (3/4 de las cabezas, 9 cabezas × `p = 64`):** convolución causal corta `Conv1D(k = 4)` seguida de dos reflexiones Householder encadenadas por token mediante kernels WY fusionados en Triton (`kernels_dpcnet.py`).
2. **Rama B — Reflexiones diagonales unitarias (1/4 de las cabezas, `d / 4 = 192` canales):** transición multiplicativa causal `s_t = (1 - 2·σ(5·b_t))·s_{t-1}` con coste `O(d)` para seguimiento exacto de estado/paridad.
3. **Rama C — Caché asociativa PKM verificada (`LRU-816`):** direccionamiento Product-Key ortogonal fijo (`64 × 64`) con escritura diferida regulada por reloj (`hardsigmoid`), firma DCT de 32 dimensiones para verificación de lectura y abstención automática en ausentes.

Las capas `5` y `10` usan atención causal **Softmax RoPE con GQA-4** (`12` cabezas Q, `4` cabezas KV, `head_dim = 64`).

## Presupuesto de cómputo (Minigolfo)

| Concepto | Valor |
|---|---:|
| Parámetros totales / activos | `93.974.178` / `93.974.178` |
| Tokens de entrenamiento (semilla `101`) | `499.968.000` (`7.812` pasos × `64` × `1.000`) |
| FLOPs aproximación `6·N·D` | `2,8190 × 10¹⁷` |
| **FLOPs exactos (todas las ops)** | **`2,9635 × 10¹⁷`** (`≤ 3,0 × 10¹⁷`) |
| Estado recurrente fijo DPCNet (10 capas) | `14.759.000` bytes (`14,08 MiB`) |
| KV-cache GQA-4 (2 capas, BF16) | `2.048 B/tok` (`18×` menor que MHA 12L) |
| Hardware (1× H100 80 GB HBM3) | `~0,70 GPU·h` entrenamiento (`~200k tok/s`; `1,09 GPU·h` con `eval_carried`), `31,2 GB` VRAM pico |

El cómputo exacto contabiliza `6·N` más `3×` el forward de `Conv1D(k=4)`, los productos WY `R=2`, el direccionamiento y proyección PKM-816 en las 10 capas DPCNet y la atención causal `2·T·d` en las 2 capas GQA-4 (`exact_flops_per_token` en `train.py`).

## Resultados en Minigolfo (semilla 101)

### Evaluación oficial `lm_eval 0.4.13` sobre `ck_100` (600 documentos, `prefix_token_id=1`, sin `--limit`)

| Configuración | ES | CA | GL | EU | **Ponderado** | Δ vs GPT-98M (`1,1688`) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline GPT-98M (`500 M` tok) | 1,0491 | 1,1735 | 1,2297 | 1,3424 | **1,1688** | — |
| **DPCNet 5:1 `ck_100` (`lm_eval` FP32)** | **1,0184** | **1,1344** | **1,1995** | **1,3126** | **1,1367** | **−0,0321 (−2,75 %)** |
| **DPCNet 5:1 `ck_100` (`lm_eval` BF16)** | **1,0187** | **1,1346** | **1,1995** | **1,3126** | **1,1368** | **−0,0320 (−2,74 %)** |

### Evolución de los 5 cortes (evaluador interno `reset_1000` sin solapamiento de última ventana)

En la corrida original solo se guardaron los pesos del corte final (`ck_100`), por lo que los cortes intermedios provienen del evaluador `reset_1000` ejecutado durante el entrenamiento (más estricto que `lm_eval` al no reutilizar contexto previo en la última ventana parcial). Al replicar con `dpcnet_5to1/train.py`, el script exporta automáticamente los cinco checkpoints (`ck_010`..`ck_100`) en formato Hugging Face.

| Corte | Tokens | ES | CA | GL | EU | DPCNet 5:1 (`reset_1000`) | GPT-98M | Δ vs GPT-98M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `10 %` | 50 M | 1,3365 | 1,5023 | 1,5736 | 1,7458 | **1,4989** | 1,8543 | −0,3554 |
| `25 %` | 125 M | 1,1942 | 1,3427 | 1,4113 | 1,5602 | **1,3405** | 1,4128 | −0,0723 |
| `50 %` | 250 M | 1,1048 | 1,2331 | 1,2994 | 1,4302 | **1,2344** | 1,2650 | −0,0306 |
| `75 %` | 375 M | 1,0490 | 1,1695 | 1,2358 | 1,3575 | **1,1721** | 1,1976 | −0,0255 |
| `100 %` | 500 M | 1,0267 | 1,1422 | 1,2065 | 1,3231 | **1,1451** | 1,1688 | −0,0237 |

Con estado continuo por documento sin reiniciar entre ventanas (`carried_state`), `ck_100` alcanza **`1,1273 BPB`** (`ES 1,0117 · CA 1,1223 · GL 1,1870 · EU 1,3037`).

## Replicar entrenamiento y evaluación

Desde la raíz del repositorio (con el entorno indicado en `AGENTS.md`):

```bash
# Entrenar minigolfo (1 GPU con 40+ GB, ej. H100/A100; ajustar --microbatch a 8 o 16 en GPUs de 24 GB)
python dpcnet_5to1/train.py --etapa minigolfo --microbatch 32 --salida resultados/dpcnet_5to1

# O con múltiples GPUs (DDP)
torchrun --nproc_per_node=4 dpcnet_5to1/train.py --etapa minigolfo --microbatch 8 --salida resultados/dpcnet_5to1

# Evaluar el checkpoint final con el comando oficial
lm_eval --model hf \
  --model_args pretrained=resultados/dpcnet_5to1/ck_100,trust_remote_code=True,prefix_token_id=1 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size 8 --output_path resultados/lm_eval_dpcnet_5to1_ck100
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/lm_eval_dpcnet_5to1_ck100
```

## Pruebas unitarias

```bash
python -m unittest discover -s dpcnet_5to1 -p "test_*.py" -v
```

Comprueba presupuesto de FLOPs, recuento exacto de parámetros, causalidad, equivalencia streaming (`use_cache=True`), longitudes arbitrarias y guardado/carga Hugging Face en BF16.
