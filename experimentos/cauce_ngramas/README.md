# Cauce + memoria condicional de n-gramas (N-gram PLE y Engram)

Dos variantes sobre **Cauce Expertos** (#52 de @EduardGilM, 1,0376 BPB) que añaden memoria condicional de 2-gramas y 3-gramas con canonicalización determinista del tokenizador oficial (`spanislm-16k-baseline`) y doble hashing (`49157, 49169` para bigramas; `49171, 49177` para trigramas):

- **`ple` (N-gram PLE):** embeddings de n-gramas (`ple_dim=48`) con compuerta por capa.
- **`engram` (Engram):** memoria condicional de n-gramas inyectada en las capas 1 y 5 (`ngram_head_dim=32`).

## Resultados en Parámetro Minigolfo (`< 3 × 10¹⁷` FLOPs, semilla 101)

Evaluación oficial `spanislm_bpb_heldout` v1.2 (`prefix_token_id=1`, `0,40 ES + 0,20 CA + 0,20 GL + 0,20 EU`), 1× RTX 5090:

| Run | Parámetros (activos) | FLOPs exactos | 10 % | 25 % | 50 % | 75 % | **100 % (BPB ↓)** | Δ vs baseline | Horas GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline denso | 97,6 M (97,6 M) | 2,929e17 | 1,8543 | 1,4128 | 1,2650 | 1,1976 | **1,1688** | — | 2,52 *(4×3090)* |
| Cauce Expertos (#52) | — | — | — | — | — | — | **1,0376** | -0,1312 | — |
| **`cauce_ple_s101`** | 121,2 M (94,7 M) | 2,965e17 | 1,2528 | 1,1678 | 1,1216 | 1,0829 | **1,0344** | **-0,1344** | 1,30 |
| **`cauce_engram_s101`** | 122,3 M (95,7 M) | 2,949e17 | 1,2485 | 1,1640 | 1,1214 | 1,0833 | **1,0347** | **-0,1341** | 1,35 |

### Desglose por idioma (`ck_100`)

| Run | ES | CA | GL | EU | **Ponderado** |
|---|---:|---:|---:|---:|---:|
| `cauce_ple_s101` | 0,9322 | 1,0325 | 1,0876 | 1,1876 | **1,0344** |
| `cauce_engram_s101` | 0,9309 | 1,0311 | 1,0890 | 1,1915 | **1,0347** |

## Reproducción

```bash
python experimentos/cauce_ngramas/train.py --modo ple --semilla 101 --salida resultados/cauce_ngramas/cauce_ple_s101
python experimentos/cauce_ngramas/train.py --modo engram --semilla 101 --salida resultados/cauce_ngramas/cauce_engram_s101
```

Los 5 cortes de evaluación (`ck_010` a `ck_100`), `resumen.json` y `log.jsonl` de ambos runs están en `resultados/`.
