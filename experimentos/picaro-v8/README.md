# Picaro V8 (`picaro-v8`) — Adaptación documental en tiempo de prueba (`DT-CLDA`), copia morfológica con huecos (`GBMC`), refinador competitivo 2L (`EG-CLR V2`) y mezcla interna de rutas MoE (`Inner3`)

Este experimento extiende **`picaro-v7-2027`** (`#302/#303`, `0,9370 BPB`, construido sobre el tronco congelado **`picaro-v6-s101`** `#290/#291`, `0,9393 BPB`) **sin reentrenar el backbone**, agotando de forma limpia y medida mediante `FlopCounterMode` el presupuesto restante bajo `3,0 × 10¹⁷` FLOPs (`2,9915 × 10¹⁷` totales, `+0,85 PF` de margen).

## Protocolo estricto de datos, causalidad y FLOPs

- **Cortes `ck_010..ck_075`:** idénticos bit a bit a `picaro-v6-s101` / `picaro-v7-2027` (`75.840 / 189.600 / 379.200 / 500.000` filas de prefijo estricto, `0` filas adicionales de calibración).
- **Corte `ck_100`:** continuación secuencial estricta de la época 2 sobre las mismas **4.000 filas consecutivas `[258.400, 262.400)`** (`filas_repetidas = 262.400`, `500.000` filas distintas en orden), todas ellas dentro del tramo 4 (`[249.600, 312.000)`), vistas una sola vez en época 1 hace >10.400 pasos.
- **Cero auto-aciertos durante la calibración:** toda la validación cruzada de 4 pliegues consulta tablas estrictamente excluyentes del tramo 4 (`L4`, `hdcm_no_L4`, `prefijo_500000_no_L4`). Al empaquetar, se sustituyen sin pasos adicionales por las tablas causales completas `[0, 500.000)` (`R`, `hdcm_R`, `prefijo_500000`).
- **Contabilidad conservadora de FLOPs (medida con `torch.utils.flop_counter.FlopCounterMode`):**
  - Tronco base `picaro-v6-s101`: `297,2180 PF`
  - Caché forward compartida sobre `[258.400, 262.400)` (`4.000` filas): `0,5225 PF`
  - `HDCM-Fusion` + `OGRD-Phrase` (4-fold CV): `0,0088 PF`
  - `DT-CLDA` (4 pliegues × 3 épocas, `2,94M` FLOPs/tok medidos): `0,1062 PF`
  - `CBPR` *(ablación rechazada, incluida conservadoramente en el total)*: `0,1008 PF`
  - `EG-CLR V2` (2 capas `d_r=64`, 4 pliegues × 5 épocas, `49,88M` tokens activos × `24,01M` FLOPs/tok medidos): `1,1977 PF`
  - **Total declarado:** **`2,9915 × 10¹⁷` FLOPs ≤ `3,00 × 10¹⁷`** (`+0,846 PF` de margen).

## Escalera de ablaciones y resultados oficiales FP32 (`bpb_heldout v1.2`)

| Variante (`ck_100`) | OOF 4-fold (sin tramo 4) | ES | CA | GL | EU | **BPB oficial** | Δ vs V6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `picaro-v6-s101` (`#291`, base) | `0,94840` *(con frases)* | `0,8583` | `0,9315` | `0,9874` | `1,0609` | `0,9393` | — |
| `+ HDCM-Fusion + OGRD-Phrase` | `0,94706` (`−1,91 mBPB`) | `0,8574` | `0,9309` | `0,9860` | `1,0593` | `0,9382` | `−1,07 mBPB` |
| `+ EG-CLR V1` (`picaro-v7-2027`, `#303`) | `0,94599` (`−1,07 mBPB`) | `0,8565` | `0,9299` | `0,9844` | `1,0578` | `0,9370` | `−2,25 mBPB` |
| **`+ DT-CLDA` (`−0,264`) + `GBMC/5×in-doc` + `EG-CLR V2` 4-fold (`−1,301`, 1-pass)** | **`0,94549`** *(1 pliegue)* | `0,8560` | `0,9293` | `0,9838` | `1,0572` | **`0,9364`** | **`−2,85 mBPB`** |
| **`+ Inner3` mezcla interna de 3 rutas MoE (`0,00 PF`, `#304/#307`, `picaro-v8`)** | — | **`0,8557`** | **`0,9288`** | **`0,9832`** | **`1,0567`** | **`0,9360`** | **`−3,26 mBPB`** |

## Qué no funcionó (descartado por compuerta de validación 4-fold)

1. **`OGRD-Phrase V2` (límites ampliados `bpe_pen ∈ [-14, 0]`, `cnt_pow ∈ [0, 1,6]` + bono causal intra-documento `indoc_bonus`):**
   - Aunque el `39,66 %` de los `7,56M` candidatos de frases ya había aparecido antes en el mismo documento, el parámetro `indoc_b` convergió a valor **negativo (`−1,4914`)**: `CopyAbstain` ya cubre bien las repeticiones dentro del documento, de modo que la memoria de frases aporta sobre todo en tokens *nuevos* para el documento.
   - Ganancia OOF 4-fold: `0,947063 → 0,947054` (`−0,009 mBPB`, `4/4` idiomas, `multi_hit_follow = 34,73 %`), por debajo del umbral de `0,05 mBPB` → descartado en favor de `OGRD-Phrase` de V7.
2. **`CBPR` — Reranker de paridad bidireccional causal (`Skip-2` + `Retro-1` sobre `Top-32`, `196.710` params, `0,0650 PF` medidos):**
   - Verificado con `fut_diff = 0,0` y `lse_err = 2,38e-07`, pero una vez aplicada la pila `HDCM + OGRD + DT-CLDA`, la ganancia OOF 4-fold fue solo `0,946793 → 0,946784` (`−0,009 mBPB`, `4/4` idiomas), muy por debajo del umbral de `0,05 mBPB` → descartado para evitar latencia sin beneficio neto.
3. **Mezcla externa de 3 rutas (`Outer3`) frente a mezcla interna (`Inner3`) sobre la pila V8:**
   - En un diagnóstico controlado sobre 16 filas secuenciales del tramo 4 (`0` filas de examen), mezclar las 3 rutas MoE (`0,5·top-6 + 0,25·6→7 + 0,25·top-7`, receta de `@VictorUceda` `#304/#307`) fuera de toda la pila (`Outer3`) dio `−0,366 mnat` con coste `3×`, mientras que mezclarlas **dentro de `_base_dist_full_v6` (`Inner3`)** dio **`−0,428 mnat` (+17 % de ganancia)** ejecutando `r3..r7`, `HDCM`, `OGRD`, `DT-CLDA`, `GBMC` y `EG-CLR V2` una sola vez.
4. **Ablaciones negativas heredadas de V7 (`MASM`, `MTS`, HMM de 6 estados sobre `HDCM`):** se mantienen descartadas (`+0,03..+0,50 mBPB` en `MASM`, `+0,005 mBPB` en `MTS`, `−0,011 mBPB` en HMM de 6 estados).

## Archivos principales

- `v8_modules.py`: implementación unificada de `compute_indoc_cohort_features`, `banded_gapped_alignment` / `extract_gbmc_cohort_features` (`GBMC`), `OGRDPhraseV2Module`, `DTCLDAModule` (resolución exacta `C=64` + `PE-Gate`), `CBPRModule` y `EGCLRV2Module` / `EGCLRV2Ensemble` (2 capas `d_r=64`, 18 canales, conservación exacta de `LSE`).
- `train_v8_post.py`: verificación unitaria exacta de `DT-CLDA` y `CBPR`, caché de cohorte V8 y validación cruzada de 4 pliegues con medición directa mediante `FlopCounterMode`.
- `package_v8.py`: empaquetado autocontenido en Hugging Face (`modeling_picaro_v8.py`, bucle per-experto FP32 ordenado `13,7×` más rápido + `Inner3`, 3 shards `< 5 GB`).
- *(Reutiliza `hdcm_tables_v7.py`, `phrase_no_l4_v7.py`, `v7_modules.py` y `train_v7_post.py` de `experimentos/picaro-v7-2027/`.)*

## Reproducción

```bash
# 1. Validación cruzada 4-fold de DT-CLDA, CBPR y EG-CLR V2 sobre la caché [258400, 262400) de V7
python train_v8_post.py --v7-post-dir v7_post --cache-dir mmap_cache --out-dir v8_post --skip-ogrd-v2

# 2. Empaquetado autocontenido (3 shards < 5 GB) y evaluación oficial FP32
python -m lm_eval --model hf --model_args pretrained=PICARO_V8/ck_100,prefix_token_id=1,dtype=float32,trust_remote_code=True --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks --batch_size 16
```
