# Picaro V7 (`picaro-v7-2027`) — Post-entrenamiento sin reentrenar el tronco (`HDCM-Fusion` + `OGRD-Phrase` + `EG-CLR`)

Este experimento parte del tronco congelado y verificado de **`picaro-v6-s101`** (`#290/#291`, `0,9393 BPB`, `2,9722 × 10¹⁷` FLOPs, `Clean-CLB S=2 + B=48/NS-5` + memoria conjunta `r3..r7` + interpolación `80/20` + memoria de frases + DFA UTF-8) y evalúa de forma controlada y validada por pliegues cuatro técnicas de post-entrenamiento en espacio de pesos, memoria y salida sobre el margen de FLOPs restante (`+2,78 PF` disponibles bajo `3,0 × 10¹⁷`).

## Protocolo estricto de datos, causalidad y FLOPs

- **Cortes `ck_010..ck_075`:** idénticos bit a bit a `picaro-v6-s101` (`75.840 / 189.600 / 379.200 / 500.000` filas de prefijo estricto, `0` filas adicionales de calibración).
- **Corte `ck_100`:** continuación secuencial estricta de la época 2 sobre las **4.000 filas consecutivas `[258.400, 262.400)`** (`filas_repetidas = 258.400 + 4.000 = 262.400`, `500.000` filas distintas en orden). Las 4.000 filas pertenecen íntegramente al tramo 4 (`[249.600, 312.000)`), vistas exactamente una vez en la época 1 hace >10.400 pasos.
- **Cero auto-aciertos durante la calibración:** todas las tablas consultadas durante la validación cruzada de 4 pliegues excluyen el tramo 4 (`L4`, `hdcm_no_L4`, `prefijo_500000_no_L4`). Tras fijar los pesos de los módulos aceptados, se sustituyen sin pasos extra por las tablas causales completas `[0, 500.000)` (`R`, `hdcm_R`, `prefijo_500000`).
- **Presupuesto total de FLOPs:** `2,97218e17` (tronco V6) `+ 1,3635e15` (pasada forward compartida sobre 4.000 filas + 512 filas MTS + CV 4 pliegues y ajuste final de `HDCM-Fusion`, `OGRD-Phrase` y `EG-CLR`, contando explícitamente todas las multiplicaciones matriciales de atención y proyección) = **`2,9858 × 10¹⁷` FLOPs ≤ `3,00 × 10¹⁷`** (`+1,42 PF` de margen).

## Escalera de ablaciones y resultados oficiales FP32 (`bpb_heldout v1.2`)

| Variante (`ck_100`) | OOF 4-fold (sin tramo 4) | ES | CA | GL | EU | **BPB oficial** | Δ vs V6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `picaro-v6-s101` (`#291`, base) | `0,95995` *(sin frases)* / `0,94840` *(con frases)* | `0,8583` | `0,9315` | `0,9874` | `1,0609` | `0,9393` | — |
| `+ HDCM-Fusion` (`5.973` params) + `OGRD-Phrase` (`20` esc.) | `0,94706` (`−0,57 − 1,34 = −1,91 mBPB`) | `0,8574` | `0,9309` | `0,9860` | `1,0593` | `0,9382` | `−1,07 mBPB` |
| **`+ EG-CLR` (`149.154` params, `picaro-v7-2027`)** | **`0,94599` (`−1,07 mBPB` extra, total `−2,98 mBPB`)** | **`0,8565`** | **`0,9299`** | **`0,9844`** | **`1,0578`** | **`0,9370`** | **`−2,25 mBPB`** |

## Qué no funcionó (descartado por compuerta de validación)

1. **Restauración de norma de Frobenius y mezcla multi-corte `MASM` sobre `{ck_100_ema, ck_100_raw, ck_075, ck_050}`:**
   - Con pesos `80/20` fijos, la restauración de norma de Frobenius empeoró frente al promedio euclídeo (`rho=0,5`: `+0,03 mBPB`; `rho=1,0`: `+0,07 mBPB`), y sustituir `blend50` por EMA puro empeoró `+0,50 mBPB` (`0,96617 → 0,96666`).
   - Al permitir peso de `ck_050` en `sparse_hash` (`lex_embs`/`engrams`), apareció un sesgo de recencia en filas vistas una vez: `ck_050` (paso `7.900`) dista solo `2.500` pasos del bloque `[258,4k..258,9k)` frente a `10.400` pasos en `ck_100`, creando una ganancia aparente de `−5,35 mBPB` por memoria residual de época 1 no transferible a texto nuevo. Se descartó `MASM` y se mantuvo la mezcla euclídea limpia `0,80·ck_100 + 0,20·ck_075`.
2. **`MTS` (contracción deadband de cola morfológica en `head.weight`):**
   - Mejor candidato de búsqueda (`lam=0,15, n0=150, c0=0`): `+0,005 mBPB` (`0/4` idiomas mejorados en la compuerta disjunta `[258.656..258.912)`). Descartado porque `MorphEmbed` ya regulariza la cola durante el preentrenamiento.
3. **HMM persistente de 6 estados encima del PoE de `HDCM-Fusion`:**
   - Aportó solo `−0,011 mBPB` OOF (`0,959379 → 0,959368`), por debajo del umbral mínimo de `0,05 mBPB`, por lo que se desactivó para mantener la inferencia más rápida y simple.

## Archivos principales

- `hdcm_tables_v7.py`: constructor determinista en GPU de `ng_df{3..7}`, `r2_sel`, `r8` y `c3..c6` (`0,00 PF`).
- `phrase_no_l4_v7.py`: índice de frases de aparición única excluyendo el tramo 4 para calibración sin auto-aciertos.
- `masm_v7.py`: diagnóstico y ablación negativa de mezcla en variedad `MASM`.
- `v7_modules.py`: implementación unificada de `MTS`, `HDCMFusionModule`, `OGRDPhraseModule` y `EGCLRModule`.
- `train_v7_post.py`: caché compartida de una pasada sobre `[258.400, 262.400)` y entrenamiento CV de 4 pliegues con propagación algebraica exacta y auditoría de FLOPs.
- `package_v7.py`: empaquetado autocontenido en Hugging Face (`modeling_picaro_v7.py`, 3 shards `< 5 GB`) y verificación PR `#149`.

## Reproducción

```bash
# 1. Construir tablas HDCM (no_L4 y R) y prefijo de frases sin tramo 4 (0 FLOPs)
python hdcm_tables_v7.py --tokens shard_0_tokens.uint16 --tok-json tokenizer.json --base-tables v6_joint_tables --out v7_hdcm_tables --which no_L4,R
python phrase_no_l4_v7.py --tok tokenizer.json --tokens-bin shard_0_tokens.uint16 --out v7_phrase_mem

# 2. Caché única sobre [258400, 262400) + CV 4 pliegues (HDCM-Fusion, OGRD-Phrase, EG-CLR)
python train_v7_post.py --v6-run PICARO_V6_JOINT_CLB_B48_NS5_s101 --masm-dir masm_v7 --v6-tables v6_joint_tables --hdcm-tables v7_hdcm_tables --phrase-dir v7_phrase_mem --cache-dir cache --out-dir picaro_v7_post --stage all

# 3. Empaquetado con tablas completas [0, 500k) y evaluación oficial FP32
python -m lm_eval --model hf --model_args pretrained=PICARO_V7_2027_FULL/ck_100,prefix_token_id=1,dtype=float32,trust_remote_code=True --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks --batch_size 16
```
