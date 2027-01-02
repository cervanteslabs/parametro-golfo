# DPC-KAN-Pícaro (`dpc4_kan_rosa_2h`) · Minigolfo (`1,0205` BPB)

Arquitectura híbrida para **Minigolfo** (`≤ 3 × 10¹⁷` FLOPs, `500 M` tokens, semilla `101`) que fusiona tres líneas abiertas del proyecto:

1. **Tramontana / Pícaro** (`@ArthurOstapenko`, PR [#81](https://github.com/cervanteslabs/parametro-golfo/pull/81) y [#82](https://github.com/cervanteslabs/parametro-golfo/pull/82), Apache-2.0): backbone 16L `d=640` GQA-5, `CanonConv` con reinicio en `<eos>`, `XSA`, `Gated Attention`, `Value Residual`, `U-Net skips`, `lag+lag2`, doble tabla coprima de bigramas (`65521×32 + 65519×32`), mezcla de salida en 3 ramas (generación con `z_loss=1e-4` y calibración afín + puntero de copia con `null-key` y features de sufijo + continuación exacta `1..4-gram`), `NorMuon V4` con *Cautious WD*, lote `32`, `1-sqrt WSD`, `EMA=0,005` y ponderación progresiva suave de la pérdida por idioma/dominio.
2. **DPCNet 5:1 v3** (`@EduardGilM`, PR [#88](https://github.com/cervanteslabs/parametro-golfo/pull/88), Apache-2.0): 4 capas híbridas `DPCNetV3Mixer` intercaladas (`0, 4, 8, 12`) adaptadas a `d=640` (`8×64` `DeltaProductR2V2` + `128` `AxisWrite` + caché asociativa `VerifiedPKMCache` LRU-816 con ortogonalización dividida `(Q, K1, K2, V1, V2)` en NorMuon V4) y lector causal de trigramas estilo ROSA en la capa 0 (`CausalTrigramReader`, `W=1000`, `cap=0,5`) con aislamiento estricto intradocumento por `<eos>`.
3. **Lexical SplineKAN v3** (`@EduardGilM`, PR [#89](https://github.com/cervanteslabs/parametro-golfo/pull/89) y [#90](https://github.com/cervanteslabs/parametro-golfo/pull/90), Apache-2.0): activaciones FFN mediante **36.864 splines cuadráticas $C^1$ de 7 nudos** (`0, ±0,6, ±1,5, ±3,0`; `331.776` coeficientes en FP32, `lr=0,003`, `wd=0,0`) en las 16 capas (`ffn=2304`) y **puntero de copia causal de 2 cabezas** con enrutamiento contextual y temperaturas aprendidas.

## Resultados oficiales (`lm_eval==0.4.13`, `transformers==4.57.6`, examen BPB v1.2, `prefix_token_id=1`)

| Modelo (`ck_100`, 500 M tok, s101) | Params totales / activos | FLOPs declarados | ES ↓ | CA ↓ | GL ↓ | EU ↓ | **BPB ponderado ↓** | Δ vs Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline GPT-98M | 97,64 M / 97,64 M | 2,929×10¹⁷ | 1,0491 | 1,1735 | 1,2297 | 1,3424 | **1,1688** | — |
| DPCNet 5:1 v3 (#88) | 92,78 M / 92,78 M | 2,944×10¹⁷ | 1,0054 | 1,1212 | 1,1800 | 1,2970 | **1,1218** | −0,0470 (−4,02 %) |
| Lexical SplineKAN v3 (#89/#90) | 128,09 M / 78,81 M | 2,9997×10¹⁷ | 0,9296 | 1,0321 | 1,0870 | 1,1867 | **1,0330** | −0,1358 (−11,62 %) |
| Tramontana (#81) | 97,52 M / 97,52 M | 2,944×10¹⁷ | 0,9252 | 1,0268 | 1,0830 | 1,1839 | **1,0289** | −0,1399 (−11,97 %) |
| Pícaro (#82) | 97,52 M / 97,52 M | 2,944×10¹⁷ | 0,9312 | 1,0187 | 1,0793 | 1,1675 | **1,0256** | −0,1432 (−12,25 %) |
| **Fusión `dpc4_kan_rosa_2h`** | **98,18 M / 97,85 M*** | **2,964×10¹⁷** | **0,9267** | **1,0137** | **1,0723** | **1,1630** | **1,0205** | **−0,1483 (−12,69 %)** |

*\*`97.850.328` parámetros entrenables (`83.171.992` activos excluyendo filas inactivas de las tablas de lookup) + `327.680` buffers ortogonales fijos no entrenables (`centroids` de `VerifiedPKMCache` en capas 0/4/8/12) = `98.178.008` elementos totales en `model.safetensors`.*

### Evolución por cortes (`dpc4_kan_rosa_2h`, semilla `101`)

| Corte | Paso | Tokens | ES | CA | GL | EU | **Ponderado ↓** | Δ vs Pícaro (#82) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ck_010` | 1.562 | 49,98 M | 1,1038 | 1,2320 | 1,2899 | 1,4277 | **1,2314** | −0,0051 |
| `ck_025` | 3.906 | 124,99 M | 1,0233 | 1,1407 | 1,1967 | 1,3203 | **1,1409** | −0,0029 |
| `ck_050` | 7.812 | 249,98 M | 0,9831 | 1,0844 | 1,1432 | 1,2502 | **1,0888** | −0,0032 |
| `ck_075` | 11.718 | 374,98 M | 0,9627 | 1,0601 | 1,1201 | 1,2215 | **1,0654** | −0,0046 |
| **`ck_100`** | **15.625** | **500,00 M** | **0,9267** | **1,0137** | **1,0723** | **1,1630** | **1,0205** | **−0,0051** |

## Selección de receta mediante piloto iso-FLOP (sin tocar el examen)

Antes del entrenamiento completo se ejecutó `python -m dpc_kan_picaro.pilot` (1.000 pasos = 32 M tokens en 1× H200, evaluado en un proxy de validación del shard 3 de `parametro-golfo-train`, completamente separado del examen held-out):

| Candidato (32 M tok) | Capas DPCNet | Cabezas copia | FFN | NLL train (801–1000) ↓ | Proxy BPB EMA ↓ | Δ vs `anchor_picaro` |
|---|---:|---:|---|---:|---:|---:|
| `anchor_picaro` (control #82) | 0 | 1 | 2560 `xIELU` | 3,65606 | 1,18005 | — |
| `dpc2_kan_rosa` | 2 `(0, 8)` | 1 | 2432 `spline7` | 3,64086 | 1,17203 | −8,02 mBPB |
| `dpc4_kan_rosa` | 4 `(0, 4, 8, 12)` | 1 | 2304 `spline7` | **3,63995** | 1,17131 | −8,74 mBPB |
| `dpc1_kan_rosa` | 1 `(0)` | 1 | 2496 `spline7` | 3,64144 | 1,17124 | −8,81 mBPB |
| `dpc2_kan_rosa_2h` | 2 `(0, 8)` | 2 | 2432 `spline7` | 3,64213 | **1,17099** | **−9,06 mBPB** |

Combinando la configuración ganadora en NLL/FLOPs (`dpc4_kan_rosa`, 4 capas `DPCNetV3Mixer`) con la mejora directa del puntero de copia de 2 cabezas (`dpc2_kan_rosa_2h`, −1,04 mBPB sobre 1 cabeza a backbone idéntico) se congeló `dpc4_kan_rosa_2h` para el entrenamiento completo de 500 M tokens.

## Auditoría conservadora de FLOPs (`dpc_kan_picaro/audit.py`)

- **Parámetros:** `97.850.328` entrenables (`71.761.920` en NorMuon V4 + `26.088.408` en AdamW; `83.171.992` activos excluyendo filas inactivas de lookup) + `327.680` buffers persistentes (`centroids` de `VerifiedPKMCache`) = `98.178.008` en `model.safetensors`.
- **Tokens y pasos:** `15.625` pasos × lote `32` × `1.000` tokens = `500.000.000` tokens exactos del prefijo de `rubenfb23/parametro-golfo-train` (`afaac338583a34e7437504a26f2bfb12f7424285`), sin barajar.
- **`6 × N × D` (entrenables / tensores totales):** `2,9355 × 10¹⁷` / `2,9453 × 10¹⁷`.
- **Auditoría entera conservadora declarada:** **`296.424.125.999.125.000` FLOPs (`2,964 × 10¹⁷`, margen del `1,192 %` bajo `3 × 10¹⁷`)**, incluyendo `3×` sobre el pase directo (multiplicaciones lineales, atención causal, convolución/WY/PKM a centroides completos/AxisWrite en las 4 capas DPCNet, reserva entera de 56 ops/canal para las 36.864 splines de 7 nudos, `CanonConv`, normas/RoPE/XSA/puertas, puntero de 2 cabezas + sufijo, entropía cruzada + `z_loss`), reserva completa de ROSA capa 0 (`64·W`), iteraciones Newton-Schulz de NorMuon V4, AdamW, EMA y recorte de gradiente, sin descuentos por BF16.

## Reproducción y pruebas

```bash
# Verificaciones del repositorio y pruebas unitarias (CPU, sin datos externos)
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests -v
python -m unittest dpc_kan_picaro/test_fusion.py -v

# Auditoría exacta de FLOPs y parámetros
python -c "from dpc_kan_picaro.recipes import get_recipe; from dpc_kan_picaro.audit import audit_config; import json; c, h = get_recipe('dpc4_kan_rosa_2h'); print(json.dumps(audit_config(c, batch=h['batch'], ns_iters=h['ns_iters']), indent=2))"

# Entrenamiento completo Minigolfo (1× H200: 2.699 s / 0,75 GPU·h, 185,3k tok/s, 43,65 GiB VRAM)
python -m dpc_kan_picaro.train --recipe dpc4_kan_rosa_2h

# Evaluación oficial lm_eval sobre cada corte
lm_eval --model hf \
  --model_args pretrained=resultados/dpc_kan_picaro/s101/ck_100,prefix_token_id=1,trust_remote_code=True \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size 16 --output_path resultados/dpc_kan_picaro/eval_bpb/ck_100
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/dpc_kan_picaro/eval_bpb/ck_100
```

## Estructura del directorio

- `configuration_dpc_kan_picaro.py`: `DPCKanPicaroConfig` (compatible con `AutoConfig`).
- `modeling_dpc_kan_picaro.py`: `DPCKanPicaroForCausalLM` (compatible con `AutoModelForCausalLM`, `trust_remote_code=True`).
- `kernels_dpc_kan_picaro.py`: kernels Triton y referencias PyTorch para `DeltaProductR2V2`, `AxisWrite`, `VerifiedPKMCache` y `CausalTrigramReader` (ROSA L0).
- `optim_dpc_kan_picaro.py`: `FusedOptim` (`NorMuon V4` con ortogonalización dividida QKV y DPCNet `Q/K1/K2/V1/V2` + `Cautious WD` + AdamW).
- `recipes.py`, `audit.py`, `data_utils.py`, `train.py`, `pilot.py`: recetas, auditoría FLOPs, carga secuencial del dataset, entrenamiento con EMA/WSD y piloto iso-FLOP.
- `test_fusion.py`: 6 pruebas unitarias (causalidad estricta forward/backward, identidad en paso 0 y aislamiento intradocumento de ROSA, invarianza de right-padding, auditoría FLOPs `≤ 3×10¹⁷`, cobertura del optimizador y recarga HF).
- `client.py`, `server.py`, `bootstrap.py`, `requirements.txt`: ejecución reproducible en Hugging Face Jobs con transferencia verificada por SHA-256.
