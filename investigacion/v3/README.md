# Golfo-Titán v3.1

Arquitectura e infraestructura autocontenida de entrenamiento y evaluación para Minigolfo (`<= 3 × 10¹⁷` FLOPs, `max_length=1000`, `prefix_token_id=1`, evaluación FP32).

## Presets principales (auditados con `FlopCounterMode` = `0 FLOPs` de discrepancia)

- **`titan_c500_v31` (ranking oficial · 500.000 filas estrictas, `filas_repetidas=0`, `B=50`, 10.000 pasos):**
  - `18L × 640`, entrada y salida plenas independientes (`640`), atención desacoplada `Q=512 / KV=256` (`GQA 8/4`), ventanas híbridas `14×W256 + 4×Global` (`block=128`), `Canon-A/C k=8`.
  - `MoE-64×192 top-6` + rama compartida con puerta `1024` y `Spline-KAN7`, balanceo dual **`wRouter` ponderado por idioma desde el paso 0** (`40/20/20/20 × byte^0,35`, solo en entrenamiento; 0 `lang_id` en inferencia).
  - Memoria léxica `lex_v6` doble-hash `lowbias32` (`524k/524k/65k × 48` + 4 tablas morfológicas directas UTF-8 + `PLE-48`), DeepSeek **`PostEngram`** (`262k/262k × 24` context-gated + `Conv1d` causal antes de `lm_head`) y composición sub-léxica FastText **`Char-Ngram`** (`k=2,3,4` UTF-8).
  - Salida de 13 ramas: cabeza plena + **Mixture-of-Softmaxes residual (`MoS-r64`)** vía Triton CE + **4 cabezas de copia multicapa** (`cache_heads=0`) + 5 sufijos con descuento v5 + continuidad `u[t,j]` + sufijo canónico UTF-8.
  - Optimizador `TitanOptim`: **NorMuon Polar Express 5-step** (NS-3 en expertos) + **AdEMAMix** (`α=4,0, β3=0,999`) en parámetros densos no-Muon + **AdamW** (`wd=0`) en tablas dispersas + ponderación byte-alineada con `r_l` real del corpus + EMA + SWA cola 10 %.
  - Presupuesto verificado: `760,04 M` tot / `93,29 M` act · **`279,86 PF` `6ND`** · **`285,96 PF` `FlopCounterMode` MATH+X+QK** · `0,0368 %` buffers persistentes.
- **`titan_a1920_v31` (IsoFLOP ampliado · 1.920 M tokens, `B=128`, 15.000 pasos):**
  - `14L × 320`, 128 columnas compartidas de rango pleno (`H320/U192`), `8×W128 + 2×W256 + 4×Global`, `MoE-160×128 top-6 + s384`, `MoS-r64`, `lex 524k×48`, `PostEngram 262k×24`, `Char-Ngram`, `cache_heads=0`, `Canon k=8`, `wRouter`.
  - Presupuesto verificado: `611,76 M` tot / `24,96 M` act · **`287,55 PF` `6ND`** · **`291,03 PF` `FlopCounterMode` MATH+X+QK** · `0,0459 %` buffers persistentes.

## Resumen de ablaciones controladas (99,84 M tokens, proxy dev SWA `[120k:130k)`, semilla 101)

| Comparación pareada (5.000 réplicas bootstrap por bloques de 100 filas) | Δ total (mBPB) | Δ 80 % Wiki (mBPB) | `p` |
|---|---:|---:|---:|
| Entrada plena 320 (`ab2-fullemb`) vs factorizada `r=144` (`ab1-base`) | **−5,70** | **−4,98** | `0,000` |
| Titán v3 base (`160×128 top-6` + `lex524k` + `PostEngram` + `CharNg` + AdEMAMix) vs v2 pleno | **−34,21** | **−33,91** | `0,000` |
| `MoS-r64` (`shared=384`) vs sin MoS (`shared=448`) | **−0,75** | **−0,93** | `0,000` |
| `160×128 top-6` vs `64×256 top-3` | **−1,61** | **−1,51** | `0,000` |
| `lex_half_dim=48` + `post_engram_dim=24` vs `32 / 16` | **−1,11** | **−1,08** | `0,000` |
| 4 cabezas de copia literales (`cache_heads=0`) vs `2 copy / 2 cache` | **−1,60** | **−1,88** | `0,000` |

## Atribuciones (Apache-2.0)

Basado en las ideas, arquitecturas abiertas y aprendizajes de la comunidad de `parametro-golfo`:
- **Cauce Léxico** (`@EduardGilM`), **Pícaro v2** (`@ArthurOstapenko`), **Generación del 27 / Diego / Machado / Alberti v2 & v3** (`@Iznardo`), **Engram-MoE** (`@hsilvosa`), **Stack2 AdEMAMix** (`@DAG00DAG33`), **Cauce-MoE** (`@maarcoscuesta18`), **Brétema** (`@rubenfb23`) y `@Jamarlli`.
- Referencias científicas: Polar Express (Amsel et al., 2025), AdEMAMix (Pagliardini et al., ICLR 2025), DeepSeekMoE / Engram, Gemma 3 Sliding-Window Attention y Mixture of Softmaxes (Yang et al., ICLR 2018).
