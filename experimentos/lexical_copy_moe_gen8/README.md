# Entrenador de referencia Minigolfo (`lexical-copy-moe-gen8`)

Implementación mínima y autocontenida en PyTorch estándar que reproduce la arquitectura `LexicalCopyMoE` Gen-8 (`gen8_m2_clean_full_s101`) más la memoria exacta de corpus post-entrenamiento (`gen8_m2_clean_mem_s101`):

- **Base Gen-8:** `LexicalCopyMoEForCausalLM` (`16L`, `d=448`, `GQA 6/2`, `hd=64`, MoE-128 top-6 `h=144` + 1 experto compartido con puerta `h=448`, `Spline-KAN7`, `lex_v6` 9 tablas coprimas 96d + `PLE` r=48, `Engram` capas 5/11/15, `MorphEmb` 48d, `LagEmb`, `XSA`, `ROSA-0`/`ROSA-mid`, `CanonConv` k=8, skips `U-Net`, `ReadoutSkip`, copia multicapa 4 cabezas y rama de sufijos `v5_dirichlet`), entrenada con CE uniforme (sin `wiki_boost`), calendario `dropout_schedule = epoch_taper` (`lex`/`engram` `0,08 → 0,12 → 0,03`, `resid` `0,02 → 0,03 → 0,00`) y `NorMuon` (`NS=5`, `lr=0,016`, `wd=0,02`) tanto en tronco como en los 128 expertos.
- **Memoria exacta de corpus post-training (`corpus_memory.py`, `fit_corpus_memory.py`):**
  - Interpolación de pesos en `ck_100`: `0,90 · ck_100 + 0,10 · ck_075` (seleccionada estrictamente en `eval_val_clean.npz`).
  - Tablas exactas de prefijo por corte (órdenes `3, 4, 5, 6, 7, 10, 16`, `min_counts = {3:5, 4:5, 5:4, 6:4, 7:3, 10:2, 16:2}`, `top_ks = (12, 8, 6, 4, 4, 2, 2)`, descuento `0,5`, sin cruzar `<eos>`).
  - Máscara de pares BPE no canónicos (`bpe_penalty = 7,0`, `0 / 819.268` falsos positivos en `eval_val_clean.npz`).
  - Filtro bayesiano causal de evidencia (`bayes_gamma = 0,98`, 5 desplazamientos `[-1,5, -0,75, 0,0, 0,75, 1,5]`).
  - Compuerta neuronal de `6.088` parámetros ajustada sobre ventanas de calibración retenidas dentro del prefijo visto por cada corte (`2.000` filas repetidas × 5 cortes = `10.000` filas repetidas extra).

> Script de referencia en PyTorch estándar equivalente en matemáticas; las trayectorias BF16 bit a bit pueden variar según hardware y kernels, y los tiempos/VRAM registrados en `envio.json` corresponden a la ejecución completa en `1× H100`.

## Datos, parámetros y contabilidad exacta (estricto 500k filas)

Consume únicamente las primeras `500.000` filas en orden estricto de [`rubenfb23/parametro-golfo-train`](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train) (`revision = afaac338583a34e7437504a26f2bfb12f7424285`), sin barajar:

- Entrenamiento base: `2,0` épocas secuenciales (`1.000.000` filas servidas, `500.000` repetidas, `1.000.000.000` tokens), contexto `1000`, lote global `50` (`50.000` tok/paso), `20.000` pasos y semilla `101`.
- Calibración de compuerta de memoria: `2.000` filas repetidas del prefijo visto en cada uno de los 5 cortes (`10.000` filas repetidas, `10.000.000` tokens).
- **Total declarado:** `1.010.000.000` tokens, `510.000` `filas_repetidas`, **`500.000` filas distintas estrictas**.

### Desglose de elementos en `ck_100/model.safetensors`

| Componente | Elementos | Tamaño |
|---|---:|---:|
| Red neuronal + mapas estáticos (`neural`) | `565.580.099` | `1.082,03 MB` |
| Compuerta de memoria (`gate_mlp` + `gate_h`) | `6.088` | `0,02 MB` |
| Tablas exactas de n-gramas (`ng3..ng16`) | `657.366.242` | `1.919,28 MB` |
| Máscara BPE empaquetada (`bpe_illegal_mask`) | `33.554.432` | `32,00 MB` |
| **Total en `safetensors`** | **`1.256.506.861`** | **`3.033,33 MB`** |
| **Parámetros activos (red + compuerta)** | **`46.337.355`** | (`46.331.267` base + `6.088` gate) |

### Contabilidad de FLOPs

| Concepto | FLOPs |
|---|---:|
| `6ND` activos (base) | `2,7799e17` |
| `F_tri` activo (atención + router + top-6 + compartido + Spline-KAN7 + PLE + copia + Engram) | `2,7171e17` |
| `NS5` (`NorMuon`, `NS=5` tronco y 128 expertos) | `2,1312e16` |
| Cota superior ajuste de compuerta (5 cortes × 2.000 filas repetidas) | `9,2809e14` |
| **`F_tri + NS5 + gate_fit` (conservador, declarado)** | **`2,9395e17` (`<= 3,0e17`)** |
| Referencia `6ND_strict + gate_fit` (vocabulario completo) | `2,9779e17` (`<= 3,0e17`) |

## Resultados oficiales (`spanislm_bpb_heldout` v1.2)

| Corte | Base Gen-8 | + Memoria exacta | Δ | ES | CA | GL | EU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ck_010` | `1,1643` | `1,1554` | `−0,0089` | `1,0391` | `1,1584` | `1,2139` | `1,3264` |
| `ck_025` | `1,0625` | `1,0548` | `−0,0077` | `0,9526` | `1,0526` | `1,1092` | `1,2069` |
| `ck_050` | `1,0191` | `1,0097` | `−0,0094` | `0,9124` | `1,0082` | `1,0603` | `1,1553` |
| `ck_075` | `0,9852` | `0,9788` | `−0,0064` | `0,8864` | `0,9752` | `1,0290` | `1,1172` |
| **`ck_100`** | **`0,9605`** | **`0,9559`** | **`−0,0046`** | **`0,8665`** | **`0,9510`** | **`1,0051`** | **`1,0903`** |

Mejora de **`−0,0156 BPB`** frente a nuestra PR anterior `#209` (`lexical-copy-moe-gen5`, `0,9715 BPB`) y **`−0,2129 BPB`** frente al baseline (`1,1688 BPB`).

## Notas de fidelidad y créditos

- `canon_id_map`, `morph_pref3_map`, `morph_suf3_map` y `morph_suf4_map` se calculan de forma determinista sobre el `tokenizer.json` oficial.
- `CausalLangRouterWeighter` usa una tabla LUT cerrada estrictamente causal a partir de `tokenizer.json` solo para balanceo de carga MoE durante el entrenamiento; nunca se usa en inferencia ni evaluación.
- Los archivos exportados (`configuration_lexical_copy_moe.py` y `modeling_lexical_copy_moe.py`) usan únicamente PyTorch estándar y `transformers`, sin dependencias externas.
- Nota: el filtro bayesiano causal apenas aportó `−0,01 mBPB` sobre `all_bpe` en validación limpia (`1,00125 → 1,00124`) y añade latencia en inferencia; se mantiene documentado exactamente tal y como se evaluó en `ck_100`.
- Créditos de la comunidad: esquema de tablas léxicas `lex_v6` de `@Iznardo`, expertos de grano fino MoE-128 top-6 y `NS=5` en expertos de `@Neorichi`, memoria exacta de n-gramas/frases y máscara BPE de `@pablosanchezcontento-afk`, `@fj-blanco` y `@Neorichi`, y exclusión de tablas hash dispersas en AdEMAMix (AdamW dedicado) junto a `@DAG00DAG33`.

## Uso

Desde la raíz del repositorio:

```bash
python experimentos/lexical_copy_moe_gen8/train.py --salida resultados/lexical-copy-moe-gen8
python experimentos/lexical_copy_moe_gen8/fit_corpus_memory.py --help
```
