# Baseline

GPT causal denso, entrenado con el [dataset común](../README.md#datos). El código está en [model.py](model.py) y [train.py](train.py).

## Arquitectura

12 capas, ancho 768, 12 cabezas de 64, MLP de 3.072 y contexto de 1.000 tokens. Cada capa aplica LayerNorm antes de la atención causal con RoPE (θ = 10.000) y antes del MLP con GELU. La matriz de embeddings es también la de salida.

| Parte | Parámetros |
|---|---:|
| Embeddings (16.384 × 768) | 12.582.912 |
| Atención | 28.348.416 |
| MLP | 56.669.184 |
| LayerNorm | 38.400 |
| **Total** | **97.638.912** |

## Entrenamiento

| | |
|---|---|
| Lote | 128 bloques de 1.000 tokens |
| Pasos | 3.906 en minigolfo y 15.625 en golfo |
| Optimizador | AdamW, β = (0,9, 0,95), weight decay 0,1 en las matrices |
| Learning rate | 6 × 10⁻⁴, warmup del 2 % y coseno hasta el 10 % |
| Recorte de gradiente | 1,0 |
| Precisión y semilla | BF16 y 101 |

El cómputo del minigolfo es 6 × 97.638.912 × 499.968.000 ≈ 2,93 × 10¹⁷ FLOPs.

## Ejecutar

Desde la raíz del repositorio y con el entorno de [Empezar](../README.md#empezar).

```bash
torchrun --nproc_per_node=4 baseline/train.py                # resultados/baseline/minigolfo/base-s101/
torchrun --nproc_per_node=4 baseline/train.py --etapa golfo  # resultados/baseline/golfo/base-s101/
```

Sirve con 1, 2, 4 u 8 GPUs. Si falta memoria, baja `--microbatch` (16 por defecto, unos 11 GB por GPU).

La ruta por defecto separa etapa, variante y semilla. `--variante` identifica el experimento, sin modificar la arquitectura. Por ejemplo, `--variante prueba --semilla 102 --pasos 40` guarda la prueba corta en `resultados/baseline/minigolfo/prueba-s102-p40/`. Con `--salida` eliges la carpeta exacta.

Para reanudar, usa el código y el comando originales. El entrenador comprueba la configuración (incluidos el número de GPUs y el microbatch) y las huellas del código de `model.py`, del calendario de aprendizaje (`lr_at`) y del optimizador (`build_optimizer`). Si cambia alguna, usa una carpeta nueva. Para continuar un `resume.pt` antiguo sin configuración o sin estas huellas, usa la versión del entrenador que lo creó.

En cada carpeta quedan estas salidas.

- `ck_010`, `ck_025`, `ck_050`, `ck_075` y `ck_100`, en formato Hugging Face (GPT-NeoX) y listos para evaluar.
- `resume.pt`, con la configuración, los pesos y el estado del optimizador del último checkpoint.
- `log.jsonl`, con la pérdida y los tokens por segundo.
- `resumen.json`, con parámetros, tokens, FLOPs, horas de GPU y VRAM máxima.

## Resultados del minigolfo

BPB en el [examen v1.2](../evals/bpb_heldout/README.md) con `prefix_token_id=1`, lm-eval 0.4.13 y transformers 4.57.6.

| Tokens | ES | CA | GL | EU | Ponderado |
|---:|:---:|:---:|:---:|:---:|:---:|
| 50 M | 1,6533 | 1,8592 | 1,9561 | 2,1495 | 1,8543 |
| 125 M | 1,2605 | 1,4199 | 1,4866 | 1,6364 | 1,4128 |
| 250 M | 1,1342 | 1,2703 | 1,3304 | 1,4559 | 1,2650 |
| 375 M | 1,0736 | 1,2014 | 1,2596 | 1,3797 | 1,1976 |
| **500 M** | **1,0491** | **1,1735** | **1,2297** | **1,3424** | **1,1688** |

Los [pesos de los cinco checkpoints](https://huggingface.co/rubenfb23/parametro-golfo-baseline) están en Hugging Face. La ejecución usó 4 RTX 3090 y tardó 38 minutos (2,52 horas de GPU), a 220.044 tokens por segundo y con 11,12 GiB de VRAM por GPU. El resto de datos está en [resumen_minigolfo.json](resumen_minigolfo.json).

### Variación entre semillas

El mismo minigolfo se ha entrenado con las semillas 101, 102, 103 y 104 en el commit [`f617b4e`](https://github.com/cervanteslabs/parametro-golfo/commit/f617b4e2b8e33a9fd0604bb0ec4b7d71ec9b3392), con el mismo tipo de máquina que la referencia (4 RTX 3090, torch 2.14.1+cu130). Cada semilla se evaluó con `evaluar_ejecucion.py` en el examen v1.2, con lm-eval 0.4.13 y transformers 4.57.6. Desde ese commit no ha cambiado nada en `baseline/`, `evals/` ni `tokenizer/`.

```bash
torchrun --nproc_per_node=4 baseline/train.py --semilla 102
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/baseline/minigolfo/base-s102 --salida resultados/eval/base-s102
```

BPB ponderado:

| Tokens | s101 | s102 | s103 | s104 | Media | Desv. típica | Rango |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 50 M | 1,8546 | 1,8546 | 1,8480 | 1,8473 | 1,8511 | 4,0 mBPB | 7,4 mBPB |
| 125 M | 1,4084 | 1,4063 | 1,4073 | 1,4052 | 1,4068 | 1,4 mBPB | 3,3 mBPB |
| 250 M | 1,2671 | 1,2626 | 1,2649 | 1,2643 | 1,2647 | 1,9 mBPB | 4,5 mBPB |
| 375 M | 1,1973 | 1,1950 | 1,1952 | 1,1970 | 1,1961 | 1,2 mBPB | 2,3 mBPB |
| **500 M** | **1,1693** | **1,1659** | **1,1662** | **1,1691** | **1,1676** | **1,8 mBPB** | **3,4 mBPB** |

Por lengua, en el checkpoint final:

| | ES | CA | GL | EU | Ponderado |
|---|:---:|:---:|:---:|:---:|:---:|
| Media | 1,0474 | 1,1725 | 1,2290 | 1,3418 | 1,1676 |
| Desv. típica (mBPB) | 1,4 | 1,9 | 2,8 | 1,9 | 1,8 |
| Rango (mBPB) | 2,7 | 3,7 | 6,1 | 4,4 | 3,4 |

La desviación típica es la muestral (n − 1) y 1 mBPB es 0,001 de BPB.

- **Cómo comparar dos envíos de una semilla.** La diferencia entre ambos tiene una desviación típica de √2 · 1,8 ≈ 2,6 mBPB. Al 95 % hace falta que se separen unos 5 mBPB (1,96 · 2,6) para descartar que sea ruido de semilla.
- **La estimación es aproximada.** Con 4 semillas, el intervalo del 95 % para la desviación típica va de 1,0 a 6,9 mBPB. Además, otras arquitecturas pueden variar más o menos que este GPT denso.
- **Ruido sin cambiar la semilla.** La semilla 101 queda a +0,5 mBPB de la referencia en el checkpoint final (1,1693 frente a 1,1688), pero a −4,4 en el de 125 M (1,4084 frente a 1,4128). Las dos ejecuciones usan el mismo código y la misma semilla; la diferencia sale del no determinismo de la GPU.

Las cifras completas, con la precisión de lm-eval, horas de GPU y tokens por segundo de cada semilla, están en [semillas_minigolfo.json](semillas_minigolfo.json).

### COPA

Es opcional y no entra en la métrica principal. El checkpoint final se ha evaluado en zero-shot con las semillas por defecto de lm-eval y la versión 1 de cada tarea.

| Tarea | Lengua | Acierto |
|---|---|:---:|
| `copa_es` | Castellano | 52,8 % |
| `copa_ca` | Catalán | 53,8 % |
| `xcopa_eu` | Euskera | 49,2 % |

COPA tiene dos opciones, así que responder al azar da un 50 % y este modelo apenas se distingue de eso. lm-eval 0.4.13 no tiene una tarea de COPA en gallego.

```bash
lm_eval --model hf --model_args pretrained=RUTA_DEL_MODELO,prefix_token_id=1 \
  --tasks copa_es,copa_ca,xcopa_eu --output_path resultados/NOMBRE_copa
```

## Probar otra arquitectura

Cambia `model.py` y la exportación `save_hf` de `train.py`. Mantén la [ventana de contexto](../README.md#reglas) en 1.000 tokens al entrenar y al evaluar. Los datos, su orden, el tokenizador y el presupuesto de FLOPs no cambian.
