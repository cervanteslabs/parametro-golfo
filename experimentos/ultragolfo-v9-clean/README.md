# UltraGolfo-v9-Clean: GolfoUltra v8 con logits bigrama, solo red

En Minigolfo, esta red obtiene **0,932895 BPB** ponderado en el último corte con una sola pasada hacia delante. No usa tablas de recuentos del corpus, índice de frases, máscara de pares BPE, interpolación entre cortes ni mezcla de rutas. Todo lo que puntúa está en los pesos publicados.

[Pesos por corte](https://huggingface.co/Iker/UltraGolfo-v9-Clean) · Resultados filtrados: [ck_010](results_ck_010.json), [ck_025](results_ck_025.json), [ck_050](results_ck_050.json), [ck_075](results_ck_075.json) y [ck_100](results_ck_100.json) · [Configuración de entrada](config_gu840.json) · [Auditoría de cómputo](flops_audit.json)

| Corte | Paso | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|---:|
| `ck_010` | 1.225 | 1,073980 | 1,212357 | 1,263083 | 1,374563 | 1,199592 |
| `ck_025` | 3.062 | 0,948105 | 1,045038 | 1,103649 | 1,200017 | 1,048983 |
| `ck_050` | 6.124 | 0,894737 | 0,979132 | 1,036011 | 1,124888 | 0,985901 |
| `ck_075` | 9.185 | 0,868242 | 0,944774 | 1,000777 | 1,084269 | 0,953261 |
| `ck_100` | 12.247 | 0,852477 | 0,923258 | 0,979362 | 1,056901 | **0,932895** |

## Relación con UltraGolfo-v9

Presentamos dos envíos con la misma red entrenada.

- **UltraGolfo-v9-Clean** (este): la red sola, 0,932895 BPB. Cada corte es un modelo de Transformers que se evalúa en una pasada.
- **UltraGolfo-v9**: parte de estos mismos pesos y añade una capa de inferencia parecida a la de #335. Interpola las medias móviles del 100 % y el 75 % (0,8/0,2), usa memoria causal de n-gramas y frases y compuertas calibradas, corrige pares BPE y mezcla seis rutas en `ck_100`. Llega a 0,927032 BPB.

La diferencia entre ambos, 5,86 milésimas de BPB, es lo que aporta esa capa sobre esta red. Lo separamos para que se vea cuánto viene del entrenamiento y cuánto de la inferencia.

## Qué cambia respecto a GolfoUltra v8

La red y el entrenador son los de GolfoUltra v8 (#334), con tres cambios en la configuración:

| Qué cambia | GolfoUltra v8 (#334) | Este envío |
|---|---|---|
| `use_bigram_logits` | No | Matriz 16.384 × 16.384 aprendida, AdamW lr 0,004 y decaimiento 0,08 |
| Dropout de las tablas léxicas por tramos | 0,08 y 0,12 | 0,10 y 0,15 |
| `lex_wd` | 0,03 | 0,05 |

`DirectBigramLogits` suma a los logits la fila del token actual en una matriz de 16.384 × 16.384, multiplicada por una compuerta entre 0 y 2 que depende del estado oculto. La matriz empieza en cero. En `ck_100` sus valores grandes son casi todos negativos (hasta −9,5) y solo unas 160 entradas superan +0,5, así que sobre todo penaliza pares improbables. En una prueba aparte con 16 documentos por lengua, anular la matriz en `ck_100` empeora el BPB en unas 18 milésimas. Como también cambiamos la regularización, esta ejecución no aísla cuánto aporta la matriz frente a GolfoUltra v8.

El resto no cambia. Son 16 capas de ancho 576 con GQA 6/2 de dimensión 64. Doce capas usan SWA-256 alineada a bloques de 128 y una de cada cuatro es global. Cada capa combina un experto compartido con 10 de 768 expertos de ancho 96 por token. Hay tablas léxicas con hash, punteros y una mezcla de salida que copia del contexto causal de la propia ventana. Usamos Muon con cinco iteraciones, tres en espacio de Gram para los expertos, AdamW por grupos y AdEMAMix en embeddings y cabeza. El lote tiene 64 filas, con microlotes de 16 y EMA de 0,998. Las máscaras y las posiciones se reinician en `<eos>`.

Todos los pesos se aprenden por descenso de gradiente, con dos excepciones. Los 12.288 sesgos de equilibrio de los routers se ajustan durante el entrenamiento según la carga de cada experto. Los 475.136 índices enteros se calculan a partir del vocabulario del tokenizador oficial.

## Datos y cómputo

Usamos la [revisión oficial del dataset](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285) y el tokenizador del proyecto. Cada fila aporta 1.000 objetivos, sin barajar ni concatenar filas. Tras las 500.000 primeras, la red vuelve a la fila inicial y procesa 283.808 más. Son **283.808 filas repetidas y 783.808.000 tokens** en 12.247 pasos. El examen se usa únicamente para evaluar.

| Concepto | FLOPs |
|---|---:|
| Matrices activas, 6 × 51.074.248 × 783.808.000 | 240.194.425.058.304.000 |
| Relleno de expertos | 3.195.478.216.802.304 |
| Morfología | 276.113.912.758.272 |
| Atención | 35.150.260.384.825.344 |
| Punteros y reserva para operaciones elemento a elemento | 3.934.358.743.552.000 |
| Lectura delta | 1.203.929.088.000.000 |
| Optimizador, recorte y EMA | 13.042.698.594.333.651 |
| **Total** | **296.997.263.998.575.571** |

Es el 99,0 % del presupuesto de 3 × 10¹⁷. Para FlexAttention se cuentan completos los bloques ejecutados, con 344.064 pares por capa local y 589.824 por capa global en cada fila. Se cobran nueve productos por par, dos hacia delante y siete hacia atrás. La matriz bigrama se cobra en el optimizador (AdamW, recorte y EMA) y en la reserva elemento a elemento. El contraste con `FlopCounterMode` comprueba las matrices lineales y los productos por lotes. La evaluación queda fuera del entrenamiento.

El resumen registra 11.547 s (3,21 horas GPU) en una NVIDIA H200, 67.878 tokens/s y 67,11 GiB de VRAM máxima.

Cada corte tiene 1.994.833.045 parámetros aprendidos, 268.435.456 de ellos en la matriz bigrama. `verificar.py` cuenta **1.995.320.469** elementos en safetensors porque suma también los búferes. Los 51.074.248 activos son los de las matrices de la red por token en entrenamiento, con diez expertos.

## Cómo reproducirlo

Ejecutar desde la raíz del repositorio en Linux con una H200. La ejecución original usó Python 3.12 y PyTorch `2.14.0a0+4fdf77b940.nv26.08` con CUDA 13.4. Se requiere una compilación con FlexAttention y `torch._grouped_mm`. Los directorios de resultados deben ser nuevos.

```bash
python -m pip install 'lm_eval[hf]==0.4.13' 'transformers==4.57.6' 'datasets==3.6.0' pyarrow safetensors accelerate
exp=experimentos/ultragolfo-v9-clean
export PYTHONPATH="$PWD/$exp${PYTHONPATH:+:$PYTHONPATH}"
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
hf download rubenfb23/parametro-golfo-train --repo-type dataset \
  --revision afaac338583a34e7437504a26f2bfb12f7424285 \
  --include 'data/train-00000-*' --local-dir datos/hf

python -m pg_trainer.train --config "$exp/config_gu840.json"
out=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["out"])' "$exp/config_gu840.json")
for corte in ck_010 ck_025 ck_050 ck_075 ck_100; do
  python -m lm_eval --model hf \
    --model_args "pretrained=$PWD/$out/$corte,trust_remote_code=True,prefix_token_id=1" \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
    --batch_size auto --output_path "$out/eval/$corte"
  python evals/bpb_heldout/tools/bpb_ponderado.py "$out/eval/$corte"
done
```

El entrenador exporta cada corte con la media móvil aplicada, el código de Transformers y el tokenizador oficial, y comprueba la paridad con Hugging Face (diferencia máxima de logits 1,9 × 10⁻⁶). Los cortes publicados son esas mismas carpetas, sin cambios.

## Procedencia

La referencia es el baseline de CervantesLabs. La red se entrenó desde cero. Agradecemos a Iznardo y Neorichi los precedentes de Alberti y los expertos finos con splines ([#193](https://github.com/cervanteslabs/parametro-golfo/pull/193), [#212](https://github.com/cervanteslabs/parametro-golfo/pull/212)). El entrenador y la arquitectura son los de GolfoUltra v8 ([#334](https://github.com/cervanteslabs/parametro-golfo/pull/334)).

El código propio se ofrece bajo Apache-2.0. El optimizador adapta partes de [nanochat](https://github.com/karpathy/nanochat/blob/92d63d4/nanochat/optim.py) de Andrej Karpathy, con [licencia MIT](pg_trainer/LICENSE.nanochat) y las atribuciones de `optim.py`. Los datos conservan [sus licencias y atribuciones](../../README.md#licencia-y-contribuciones).
