# H-Net sobre el BPE de Minigolfo

Adaptación experimental de [H-Net](https://github.com/goombalab/hnet) al [protocolo común](https://github.com/cervanteslabs/parametro-golfo/tree/b54f15b45b2670b1ba075daa0a01279a992b088c). Conserva el tokenizador oficial de 16.384 entradas. El agrupamiento del [modelo de bytes de Cartesia](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1) se aplica aquí a los tokens BPE. La receta de esta prueba incluye cambios propios.

## Comparación

En el [examen v1.2](../evals/bpb_heldout/README.md), H-Net obtiene **1,0698 BPB ponderado** al 100 % del cómputo. El [GPT de referencia](../baseline/README.md#resultados-del-minigolfo) obtiene **1,1688**. Es una reducción del 8,47 % en una ejecución por modelo. El resultado corresponde a la receta completa. Para aislar el efecto del agrupamiento habría que controlar también el optimizador, la representación de pares y la cabeza de copia.

| FLOPs | Modelo | ES | CA | GL | EU | Ponderado | Δ frente al GPT |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 10 % | GPT-98M | 1,6533 | 1,8592 | 1,9561 | 2,1495 | 1,8543 | — |
| 10 % | [H-Net](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/ck_010.zip) · [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/results_ck_010.json) | 1,2319 | 1,3873 | 1,4455 | 1,5925 | 1,3778 | −0,4765 |
| 25 % | GPT-98M | 1,2605 | 1,4199 | 1,4866 | 1,6364 | 1,4128 | — |
| 25 % | [H-Net](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/ck_025.zip) · [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/results_ck_025.json) | 1,1119 | 1,2544 | 1,3087 | 1,4485 | 1,2471 | −0,1657 |
| 50 % | GPT-98M | 1,1342 | 1,2703 | 1,3304 | 1,4559 | 1,2650 | — |
| 50 % | [H-Net](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/ck_050.zip) · [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/results_ck_050.json) | 1,0582 | 1,1836 | 1,2406 | 1,3670 | 1,1815 | −0,0835 |
| 75 % | GPT-98M | 1,0736 | 1,2014 | 1,2596 | 1,3797 | 1,1976 | — |
| 75 % | [H-Net](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/ck_075.zip) · [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/results_ck_075.json) | 1,0046 | 1,1213 | 1,1798 | 1,2940 | 1,1208 | −0,0768 |
| 100 % | GPT-98M | 1,0491 | 1,1735 | 1,2297 | 1,3424 | 1,1688 | — |
| 100 % | [H-Net](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/ck_100.zip) · [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/results_ck_100.json) | 0,9625 | 1,0689 | 1,1251 | 1,2299 | 1,0698 | −0,0990 |

Menos bits por byte indica mejor predicción. El BPB ponderado suma el 40 % del valor de ES y el 20 % de cada uno de CA, GL y EU. Para H-Net se usan los valores sin redondear. Δ resta el BPB ponderado del GPT publicado con cuatro decimales. Los cortes corresponden a los pasos 391, 976, 1.953, 2.930 y 3.906. Se mantuvo la configuración fija al recibir los resultados. El criterio es el último corte. Los cinco puntos de referencia corresponden al GPT publicado, sin volver a entrenarlo.

En los cortes del 10 % y el 100 % también se recalculó el BPB por separado sumando los bits asignados a cada token. Sobre los 4.643.844 bytes del examen, la diferencia absoluta máxima por lengua frente a lm-eval fue menor que 4 × 10⁻⁹ BPB. Al modificar el sufijo de una entrada sintética de 1.000 posiciones, la variación máxima en las logprobabilidades del prefijo fue menor que 10⁻⁶.

La ejecución en una A100 tardó 47,7 minutos (0,795 horas de GPU). El entrenador registró 174.644 tokens/s y 16,98 GiB asignados como máximo. Esa duración incluye la compilación, las escrituras y el tiempo compartido con las evaluaciones intermedias. Las evaluaciones y la descarga de pesos se contabilizan aparte del presupuesto de FLOPs de entrenamiento.

En una prueba local de carga, la suma de las probabilidades en CPU se desvió hasta 1,04 × 10⁻⁵ de la unidad con softmax en FP32. Al normalizar la salida en doble precisión, la diferencia máxima respecto a calcular la mezcla directamente en FP64 fue de 2,95 × 10⁻⁸ por probabilidad. El examen se ejecutó en la A100 con el evaluador del repositorio.

## Pesos y resultados

Los [archivos de la ejecución](https://github.com/EduardGilM/parametro-golfo/releases/tag/hnet-minigolfo-s101) incluyen los cinco modelos de Hugging Face, el [estado del optimizador](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/resume.pt) y las [sumas SHA-256](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/SHA256SUMS). El [paquete de evidencias](https://github.com/EduardGilM/parametro-golfo/releases/download/hnet-minigolfo-s101/evidencias.zip) contiene los JSON originales de lm-eval, el registro de los 3.906 pasos y el verificador. Una vez extraído el paquete, ejecuta `python verificar.py --solo-metricas` para comprobar los cinco cortes sin descargar los pesos.

Para evaluar un modelo, descomprime el ZIP del corte en `resultados/hnet/mini-s101/`. Cada archivo contiene una carpeta `ck_XXX` con los pesos, el tokenizador y el código de carga. El [resumen](resumen_minigolfo.json) conserva las huellas del código y los datos usados en el entrenamiento.

## Qué se ha entrenado

Se emplea el [primer archivo Parquet](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285/data) en orden, con la semilla 101. Se usan las primeras 499.968 filas de 1.001 tokens para predecir 1.000 objetivos por fila. Como en el GPT, quedan 32 filas fuera del último lote completo. Lote 128, microlote 32 y 3.906 actualizaciones en BF16.

- El encoder y el decoder tienen cuatro bloques de ancho 640 cada uno. Añadimos una tabla de pares consecutivos por hash y una cabeza de copia causal a la distribución de salida.
- El router combina similitud entre estados vecinos y una predicción de dificultad. El umbral se actualiza al terminar el paso. La sorpresa real solo interviene en la función de pérdida. La decisión en una posición usa el prefijo leído hasta esa posición.
- En cada grupo de 20 se conservan 10 posiciones. Al agotarse las plazas de un tipo, las restantes quedan fijadas. El primer token siempre se conserva. El Transformer interior de diez bloques de ancho 768 trabaja en secuencias de 500 posiciones. Una media móvil causal expande los estados al ritmo original.
- Muon actualiza las matrices de los bloques. AdamW actualiza el resto. El calendario tiene calentamiento del 3,5 %, meseta y caída lineal durante el último 48 %. El código exacto está en [optim.py](optim.py).

## Presupuesto

Hay 151.880.776 parámetros entrenables. Contando una fila de cada embedding de entrada y atribuyendo el interior y sus dos proyecciones a las posiciones seleccionadas, se aplican 51.374.288 parámetros en una posición omitida y 124.618.568 en una seleccionada. La media es 87.996.428 por posición. Estas cifras describen el uso de los pesos. El presupuesto se calcula por operaciones en [budget.py](budget.py).

| Estimación de entrenamiento | FLOPs por paso | FLOPs totales |
|---|---:|---:|
| GPT, convención 6 × N × D publicada | 74.986.684.416.000 | 292.897.989.328.896.000 |
| H-Net, productos y atención | 73.092.287.201.280 | 285.498.473.808.199.680 |
| H-Net, iteraciones de Muon | 1.878.209.331.200 | 7.336.285.647.667.200 |
| **H-Net, suma** | **74.970.496.532.480** | **292.834.759.455.866.880** |

Cada término de un producto matricial cuenta como dos FLOPs, una multiplicación y una suma. Se asigna a la retropropagación el doble del coste del pase hacia delante. Se incluyen la parte triangular de la atención causal, las proyecciones, el enrutado, la expansión por bloques, la copia con matriz completa, la salida y cinco iteraciones de Newton-Schulz. Estas estimaciones omiten operaciones escalares, normalizaciones, softmax, actualizaciones elemento a elemento y posibles recomputaciones internas de los kernels. No son contadores de instrucciones de la GPU. El GPT usa la cifra publicada, que tampoco añade la atención a 6 × N × D.

## Reproducción desde la raíz

En Linux con Python 3.12, cabeceras de desarrollo, compilador y una A100 de 80 GB se usaron PyTorch 2.11.0+cu130, Triton 3.6.0, transformers 4.57.6, datasets 4.4.2 y lm-eval 0.4.13.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install 'lm_eval[hf]==0.4.13' 'transformers==4.57.6' 'datasets==4.4.2'
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python hnet/test_hnet.py -v
python hnet/train.py --compile --micro 32
```

El entrenador descarga el fichero fijado o admite `--data /ruta/al/parquet`. Verifica su SHA-256 y el del tokenizador antes de entrenar. Escribe en `resultados/hnet/mini-s101`. Con SIGINT o SIGTERM completa la actualización actual y guarda el estado. Repetir el comando reanuda si la configuración y el registro coinciden.

```bash
for ck in 010 025 050 075 100; do
  modelo="$PWD/resultados/hnet/mini-s101/ck_$ck"
  salida="resultados/hnet/eval_$ck"
  lm_eval --model hf --model_args pretrained="$modelo",prefix_token_id=1,trust_remote_code=True,dtype=float32 \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks --batch_size 8 --output_path "$salida"
  python evals/bpb_heldout/tools/bpb_ponderado.py "$salida"
done
```

Los checkpoints incorporan el código local de [modeling_hnet.py](modeling_hnet.py). Revisa ese archivo antes de habilitar `trust_remote_code` en otras copias. Se conserva la [licencia MIT de H-Net](LICENCIA-hnet.txt).
