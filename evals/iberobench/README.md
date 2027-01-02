# IberoBench en el checkpoint final

Resumen de las siete tareas propuestas en la [#23](https://github.com/cervanteslabs/parametro-golfo/issues/23). No entra en la métrica principal, que sigue siendo el [BPB ponderado](../../README.md#reglas). Es opcional en el minigolfo y complementario en el golfo.

| Tarea | Lengua | Preguntas | Opciones | Azar | Versión |
|---|---|---:|---:|---:|---:|
| `belebele_spa_Latn` | Castellano | 900 | 4 | 25 % | 0.0 |
| `belebele_cat_Latn` | Catalán | 900 | 4 | 25 % | 0.0 |
| `belebele_glg_Latn` | Gallego | 900 | 4 | 25 % | 1.0 |
| `belebele_eus_Latn` | Euskera | 900 | 4 | 25 % | 0.0 |
| `copa_es` | Castellano | 500 | 2 | 50 % | 1.0 |
| `copa_ca` | Catalán | 500 | 2 | 50 % | 1.0 |
| `xcopa_eu` | Euskera | 500 | 2 | 50 % | 1.0 |

Las versiones son las de lm-eval 0.4.13. La tarea gallega de Belebele evalúa los 900 ejemplos de `train` de [proxectonos/belebele_gl](https://huggingface.co/datasets/proxectonos/belebele_gl), y las otras tres usan `test` de [facebook/belebele](https://huggingface.co/datasets/facebook/belebele). lm-eval 0.4.13 no tiene COPA en gallego.

## Evaluar

Se evalúa solo `ck_100`, sin ejemplos y sin plantilla de chat. `--log_samples` es obligatorio, porque el resumen necesita la respuesta a cada pregunta.

```bash
lm_eval --model hf --model_args pretrained=RUTA_A_CK_100,prefix_token_id=1 \
  --tasks belebele_spa_Latn,belebele_cat_Latn,belebele_glg_Latn,belebele_eus_Latn,copa_es,copa_ca,xcopa_eu \
  --num_fewshot 0 --seed 0,1234,1234,1234 --batch_size auto \
  --log_samples --output_path resultados/NOMBRE_iberobench
python evals/iberobench/tools/resumen_iberobench.py resultados/NOMBRE_iberobench
```

Usa una carpeta nueva por evaluación. Si contiene varios resultados, pasa la ruta del `results_*.json` concreto. Las respuestas incluyen el texto de las preguntas, así que se quedan en `resultados/`, que Git ignora.

## Qué publica

Imprime una tabla en Markdown encabezada por el modelo, las versiones de lm-eval y transformers y las semillas. Por cada tarea muestra:

- El acierto (`acc` de lm-eval) y el número de preguntas.
- El intervalo de confianza del 95 % de Wilson.
- Si supera el azar, es decir, si el extremo inferior del intervalo queda por encima. Las tareas que no lo superan solo sirven como diagnóstico. Con las siete tareas, un modelo que responde al azar supera el azar en al menos una en torno al 18 % de las ejecuciones, así que un «sí» aislado no basta.
- La opción más elegida y su frecuencia. A es la primera opción, que en COPA es `choice1`. Una frecuencia muy alta indica que el modelo elige por posición y no por contenido.
- La huella, que son los 12 primeros caracteres del sha256 de los hashes de documento, prompt y respuesta correcta que guarda lm-eval, ordenados por `doc_id`. No depende del modelo ni del número de GPUs, así que debe coincidir entre equipos. Si no coincide, no se evaluaron los mismos datos o las mismas plantillas.

## Qué comprueba

Termina con error y sin tabla si la ejecución se sale del protocolo:

- lm-eval distinto de 0.4.13, otra versión de alguna tarea, ejemplos few-shot, plantilla de chat o instrucción de sistema.
- Falta `prefix_token_id=1`. Usa la misma comprobación que [bpb_ponderado.py](../bpb_heldout/tools/bpb_ponderado.py).
- Ejecuciones con `--limit`, subconjuntos de `--samples`, recuentos distintos de los de la tabla o tareas que no están en ella.
- Respuestas que no reproducen el acierto de su pregunta, el `acc` del JSON o los `task_hashes` que lm-eval calcula al guardar.

Admite un subconjunto de las tareas, como los tres COPA del [baseline](../../baseline/README.md#copa) evaluados con `--log_samples`, e indica cuáles faltan.

## Tareas con señal a escala de minigolfo

A esta escala Belebele, COPA y XCOPA quedan en el azar. Para buscar tareas que sí separen modelos, se evaluaron 47 tareas de lm-eval 0.4.13 en es, ca, gl y eu con 12 modelos: el baseline y las 11 entregas que cargan con clases estándar de transformers (sin `auto_map`). En 6 de ellos (baseline, glm4-moe-32e, normuon-v4, soap-full-wsd, qwen3-muon y normuon-101) se evaluaron además los cinco checkpoints con las 24 tareas que pasaron el primer filtro. Los modelos y sus revisiones están en [seleccion/modelos.tsv](seleccion/modelos.tsv).

Criterios, siguiendo FineWeb2 ([arXiv 2506.20920](https://arxiv.org/abs/2506.20920)) y Signal and Noise ([arXiv 2508.13144](https://arxiv.org/abs/2508.13144)):

| Criterio | Qué mide | Umbral |
|---|---|---|
| Sobre azar | modelos cuyo intervalo de Wilson al 95 % queda por encima del azar en `ck_100` | ≥ 10 de 12 |
| Monotonía | Spearman medio entre checkpoint y nota, en los 6 modelos | ≥ 0,7 |
| Orden | Kendall entre el orden de modelos en `ck_050`→`ck_075` y `ck_075`→`ck_100` | ≥ 0,5 |
| Pares | pares de modelos con diferencia pareada significativa (\|z\| > 1,96) en `ck_100` | ≥ 0,3 |
| τ BPB | Kendall entre la nota y el BPB del examen, 12 modelos | ≥ 0,5 |

Las cinco primeras tareas pasan los cinco umbrales. Las tres últimas fallan en uno o dos y se incluyen para que catalán y gallego no dependan de una sola tarea. `acc_char` divide la log-probabilidad de cada opción entre sus caracteres, espacio inicial incluido. Lo calcula [seleccion/metricas.py](seleccion/metricas.py) a partir de las respuestas guardadas. No es el `acc_norm` de lm-eval, que no cuenta ese espacio (0,2784 frente a 0,2777 en `hellaswag_es_fijo` con el baseline) y que XNLI no tiene.

| Tarea | Métrica | Azar | Rango | Sobre azar | Monotonía | Orden | Pares | τ BPB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `lambada_openai_mt_es` | acc | 0 | 0,115-0,147 | 12/12 | 0,98 | 0,60 | 0,68 | 0,67 |
| `multiblimp_spa` | acc | 0,50 | 0,943-0,964 | 12/12 | 1,00 | 0,85 | 0,47 | 0,75 |
| `hellaswag_es_fijo` | acc_char | 0,25 | 0,278-0,293 | 12/12 | 0,87 | 0,67 | 0,42 | 0,84 |
| `multiblimp_cat` | acc_char | 0,50 | 0,905-0,944 | 12/12 | 1,00 | 0,80 | 0,55 | 0,73 |
| `xnli_ca` | acc_char | 0,33 | 0,345-0,399 | 10/12 | 0,96 | 0,87 | 0,59 | 0,79 |
| `piqa_ca` | acc_char | 0,50 | 0,535-0,560 | 12/12 | 0,76 | 0,60 | **0,14** | 0,70 |
| `xnli_gl` | acc_char | 0,33 | 0,334-0,381 | **7/12** | 0,84 | 0,57 | 0,70 | 0,64 |
| `multiblimp_glg` | acc_char | 0,50 | 0,904-0,936 | 12/12 | 0,98 | 0,70 | **0,24** | **0,40** |

Ninguna de las 12 tareas en euskera pasa los umbrales en acierto: XCOPA, Belebele, Global PIQA, WNLI y PAWS quedan en el azar, XNLI y PIQA no mejoran de forma estable y `multiblimp_eus` va al revés que el examen (τ BPB −0,55). Para el euskera sirve el BPB del examen. Belebele, COPA, OpenBookQA, WNLI, Global PIQA, ARC challenge y xStoryCloze tampoco dan señal en las otras lenguas. Los criterios de las 47 tareas y de cada métrica están en [seleccion/resultados.json](seleccion/resultados.json).

Las tareas se eligieron y se comprobaron con los mismos 12 modelos, sin un grupo aparte para validar, así que el τ BPB de la tabla es optimista.

### Evaluar

```bash
lm_eval --model hf --model_args pretrained=RUTA_A_CK_100,prefix_token_id=1,max_length=1000 \
  --tasks iberobench_senal --include_path evals/iberobench/tasks \
  --num_fewshot 0 --seed 0,1234,1234,1234 --batch_size 32 \
  --log_samples --output_path resultados/NOMBRE_senal
```

Usa FP32: en bf16 MultiBLiMP sube 1,4 puntos, tanto como la diferencia entre algunos modelos. `hellaswag_es_fijo` y los otros yaml de [tasks/](tasks/) leen los ficheros del dataset en un commit fijo. Con `datasets<4.5` los de lm-eval 0.4.13 fallan: los hellaswag de es, ca y eu por un tipo `Json` en los metadatos del dataset, y `xstorycloze_gl` porque no encuentra los ficheros. En una RTX 4050 de portátil el grupo tarda 9 minutos con el baseline. Para `acc_char` y el BPB de la respuesta correcta, pasa después `metricas.py` por la carpeta de salida (ver abajo).

lm-eval abre un proceso por CPU para el error típico por bootstrap, y cada uno copia el modelo. Con 16 GB de RAM eso basta para quedarse sin memoria.

### Reproducir la selección

```bash
python evals/iberobench/seleccion/metricas.py resultados/MODELO_ck_XXX ... > metricas.jsonl
python evals/iberobench/seleccion/analisis.py metricas.jsonl evals/iberobench/seleccion/modelos.tsv > informe.md
```

Cada carpeta de resultados tiene que llamarse `MODELO_ck_XXX`, con el nombre de `modelos.tsv`. [seleccion/tareas.txt](seleccion/tareas.txt) tiene las 47 tareas evaluadas; las de hellaswag y `xstorycloze_gl` se cargan con los yaml `_fijo` de [tasks/](tasks/). `analisis.py` escribe `metricas_analisis.json`, que es [seleccion/resultados.json](seleccion/resultados.json).
