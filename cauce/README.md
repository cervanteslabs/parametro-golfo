# Cauce en MiniGolfo

Cauce combina dos formas de predecir el siguiente token. Un Transformer propone una distribución sobre el vocabulario. Un puntero reparte probabilidad entre los tokens ya leídos del mismo documento. Una puerta aprendida mezcla las dos distribuciones. Si un nombre aparece varias veces, el puntero suma la masa de cada aparición.

## Resultado de la semilla 101

**1,0765 BPB ponderado a 500 M de tokens.** La diferencia frente al [GPT-98M de referencia](../baseline/README.md#resultados-del-minigolfo) es −0,0923 BPB (−7,90 %). Se comparan las dos recetas completas. Esta ejecución por sí sola no permite atribuir la mejora a un componente.

| Corte y pesos | ES | CA | GL | EU | Cauce | GPT-98M | Δ | lm-eval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [10 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_010.zip) | 1,2408 | 1,4033 | 1,4605 | 1,6177 | 1,3926 | 1,8543 | −0,4617 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_010.json) |
| [25 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_025.zip) | 1,1244 | 1,2702 | 1,3283 | 1,4737 | 1,2642 | 1,4128 | −0,1486 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_025.json) |
| [50 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_050.zip) | 1,0727 | 1,1994 | 1,2572 | 1,3897 | 1,1983 | 1,2650 | −0,0667 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_050.json) |
| [75 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_075.zip) | 1,0169 | 1,1350 | 1,1952 | 1,3140 | 1,1356 | 1,1976 | −0,0620 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_075.json) |
| [100 %](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/ck_100.zip) | 0,9688 | 1,0750 | 1,1316 | 1,2383 | 1,0765 | 1,1688 | −0,0923 | [JSON](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/results_ck_100.json) |

[Archivos de la ejecución](https://github.com/EduardGilM/parametro-golfo/releases/tag/cauce-minigolfo-s101) · [SHA-256 de las descargas](https://github.com/EduardGilM/parametro-golfo/releases/download/cauce-minigolfo-s101/SHA256SUMS) · [Resumen y hashes de los pesos](resumen_minigolfo.json)

Una NVIDIA H200, 907,27 s de entrenamiento (0,2520 h de GPU), 551.103 tokens/s y 27,18 GiB de pico asignado por el proceso de entrenamiento. El cronómetro incluye compilación y guardados intermedios. La evaluación se solapó con el entrenamiento en la misma GPU. La medición termina tras la última actualización, antes del guardado y examen finales. El comparador usa el BPB sin redondear y resta la referencia publicada a cuatro decimales.

## Modelo y cómputo

Son 12 capas de ancho 768, 12 cabezas de 64, RoPE, RMSNorm en la entrada de cada subcapa y en Q/K, y MLP ReLU² de 2.432. Cada capa puede recuperar el embedding inicial mediante una escala aprendida por canal. La salida proyecta el estado antes de usar la matriz de embeddings compartida.

En la posición *t* solo se puede copiar una entrada *j ≤ t*. La clave combina los estados de *j* y *j − 1*. Cada EOS reinicia los candidatos del puntero. La atención del tronco sigue siendo causal sobre toda la fila. El objetivo solo interviene al calcular la pérdida. [Las pruebas](test_cauce.py) comparan la pérdida con la distribución completa, verifican la invariancia al cambiar el sufijo y recargan un checkpoint.

| Componente | FLOPs de entrenamiento |
|---|---:|
| 6 × 86.468.496 parámetros × 500 M tokens | 259.405.488.000.000.000 |
| QK y AV causales más la matriz completa de copia | 27.867.648.000.000.000 |
| Cinco iteraciones de Newton–Schulz por paso de Muon | 6.772.123.238.400.000 |
| **Total estimado** | **294.045.259.238.400.000** |

Todos los parámetros están activos. Al cálculo denso del proyecto se le añaden `6 × tokens × ((T + 1) × ancho × capas + T × dimensión del puntero)` con T = 1.000 y puntero de 64. Para cada matriz de Muon de lados a ≤ b se añaden `10 × a² × (2b + a)` por paso. Es una estimación de operaciones matriciales, sin funciones escalares, movimiento de memoria ni evaluación. [El entrenador](train.py) comprueba el límite antes del primer paso.

## Reproducción

Desde la raíz, en Linux con Python 3.12 y una GPU BF16. Se usó `pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime`. Los datos son las 500.000 primeras filas en orden de [la revisión oficial](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285). El entrenador comprueba los SHA-256 del primer parquet y del tokenizador.

```bash
python -m pip install torch==2.16.0 pyarrow==27.0.0 'lm_eval[hf]==0.4.13' transformers==4.57.6 datasets==4.4.2 accelerate==1.16.0 peft==0.22.0
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests
python cauce/test_cauce.py
python cauce/train.py --semilla 101 --micro 50
```

5.000 pasos de 100 filas en dos microlotes. Muon a 0,014 para las matrices del tronco y la proyección de lectura. AdamW para embeddings (0,0025), puntero y puerta (0,0015) y escalas (0,008). Calentamiento de 100 pasos, meseta y caída lineal al 3 % durante el último 45 %. Recorte global del gradiente a 1. Véase [optim.py](optim.py).

Para una prueba corta, añade `--hasta 2 --salida resultados/cauce/prueba`. Para continuar desde un corte completo, conserva la configuración y aumenta o elimina `--hasta`. Si el registro avanzó desde la última copia, el programa se detiene para evitar repetir datos sin advertencia.

## Evaluación

El checkpoint incorpora [el código del modelo](modeling_cauce.py). Revisa ese archivo antes de habilitar `trust_remote_code` en los pesos generados aquí. Se evalúa en FP32 sin límite, con la ventana de 1.000 y prefijo EOS.

```bash
run=resultados/cauce/s101
for ck in ck_010 ck_025 ck_050 ck_075 ck_100; do
  python -m lm_eval --model hf --model_args pretrained=$run/$ck,trust_remote_code=True,prefix_token_id=1 \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks --batch_size 16 --output_path "$run/evals/$ck"
  python evals/bpb_heldout/tools/bpb_ponderado.py "$run/evals/$ck"
done
```

## Referencias

La mezcla se basa en los modelos con [puntero](https://arxiv.org/abs/1609.07843) y [generación con copia](https://arxiv.org/abs/1704.04368). La receta usa ideas de [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) y el algoritmo [Muon de Keller Jordan y colaboradores](https://github.com/KellerJordan/Muon). Se conservan las [licencias y atribuciones del corpus y el examen](../README.md#licencia-y-contribuciones).
