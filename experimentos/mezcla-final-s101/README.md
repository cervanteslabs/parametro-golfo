# Mezcla del último corte con el anterior

La mezcla da **0,939522 BPB** en los 600 documentos de Minigolfo v1.2. Mejora en 0,001371 BPB el resultado de [una sola red](https://github.com/cervanteslabs/parametro-golfo/pull/284). A cambio, el último corte requiere dos evaluaciones de la red por token. La reproducción independiente y la admisión en la clasificación quedan pendientes.

| Corte | BPB ponderado | Evaluación |
|---:|---:|---|
| 10 % | 1,172450 | Original de la PR 284 |
| 25 % | 1,046559 | Original de la PR 284 |
| 50 % | 0,987607 | Original de la PR 284 |
| 75 % | 0,957218 | Original de la PR 284 |
| 100 % | 0,939522 | 90 % del corte final y 10 % del anterior |

Los cuatro primeros pesos y sus mediciones se conservan sin cambios. En el quinto corte se calcula la distribución final como `0.9 * p100 + 0.1 * p75`. Ambas redes comparten el índice de frases y las tablas de conteo. Se conservan sus propios parámetros neuronales. El ajuste de la compuerta de 483 valores es común. El índice solo contiene material de entrenamiento ya visto. La predicción en cada posición usa el prefijo causal de la ventana.

El examen final dio 0,858694 en español, 0,931764 en catalán, 0,987157 en gallego y 1,061299 en euskera. Las cuatro cifras mejoran respecto a la PR 284. El examen público se utilizó para evaluar varias propuestas, lo que limita la independencia de la comparación.

## Cómo se eligió la mezcla

Se compararon los cortes del 25 % y del 50 % en dos paneles de desarrollo de 160 documentos cada uno, extraídos de las filas de entrenamiento [430000, 440000) y [490000, 500000). El primer panel favoreció dar un 10 % al corte anterior, con una bajada de 0,924984 a 0,923458 BPB. El segundo confirmó la mejora, de 0,953033 a 0,951265. [El registro](trajectory.json) contiene las alternativas y las cifras por idioma. Se aplicó la proporción elegida a los cortes del 75 % y del 100 %.

## Comprobar la evidencia sin repetir la inferencia

Desde la raíz de la PR de código, con Python 3.12 y PyTorch instalado, usa un directorio de salida nuevo. El primer paso descarga el código, la configuración y el tokenizador públicos. El programa comprueba que la adaptación de carga coincide con la publicada y reconstruye los archivos pequeños de la receta medida.

```bash
python -m pip install 'lm_eval[hf]==0.4.13' 'datasets<4.5' transformers==4.57.6 huggingface_hub==0.36.2 pyarrow==27.0.0 numpy==2.3.5 safetensors
EXP=experimentos/mezcla-final-s101
D=resultados/mezcla-final-s101
python "$EXP/assemble.py" --revision 2ce087ab45e76940daa99b24376af8bc52c137c8 --out "$D/kit"
python "$EXP/verify_blend.py" --kit "$D/kit" --result "$EXP/results_ck_100.json" --logs "$EXP" --trajectory "$EXP/trajectory.json"
python "$EXP/test_blend.py" --kit "$D/kit"
python "$EXP/test_portable.py"
for f in "$EXP"/results_ck_*.json; do python evals/bpb_heldout/tools/bpb_ponderado.py "$f"; done
```

El verificador contrasta los hashes, las 600 muestras, el prefijo, el contexto, los registros de selección y las comprobaciones de causalidad y de probabilidades. Las pruebas en CPU usan modelos pequeños. La evaluación original duró 645 s dentro de lm-eval en una RTX 4090. El [entorno](environment.json) y el [JSON original](results_ck_100.json) identifican las versiones.

## Repetir el examen con la exportación original

Revisa el código antes de ejecutarlo. Para el último corte se recomienda Linux, una GPU CUDA de 24 GB y 30 GB libres en disco. La receta descarga los pesos fijados y la partición de entrenamiento oficial, recompone los tres archivos de tensores y verifica sus huellas. Usa las variables y el directorio que se crearon arriba.

```bash
python "$D/kit/rebuild.py" --cut ck_100 --out "$D/modelos"
python "$EXP/verify_blend.py" --kit "$D/kit" --result "$EXP/results_ck_100.json" --logs "$EXP" --trajectory "$EXP/trajectory.json" --model "$D/modelos/ck_100"
lm_eval --model hf --model_args pretrained="$D/modelos/ck_100",trust_remote_code=True,prefix_token_id=1,dtype=float32 --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks --batch_size 2 --output_path "$D/examen"
python evals/bpb_heldout/tools/bpb_ponderado.py "$D/examen"
```

## Repetir los cinco cortes del envío formal

En la rama del envío formal, revisa antes el [código de los cinco cortes en Hugging Face](https://huggingface.co/calvoseko/minigolfo-mezcla-final-s101/tree/2ce087ab45e76940daa99b24376af8bc52c137c8). La distribución pública guarda los dos archivos originales de pesos en el último directorio. El cargador lee `previous.safetensors` desde ese directorio local, comprueba su huella y comparte las tablas de conteo. Reconstruye el índice de frases en CPU a partir de las filas de entrenamiento y verifica su huella. Reserva al menos 32 GB de RAM y espacio para los seis archivos de pesos y la caché.

```bash
python leaderboard/verificar.py leaderboard/envios/2026-S53/mezcla-final-s101 --codigo-revisado --todos --lote 2
```

## Coste y cuestiones para revisión

La [red de partida de pablosanchezcontento-afk](https://github.com/cervanteslabs/parametro-golfo/pull/267) se entrenó una sola vez. La [receta de la compuerta](https://github.com/CalvoSeko/parametro-golfo/tree/853c779a5ab7359ca833faa40084409f7aded075/experimentos/frases-compuerta-s101) documenta el ajuste heredado. Se declara la misma estimación de entrenamiento de 299.739.396.202.752.000 FLOPs. La mezcla solo añade inferencia. Las dos redes suman 1.428.458.812 parámetros registrados. Los 483 valores distintos de la compuerta se almacenan en la configuración y se cuentan una vez. Se excluyen las tablas enteras fijas.

Solicitamos al equipo que determine si admite la mezcla solo al final con las cuatro evaluaciones previas intactas y cómo aplica la regla de orden a la calibración heredada. Se leyeron en orden dos tramos separados de 1.024 filas a partir de las posiciones 191.232 y 382.464, con numeración desde cero. Cada tramo sigue al prefijo de su corte congelado sin volver a la primera fila. Las 2.048 filas se declaran como repetidas junto con las 264.992 de la base. El examen se reservó para evaluar.

Las atribuciones de la red, sus pesos y el código de terceros figuran en [NOTICE](NOTICE).
