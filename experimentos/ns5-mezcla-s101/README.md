# Minigolfo · NS5 con recuperación de frases y mezcla final

El último corte obtuvo **0,93816249 BPB** en los 600 documentos del examen público v1.2. Con la misma compuerta y una sola red dio 0,93953319. La [base NS5 de Neorichi](https://github.com/cervanteslabs/parametro-golfo/pull/286) obtuvo 0,9415513. Una semilla y un examen público no permiten concluir que la ventaja se generalice.

Los cuatro primeros cortes y sus resultados proceden íntegramente de Neorichi. En el último se usa una compuerta de 483 parámetros que regula la recuperación de frases, la repetición y la temperatura. Se penalizan pares incompatibles con el tokenizador. Se combinan las probabilidades del 100 % y del 75 % con pesos de 0,9 y 0,1. Cuesta dos pasadas por token. Ambas redes comparten la memoria de conteos y el índice de frases de las 500.000 filas del entrenamiento.

La compuerta se ajustó con los cortes congelados del 25 % y del 50 %. Cada tramo leyó las siguientes 1.024 filas de entrenamiento en orden, desde las posiciones 191.232 y 382.464 contando desde cero. El segundo conservó el estado del optimizador. Estas lecturas adicionales no vuelven a la fila cero. Se solicita revisión de su admisibilidad y del uso de la mezcla solo al final. No se usó el examen para entrenar.

La base usa la [memoria conjunta de pablosanchezcontento-afk](https://github.com/cervanteslabs/parametro-golfo/pull/267) sobre la red de Neorichi e Iznardo. La recuperación de frases se inspira en Baciyelmo de fj-blanco. Adaptamos [nuestra compuerta](https://github.com/cervanteslabs/parametro-golfo/pull/283) a los nuevos pesos. Se conservan LICENSE y NOTICE (Apache 2.0).

## Reproducir el examen

Partimos de [estos pesos](https://huggingface.co/neorichi/minigolfo-moe128g-ns5-memoria-conjunta-s101/tree/44546f16ef2664582599a01b0c390b3bc9e58897) y de [este entrenamiento](https://github.com/Neorichi/parametro-golfo/tree/77cc7275608b443e018fab69db3aa5880618a6d5/experimentos/moe128g-ns5-memoria-conjunta). Las versiones usadas figuran en environment.json. Usa Python 3.12 y PyTorch con CUDA. Revisa el código personalizado antes de cargarlo.

Desde la raíz del repositorio, estos comandos verifican los ficheros locales y reconstruyen la exportación evaluada. El tercer comando descarga los pesos y el primer fichero de entrenamiento, genera el índice y valida las huellas SHA-256. Reserva unos 30 GB de disco. Los dos últimos comandos puntúan la exportación original.

```bash
exp=experimentos/ns5-mezcla-s101
dir=resultados/ns5-reconstruccion
python "$exp/verificar.py" --out "$dir"
python "$dir/rebuild.py" --verify-only
python "$dir/rebuild.py"
lm_eval --model hf --model_args pretrained="$dir/models/ck_100",trust_remote_code=True,prefix_token_id=1,dtype=float32 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size 2 --output_path resultados/ns5-eval
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/ns5-eval
```

Para repetir el ajuste por separado, ejecuta `python "$exp/ajustar.py" --out resultados/ns5-ajuste`. El script compara la media móvil con la original en cada tramo. La reconstrucción usa la compuerta ya ajustada. Los tiempos de ajuste excluyen la preparación de índices y el examen.

## Qué se comprobó

El examen empleó la exportación reconstruible de tres ficheros. La [versión portátil](https://huggingface.co/calvoseko/minigolfo-ns5-mezcla-s101) carga los dos pesos originales y reconstruye el índice en memoria para evitar duplicarlo. No se ha repetido el examen con ese empaquetado. Las pruebas sobre la exportación evaluada dieron un error máximo de normalización de 1,79 × 10⁻⁷ y una diferencia causal nula. El recuento de parámetros excluye los búferes enteros. Las tablas de las dos redes son idénticas.

Los JSON de evaluación conservan los campos del preparador oficial. Los originales de los cuatro primeros están en el código de Neorichi. Los registros gate-ck_*.json conservan la estimación preliminar redondeada de la base. El envío utiliza los FLOPs exactos declarados en la PR 286 y añade el ajuste y una reserva para la compuerta.
