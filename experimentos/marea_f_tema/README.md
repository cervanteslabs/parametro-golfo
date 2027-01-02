# Marea F con memoria temática

Base: #326

Esta variante de [Iberia Marea Rutas Foco Plus F de FranciscoAndreo](https://github.com/cervanteslabs/parametro-golfo/pull/326) añade una consulta léxica al resultado de la mezcla de rutas. La idea es aprovechar términos relacionados incluso cuando no se ha visto antes la frase exacta. La red, los expertos, la interpolación de EMA y Foco se conservan. Solo cambia el lector de `ck_100`.

- [Código de origen](https://github.com/FranciscoAndreo/parametro-golfo/tree/e5f3c2dc2f3f40cd32a5140dd34be6932bdab7d9/experimentos/iberia_marea_v2) y [pesos de origen](https://huggingface.co/FranJAndreo/iberia-marea-rutas-foco-plus-f-s102/tree/b435358c420ada878e314948208da28d922bf8e0).
- [Cinco cortes con la variante final](https://huggingface.co/victorucd/minigolfo-marea-f-tema-s102). El envío formal fija el SHA de los pesos.
- [Datos](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285), primer parquet en orden, ventana fija de 1.000 tokens y tokenizador oficial.

## Cómo funciona

1. `construir.py` crea un índice invertido y una tabla de bigramas ordenados por clave dentro de cada fila. Conserva los recuentos, incluida la última posición como unigrama. No cruza filas ni separadores. El archivo de inferencia contiene los cuatro búferes enteros. La consulta en CPU usa una vista o copia local inmutable.
2. La primera consulta llega tras 32 tokens visibles del segmento. Se renueva cada 64 y se descarta al encontrar un separador. De los términos presentes en un máximo de 1/12 de las filas se eligen hasta 64 por frecuencia saturada multiplicada por IDF al cuadrado. Se buscan las 32 filas de mayor afinidad. Los empates favorecen la fila de menor índice. Con menos de 32 coincidencias se mantiene la distribución original.
3. Los 96 primeros candidatos reciben una corrección log-lineal. Se usan el enriquecimiento de unigramas frente al corpus en las primeras 4 y 32 filas, el recuento logarítmico de bigramas, la interacción con el margen de recuperación y la novedad en el prefijo. Los candidatos 1–32 conservan en conjunto su probabilidad inicial. También se conserva la masa conjunta de las posiciones 33 en adelante.
4. Entre las opciones fuera de las 96 primeras, se asigna un 1 % de su distribución condicional a las continuaciones observadas del token actual. Si no queda ninguna, se conserva la condicional inicial. Las etiquetas de idioma y fuente solo sirven para el análisis del piloto. La predicción no recibe el objetivo, no concatena texto recuperado y no mantiene historial de otras consultas.

## Elección de la receta

Los cinco coeficientes y el 1 % se fijaron en una sonda anterior de desarrollo de [Pícaro V8](https://github.com/cervanteslabs/parametro-golfo/pull/316), de ArthurOstapenko, con su [corte intermedio](https://huggingface.co/Mindcraft/picaro-v8/tree/ae0d9b433b184d23a78885e857457b1af3abc0a6/ck_050). Se usó un índice limitado a las primeras 379.200 filas del mismo corpus. Las posiciones se numeran desde cero y los intervalos excluyen su extremo superior. En [381000, 381256) se calculó un único paso de Fisher con regularización 0,0002 y se compararon fracciones de mezcla dentro de la cola. En [408000, 408256) se contrastó la receta. No se distribuye ni se invoca esa red como parte de Marea.

`ajuste.json` registra las estadísticas suficientes de esa sonda y el barrido de la mezcla. Para cada posición, con vector de rasgos z por candidato y cero fuera de los 96, se sumaron `z_objetivo − E[z]` y `E[zzᵀ] − E[z]E[z]ᵀ`. Cada idioma se ponderó por su peso oficial dividido por sus bytes. La prueba de coeficientes resuelve el sistema regularizado y comprueba la fracción elegida.

El piloto de Marea leyó `ck_050` y construyó el índice con [0, 371040). Comparó, sobre las mismas predicciones, las 384 filas siguientes [371040, 371424). Para continuar se exigió una mejora fuera de los 32 primeros en ambas mitades, en al menos tres idiomas y con el límite superior del intervalo de la diferencia por debajo de cero. Para activar también la corrección interior se aplicó el mismo criterio a esa parte y a la combinación. Se hicieron 10.000 remuestreos pareados por fila, estratificados por lengua y fuente. Las dos partes pasaron.

| Cambio en desarrollo | Δ BPB | Intervalo del 95 % |
|---|---:|---:|
| Dentro de las 32 primeras | −0,000242 | [−0,000300, −0,000183] |
| Fuera de las 32 primeras | −0,000266 | [−0,000338, −0,000200] |
| Ambas partes | −0,000508 | [−0,000613, −0,000405] |

Estas cifras describen el piloto con el lector intermedio. El corte final incorpora además Foco y tres rutas. Se hizo una evaluación completa de la receta seleccionada en el examen v1.2. Frente a los resultados publicados por #326, el BPB ponderado pasó de 0,934005176 a **0,933797036**. El intervalo del piloto no es un intervalo de confianza del examen.

| Lengua | #326 | Con memoria |
|---|---:|---:|
| ES | 0,853846474 | 0,853587241 |
| CA | 0,926604811 | 0,926552760 |
| GL | 0,980456277 | 0,980034619 |
| EU | 1,055271845 | 1,055223319 |

`medidas/` incluye los JSON filtrados por el preparador oficial. Los resultados hasta el 75 % proceden del [envío de origen](https://github.com/FranciscoAndreo/parametro-golfo/tree/8ad69c226b484d5100973b58304eab64c47af755/leaderboard/envios/2026-S53/iberia-marea-rutas-foco-plus-f-s102). Los cuatro cortes son idénticos. También se incluyen el piloto, los controles de causalidad y los SHA-256 de los cuatro archivos finales nuevos o modificados.

## Reproducción

Ejecutar desde la raíz en un entorno limpio de Python 3.11 con PyTorch 2.7.0 CUDA 12.8. Revisar el módulo de modelado de la revisión fijada antes de activar `trust_remote_code`. El piloto instala las dependencias de evaluación y verifica las huellas del evaluador, el corpus y el modelo antes de usarlos.

```bash
D=experimentos/marea_f_tema
python -m pip install 'lm_eval[hf]==0.4.13' 'transformers==4.57.6' 'datasets<4.5' 'huggingface_hub>=0.36,<1' safetensors pyarrow numpy
python "$D/test_tema.py" -v
export DIRECTORIO_TEMA="$PWD/resultados/repeticion-marea-tema"
mkdir -p "$DIRECTORIO_TEMA"
python -u "$D/piloto.py"
```

El comando anterior necesita una GPU, un directorio nuevo y espacio para los dos cortes. Para reconstruir únicamente el corte final y evaluarlo con la receta ya fijada se puede ejecutar por separado lo siguiente.

```bash
D=experimentos/marea_f_tema
R=resultados/reconstruccion-marea-tema
python "$D/construir.py" "$R"
python evals/bpb_heldout/tools/evaluar_ejecucion.py "$R/modelo" --salida "$R/eval" --cortes ck_100 --device cuda --batch-size 1 --log-samples --model-args-extra dtype=float32,trust_remote_code=True
```

Los cuatro cortes anteriores se obtienen directamente de la revisión de origen. El módulo final concatena el original, `tema.py` y la declaración de la subclase. Se conservan todos los fragmentos de pesos originales. Las pruebas sintéticas no descargan pesos ni datos. Comprueban recuentos, causalidad, reinicio, masas, mezcla condicional, coeficientes y criterio del piloto.

## Cómputo y atribución

Se mantienen los 745.536.000 tokens de entrenamiento de Marea F, 500.000 filas distintas y 245.536 repetidas desde el inicio. La red tiene 713.476.370 parámetros aprendidos. Los activos durante el entrenamiento son 65.595.538. En inferencia las tres rutas usan 65.595.538, 65.595.538 y 67.954.834 parámetros respectivamente. El índice adicional ocupa 636.197.338 elementos enteros y unos 2,54 GB. El total en Safetensors es 2.357.617.620 elementos, incluidos los búferes.

El entrenamiento de #326 declaró 298.211.452.237.154.574 FLOPs. No se ha actualizado ningún peso de la red. Por prudencia se añaden reservas para las consultas de desarrollo, aunque no sean pasos de entrenamiento. Se asignan 2 × 10¹² FLOPs por fila a las 512 filas de las sondas anteriores y 10¹² por fila a las 384 de Marea, por encima del coste de un pase de red con esos expertos activos. Se reservan otros 2 × 10¹³ para índices, aritmética de los rasgos y resolución del sistema. El total declarado con reservas es 299.639.452.237.154.574 FLOPs. Los costes de desarrollo son estimaciones, no medidas de un contador de hardware. El examen se informa aparte con 927,97 segundos de evaluación en una H200, lote 1, FP32 y prefijo 1.

Modificación de VictorUceda con asistencia de IA, bajo Apache-2.0. Se conservan en el repositorio de pesos la licencia y los avisos originales de Marea F, NS5 y Golfo-Titán. Las fuentes y el tokenizador mantienen sus [condiciones y atribuciones](https://github.com/cervanteslabs/parametro-golfo#licencia-y-contribuciones).
