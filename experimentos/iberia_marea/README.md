# Iberia Marea B

Marea aprende cuándo recurrir a una continuación que ha visto en el corpus. La red recibe las estadísticas disponibles **antes de leer la fila** y una señal de si la memoria acertó la predicción anterior. El índice de cada corte queda congelado. La inferencia no accede al dataset, no compila extensiones y no comparte información entre ejemplos.

## Datos y modelo

Se utiliza el primer fichero de [rubenfb23/parametro-golfo-train](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285), en orden, sin barajar. Cada fila tiene 1.001 tokens para 1.000 predicciones. Se recorren las primeras 500.000 filas y se vuelve a la fila cero para completar el cómputo. El entrenamiento parte de una inicialización aleatoria. El código procede en parte de NS5 y Alberti v4. Las fuentes y sus licencias figuran en [NOTICE](NOTICE) y [NOTICE-ns5](NOTICE-ns5).

- El tronco tiene 18 capas de ancho 512. Usa atención GQA de seis cabezas de consulta y dos de clave/valor, un experto compartido y selección dispersa de expertos por token. Combina Canon, Soft-XSA, tablas léxicas, Engram, morfología, dos distribuciones generativas y ramas de copia.
- El optimizador usa NorMuon con cinco iteraciones de Newton–Schulz en los expertos, AdEMAMix selectivo y AdamW. El lote tiene 64 filas. Se acumulan gradientes antes de actualizar la red. Se guarda en cada corte la media móvil exponencial con tasa `max(1/paso, 0.002)`. Los pesos sin promediar del final solo se guardan para diagnóstico.
- La ponderación por lengua y fuente sigue tres fases. Además de su uso para la ponderación y el balance de carga, las etiquetas permiten construir ocho histogramas de frecuencias en cada prefijo. El módulo de inferencia recibe los ID del tokenizador oficial.

### Recuperación causal

1. [marea.cpp](marea.cpp) agrupa las ocurrencias por trigrama y conserva su orden cronológico. Para cada contexto consulta hasta las 128 observaciones más recientes de **filas anteriores**. No cruza marcadores de documento. Las consultas de una fila preceden a la inserción de sus propias continuaciones. Tras completar la primera vuelta, [prepare.py](prepare.py) permite reutilizar un índice de las 500.000 filas ya vistas para las repeticiones. En cada consulta se excluye el bloque de 1.024 filas al que pertenece la fila consultada. El constructor calcula de antemano el registro de las primeras 280.000 filas con esa exclusión. El entrenamiento solo lee las 265.440 repeticiones reales después de agotar las filas únicas.
2. Los sufijos de longitud 3, 4 y 5 se comparan exactamente. Las extensiones a 6, 8 y 12 usan etiquetas compactas y admiten colisiones. El historial puede contener más de una continuación. Se conservan el número de coincidencias, el apoyo a la continuación reciente y los aciertos del objetivo por orden, además de la propuesta del sufijo más largo.
3. [modeling_marea.py](modeling_marea.py) aprende los pesos de mezcla a partir del estado neuronal, las ramas de copia, el apoyo y la probabilidad generativa de la propuesta. Los aciertos del objetivo actual solo se usan para la pérdida. Para la siguiente posición se desplazan un paso, cuando el token ya forma parte de la entrada. Se reinicia la señal en el límite del documento. La pérdida principal es 75 % de la mezcla y 25 % de la red, además de los términos auxiliares.
4. [package.py](package.py) construye el índice de cada corte solo con su prefijo de filas distintas. El paquete intermedio tiene dos fragmentos safetensors, uno para la red y otro para el índice. La evaluación en FP32 despacha las rutas en bloques de 64 sin límite de capacidad por experto. Ningún token se descarta.

### Construcción del modelo publicado

[interpolar.py](interpolar.py) usa en el último corte los parámetros de las EMA del 100 % y el 75 % de esta ejecución con pesos fijos 0,8 y 0,2. Se incluyen los de la compuerta, y se conservan los búferes del 100 %. Se sigue la idea de [fj-blanco](https://github.com/cervanteslabs/parametro-golfo/pull/254) y [VictorUceda](https://github.com/cervanteslabs/parametro-golfo/pull/274). Cada corte anterior utiliza su propia EMA.

[vocabulario.py](vocabulario.py) genera el tercer fragmento a partir del tokenizador y las filas únicas del corte. Incluye restricciones de BPE y UTF-8, continuaciones de palabras observadas e histogramas por lengua y fuente. [embalar.py](embalar.py) añade este fragmento y adjunta [lectura.py](lectura.py) al módulo de modelado. El paquete se carga sin acceso al corpus ni a una base de datos externa.

El lector `low_r0.4` calcula una mezcla finita de distribuciones normalizadas. Modula las contribuciones de la memoria, la copia y la grafía, la temperatura y las frecuencias del dominio. Cada predicción solo actualiza los pesos de mezcla para las posiciones siguientes, una vez conocido el token. La evidencia se reinicia al comienzo de la ventana y tras un separador. Las restricciones del tokenizador y los dos símbolos especiales reciben una penalización finita de log(256) antes de aplicar la temperatura. La inferencia no usa la lengua ni la fuente de la muestra. Estas ideas amplían el enfoque de [Baciyelmo v2](https://github.com/cervanteslabs/parametro-golfo/pull/264).

Las ocho combinaciones de recuperación y copia, cinco temperaturas inversas, dos pesos de presencia y nueve perfiles de frecuencias forman 720 distribuciones. Se construyen en dos recorridos de la salida de una misma red. Se acumula la evidencia de los tokens anteriores con potencia 0,4. Las distribuciones se reinician en cada documento o ventana. La selección de la lectura se hizo con cortes tempranos, usando 1.600 filas de desarrollo de los índices [460.000, 480.000) y otras 1.600 de confirmación de [480.000, 500.000). Para cada control se usaron pesos e índices de un prefijo anterior. En las ejecuciones completas las 500.000 filas se recorren en su orden original.

## Reproducción desde la raíz

Se ha probado con Linux, una RTX 5090 de 32 GB, Python 3.12.16, PyTorch 2.14.1+cu130 y Triton 3.8.0. El entrenamiento requiere una instalación CUDA con `torch.nn.functional.grouped_mm`. El constructor usa C++17 y OpenMP. Para entrenar y empaquetar en un único equipo conviene reservar 100 GB de disco y 30 GiB de RAM. Las sumas en GPU pueden cambiar ligeramente entre versiones y ejecuciones.

Con PyTorch y Triton instalados, preparar el entorno y los datos una vez.

```bash
python -m pip install 'transformers==4.57.6' 'lm_eval[hf]==0.4.13' 'datasets==4.4.2' \
  'huggingface_hub==0.36.2' 'numpy==2.6.0' 'pyarrow==27.0.0' 'safetensors==0.8.0'
D=experimentos/iberia_marea
C=resultados/marea/cache
mkdir -p "$C"
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
g++ -std=c++17 -O3 -march=native -fopenmp "$D/marea.cpp" -o "$C/marea"
MAREA_BUILDER="$C/marea" python "$D/test_marea.py"
python "$D/test_integrity_w7.py"
python "$D/test_interpolar.py"
python "$D/test_lectura.py"
python "$D/prepare.py" --cache-dir "$C" --builder "$C/marea" --replay
```

[prepare.py](prepare.py) comprueba el SHA-256 del tokenizador, del primer fichero de datos al descargarlo, de las matrices de tokens, lenguas y fuentes y de los 10 GB del registro cronológico. En caso de fallo de verificación, revisar los ficheros antes de reutilizar la caché.

### Entrenamiento de referencia

```bash
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=resultados/marea/red-s101
H=resultados/marea/hf-s101
P=resultados/marea/modelo-s101
python -u "$D/train.py" --out "$R" --cache-dir "$C" --preset alberti_v4_b_moe128g \
  --seed 101 --max-rows 765440 --wrap-rows 500000 --batch 64 --micro 8 \
  --cuts 10,25,50,75,100 --ademamix --ema-rate 0.002 --expert-ns-iters 5 \
  --memory-stats "$C/memory/train.bin" --save-raw-ck100 \
  --replay-stats "$C/memory/repeat.bin" --cfg moe_experts=192 --cfg moe_expert_dim=96 --cfg moe_topk=8 --cfg moe_shared_dim=512 --cfg neural_aux=0.25
```

Se usan 192 expertos de ancho 96, top 8, un experto compartido de ancho 512 y 11.960 pasos. Se repiten 265.440 filas. Las copias de recuperación se guardan entre pasos completos. Para reanudar, repetir el comando con la misma receta y directorio. Un estado de recuperación contiene objetos de Python y solo debe leerse si se generó localmente. Los modelos distribuibles usan exclusivamente safetensors.

### Empaquetado y controles

```bash
python "$D/package.py" --tokens "$C/shard_0_tokens.uint16" --builder "$C/marea" \
  --indices "$C/indices" --run "$R" --out "$H"
python "$D/check_prefix.py" --tokens "$C/shard_0_tokens.uint16" \
  --stats "$C/memory/train.bin" --indices "$C/indices" --rows 76544 191360 382720
python "$D/vocabulario.py" --cache-dir "$C" --indices "$C/indices" --base "$H"
python "$D/embalar.py" --base "$H" --indices "$C/indices" --out "$P" --profile low_r0.4
for ck in ck_010 ck_025 ck_050 ck_075 ck_100; do
  python "$D/verify_hf.py" "$P/$ck" "$P/controles/$ck.json" --reader "$D/lectura.py" \
     --tokens "$C/shard_0_tokens.uint16"
done
```

Para empaquetar un subconjunto en una carpeta sin ese corte, usar por ejemplo `--cuts 10,25`. Los controles comprueban el mapeo de tensores, la carga local de código revisado, la normalización, la NLL, la independencia del futuro y del lote y el efecto de la memoria. Los índices finales comparten los datos de las 500.000 filas. Los tres primeros usan 76.544, 191.360 y 382.720 filas.

### Examen oficial

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py "$P" \
  --salida "$R/examen" --device cuda:0 --batch-size 1 \
  --model-args-extra trust_remote_code=True,dtype=float32
```

El evaluador fija el prefijo 1. La ventana es de 1.000 tokens. Se evalúan los 600 documentos de la versión 1.2 y se pondera el BPB de ES, CA, GL y EU por 0,4/0,2/0,2/0,2. Para desarrollo solo se usan filas del primer fichero posteriores a los prefijos de cortes tempranos, nunca el examen.

## Presupuesto

[flops_audit_w7.py](flops_audit_w7.py) mide el cálculo de la red y su retropropagación en el camino equivalente con productos explícitos. Separa el coste por fila del coste por microlote con medidas de una y dos filas. Incluye el trabajo de los expertos elegidos, proyecciones de memoria, convoluciones, optimizador, EMA, índices y reservas para operaciones elemento a elemento. Se presupuesta la matriz cuadrada de atención completa incluso si se omiten posiciones enmascaradas. El constructor del índice ordena y agrupa enteros en CPU sin pasos de optimización. El coste de evaluación se informa aparte.

El recuento 6ND activo incluye las filas consultadas en las tablas léxicas y de Engram, todos los parámetros de morfología y las tablas de valor completas. Cada entrada de las tablas de consulta que no se lee queda fuera del recuento activo. La receta guarda también una sensibilidad que asigna todas las filas de esas tablas a todos los tokens. Esa convención superaría el límite. El índice congelado se declara en el total de elementos de los safetensors. No tiene gradientes ni se multiplica entero por cada token.

El modelo tiene 675.887.581 parámetros aprendidos y 61.036.893 activos por token. Con 765.440.000 objetivos, 6ND activo da 280.320.476.267.520.000 FLOPs. La estimación con atención cuadrada y reservas da 297.431.834.056.922.760 FLOPs. Al máximo de ambas cuentas se añaden 2.027.662.743 FLOPs, tres por parámetro, por la interpolación final. Se declaran **297.431.836.084.585.503 FLOPs** con un límite de 300.000.000.000.000.000.

Los cálculos de desarrollo se ejecutan en copias de los cortes tempranos, fuera del entrenamiento y sin actualizar los pesos. Los índices, la grafía y los histogramas se obtienen mediante recuentos y operaciones enteras. La mezcla de lectura es una operación de inferencia. Las medidas del entrenamiento corresponden a una sola ejecución.

## Resultados de la ejecución

El entrenamiento usó NVIDIA GeForce RTX 5090 y acumuló 5,8279 horas de GPU, a 36483,2 objetivos por segundo, con 27,92 GB de memoria máxima asignada. Se evaluó en una NVIDIA GeForce RTX 4070 con PyTorch 2.11.0+cu128, FP32 y lote de una ventana. Cada corte se midió en los 600 documentos, sin ajustar el modelo con el examen. El evaluador registró 521 segundos para el último corte y 41,9 minutos para los cinco en total. Son los tiempos de lm-eval y dependen del equipo. [JSON filtrado del corte final](results_ck_100.json).

| Corte | Objetivos | ES | CA | GL | EU | BPB ponderado |
|---|---:|---:|---:|---:|---:|---:|
| ck_010 | 76.544.000 | 1,051436 | 1,174765 | 1,225343 | 1,337988 | 1,168194 |
| ck_025 | 191.360.000 | 0,945238 | 1,043769 | 1,098095 | 1,193731 | 1,045214 |
| ck_050 | 382.720.000 | 0,895680 | 0,982221 | 1,036748 | 1,120467 | 0,986159 |
| ck_075 | 574.080.000 | 0,871533 | 0,950049 | 1,004446 | 1,081775 | 0,955867 |
| ck_100 | 765.440.000 | 0,857465 | 0,930418 | 0,985667 | 1,059285 | 0,938060 |

En las pruebas de [verify_hf.py](verify_hf.py) de los cinco cortes, la máxima diferencia de logprobabilidad al cambiar el futuro, truncar la entrada, cambiar el lote, cambiar su orden o repetir una consulta fue 0. El corte final contiene 675.887.581 parámetros aprendidos, 615.454.578 enteros del índice principal, 54.141.452 elementos de grafía y frecuencias y 600.283 elementos en otros búferes. El total que cuenta el verificador es 1.346.083.894.

La comparación con la base NS5 ([#251](https://github.com/cervanteslabs/parametro-golfo/pull/251)) agrupa varios cambios en una ejecución. Una sola semilla no permite atribuir el resultado a un componente concreto. Para evaluar, el lector reutiliza una sola pasada de la red y calcula varias distribuciones de salida. Esto añade coste de inferencia y memoria para el índice. Los sufijos compactos pueden colisionar y el modelo puede reproducir fragmentos de sus datos de entrenamiento.
