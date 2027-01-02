# GolfoUltra v8 con memoria de frases y seis rutas

En Minigolfo, la red sola obtiene 0,937564 BPB ponderado. Con las compuertas calibradas y seis rutas, el último corte obtiene **0,931371**. El cambio conjunto es de −0,006194 BPB con la semilla 101. Esta comparación no permite atribuir la mejora a una sola pieza.

[Pesos por corte](https://huggingface.co/Iker/golfo-ultra-v8-posthoc-s101) · [Resultado final filtrado](results_ck_100.json) · [Configuración de entrada](config_gu824.json)

| Corte | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|
| `ck_010` | 1,073316 | 1,211337 | 1,262898 | 1,372551 | 1,198684 |
| `ck_025` | 0,946895 | 1,044366 | 1,102696 | 1,196707 | 1,047512 |
| `ck_050` | 0,892672 | 0,978507 | 1,034794 | 1,119444 | 0,983618 |
| `ck_075` | 0,867405 | 0,944796 | 1,000051 | 1,079387 | 0,951808 |
| `ck_100` | 0,850854 | 0,922285 | 0,977919 | 1,054942 | 0,931371 |

## Qué cambia respecto al baseline

Entrenamos desde cero un decodificador causal de 16 capas y ancho 576. La atención GQA utiliza 6 cabezas de consulta, 2 de clave y valor y dimensión 64 por cabeza. Doce capas usan atención local SWA-256 alineada a bloques de 128. Cada cuarta capa es global. La ventana sigue siendo de 1.000 tokens. Las máscaras y las posiciones se reinician en `<eos>`.

Cada capa combina un experto compartido con 10 de 768 expertos de ancho 96 por token. Hay conexiones entre capas, tablas léxicas, señales morfológicas y una mezcla de salida que puede copiar del contexto causal. Usamos Muon con cinco iteraciones, tres en espacio de Gram para los expertos, AdamW por grupos y AdEMAMix en embeddings y cabeza. El lote tiene 64 filas, con microlotes de 16 y EMA de 0,998.

### Qué contiene cada corte

- Las tablas de n-gramas de órdenes 3 a 7 y el índice de frases usan únicamente el prefijo ya visto. Los cinco prefijos contienen 78.400, 196.032, 392.064, 500.000 y 500.000 filas. La búsqueda parte de cuatro tokens, contrasta hasta 32 hacia atrás y se detiene al cambiar de documento. La corrección BPE resta 7 a los logaritmos de probabilidad de pares incompatibles salvo excepciones observadas en ese prefijo. Después se normaliza.
- Los cuatro primeros cortes usan sus propios pesos, las compuertas iniciales y la ruta normal. El último interpola los parámetros entrenables de las medias móviles del 100 % y el 75 % con pesos 0,8 y 0,2. Conserva los búferes del último corte. Congelamos esa red y ajustamos 23.977 parámetros de las compuertas de n-gramas y frases.
- En `ck_100` la ruta habitual pesa 0,5. Otras cinco pesan 0,1 cada una. Dos intercambian el décimo experto por el undécimo, una siempre y otra si el margen es inferior a 0,5. Las tres restantes eligen 11, 12 y 9 expertos. Se mezclan probabilidades. Las seis pasadas aumentan el coste de inferencia.

## Datos y cómputo

Usamos la [revisión oficial del dataset](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285) y el tokenizador del proyecto. Cada fila aporta 1.000 objetivos, sin barajar ni concatenar filas. Tras las 500.000 primeras, la red vuelve a la fila inicial y procesa 284.128 más. La calibración continúa con las 2.048 siguientes, en lotes de dos. Son **286.176 filas repetidas y 786.176.000 tokens**. El examen se usa únicamente para evaluar.

Durante el ajuste se excluye del índice el intervalo [249.600, 312.000), que contiene las filas de calibración [284.128, 286.176), con índices desde cero. El panel de las últimas 1.024 filas predice antes de actualizar y reutiliza el lote actual. No aporta ejemplos extra. Los índices finales se reconstruyen con las 500.000 filas permitidas.

Los cortes se guardaron en los pasos 1.225, 3.063, 6.126, 9.189 y 12.252 de la red. Al sumar la calibración final representan aproximadamente el 9,951 %, 24,882 %, 49,763 %, 74,645 % y 100 % del cómputo total. El último incluye también el ajuste posterior.

| Concepto | FLOPs |
|---|---:|
| Matrices activas, 6 × 51.073.672 × 784.128.000 | 240.289.777.668.096.000 |
| Relleno de expertos | 3.196.782.813.118.464 |
| Morfología | 276.226.639.921.152 |
| Atención | 35.164.610.944.303.104 |
| Punteros y reserva para operaciones elemento a elemento | 3.858.882.078.720.000 |
| Lectura delta | 1.204.420.608.000.000 |
| Optimizador, recorte y EMA | 12.992.112.518.128.944 |
| **Red** | **296.982.813.270.287.664** |
| Interpolación, pasadas congeladas, rutas adicionales, compuertas y reservas | 1.413.320.350.748.412 |
| **Total** | **298.396.133.621.036.076** |

[Auditoría de la red](flops_audit.json) y [auditoría posterior](posthoc_audit.json). Para FlexAttention se cuentan completos los bloques ejecutados, con 344.064 pares por capa local y 589.824 por capa global en cada fila. Se cobran nueve productos por par, dos hacia delante y siete hacia atrás, a 2 × 6 × 64 FLOPs por producto. El contraste con `FlopCounterMode` comprueba las matrices lineales y los productos por lotes en la variante de referencia densa. Para la calibración se presupuestan 8.192 pasadas de fila congeladas incluidas las del panel, rutas más anchas, ajuste, optimizador y reservas explícitas. Construir los índices con enteros no añade FLOPs. La evaluación queda fuera del entrenamiento.

El resumen de la red en una NVIDIA H200 registra 11.214 s (3,11 horas GPU), 69.927 tokens/s y 60,41 GiB de VRAM máxima. Esas tres medidas cubren el entrenamiento neuronal. No se registraron por separado para la calibración, cuyo cómputo sí está incluido.

## Cómo reproducirlo

Ejecutar desde la raíz del repositorio en Linux con una H200. La ejecución original usó Python 3.12 y PyTorch `2.14.0a0+4fdf77b940.nv26.08` con CUDA 13.4. Se requiere una compilación con FlexAttention y `torch._grouped_mm`. Usar un entorno con ese PyTorch y las dependencias de evaluación indicadas. Los directorios de resultados deben ser nuevos.

```bash
python -m pip install 'lm_eval[hf]==0.4.13' 'transformers==4.57.6' 'datasets==3.6.0' pyarrow safetensors accelerate
exp=experimentos/golfo-ultra-v8-posthoc-s101
export PYTHONPATH="$PWD/$exp${PYTHONPATH:+:$PYTHONPATH}"
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python "$exp/pg_posthoc/test_posthoc_v9.py"
hf download rubenfb23/parametro-golfo-train --repo-type dataset \
  --revision afaac338583a34e7437504a26f2bfb12f7424285 \
  --include 'data/train-00000-*' --local-dir datos/hf

python -m pg_trainer.train --config "$exp/config_gu824.json"
base=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["out"])' "$exp/config_gu824.json")
out=resultados/golfo-ultra-v8-posthoc-s101
CUBLAS_WORKSPACE_CONFIG=:4096:8 python "$exp/pg_posthoc/fit_posthoc_v9.py" \
  --device cuda --source "$base" --output "$out" \
  --shard datos/hf/data/train-00000-of-00004.parquet --cache resultados/cache-golfo-ultra \
  --interp-ck075-weight 0.2 --rutas rutas6 --table-device auto

for corte in ck_010 ck_025 ck_050 ck_075 ck_100; do
  modelo="$out/publico/$corte"
  python "$exp/pg_posthoc/release.py" "$out/$corte" "$modelo"
  python -m lm_eval --model hf \
    --model_args "pretrained=$PWD/$modelo,trust_remote_code=True,dtype=float32,max_length=1000,prefix_token_id=1" \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
    --batch_size 4 --output_path "$out/eval/$corte"
  python evals/bpb_heldout/tools/bpb_ponderado.py "$out/eval/$corte"
done
```

El ajuste genera artefactos locales de trabajo con las filas tokenizadas. **Solo se publican los cortes de `publico/`**. El empaquetador quita el tensor `corpus`. Al primer uso, el modelo recupera el primer fichero oficial mediante Hugging Face Hub, verifica por SHA-256 el prefijo correspondiente y lo guarda en memoria como búfer no persistente. Hace falta acceso al dataset o tener esa revisión en la caché. Los índices, compuertas y parámetros permanecen en safetensors. Conviene revisar el código antes de habilitar `trust_remote_code`.

El último corte tiene 1.726.420.989 parámetros aprendidos. La auditoría local contabiliza 3.388.426.150 elementos con las filas incluidas. El fichero publicado contiene **2.887.926.150** elementos según `verificar.py`, que suma también los índices y demás búferes. Los 51.073.672 activos son los de las matrices de la red por token en entrenamiento, con diez expertos. Las compuertas se contabilizan aparte en el ajuste.

## Procedencia

La referencia es el baseline de CervantesLabs. La red se entrenó desde cero. Agradecemos a Iznardo y Neorichi los precedentes de Alberti y los expertos finos con splines ([#193](https://github.com/cervanteslabs/parametro-golfo/pull/193), [#212](https://github.com/cervanteslabs/parametro-golfo/pull/212)), a pablosanchezcontento-afk la memoria de n-gramas ([#267](https://github.com/cervanteslabs/parametro-golfo/pull/267)), a CalvoSeko las frases, la compuerta y los pares BPE ([#283](https://github.com/cervanteslabs/parametro-golfo/pull/283)), a VictorUceda y Neorichi las mezclas de rutas ([#304](https://github.com/cervanteslabs/parametro-golfo/pull/304), [#321](https://github.com/cervanteslabs/parametro-golfo/pull/321)) y a FranciscoAndreo la referencia de memoria larga y lectura adaptativa de Marea F ([#325](https://github.com/cervanteslabs/parametro-golfo/pull/325)).

El código propio se ofrece bajo Apache-2.0. El optimizador adapta partes de [nanochat](https://github.com/karpathy/nanochat/blob/92d63d4/nanochat/optim.py) de Andrej Karpathy, con [licencia MIT](pg_trainer/LICENSE.nanochat) y las atribuciones de `optim.py`. Los datos conservan [sus licencias y atribuciones](../../README.md#licencia-y-contribuciones).
