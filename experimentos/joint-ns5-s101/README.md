# joint-ns5-s101: dropout de memoria en la segunda pasada, con control emparejado

Estudiamos si mantener un mínimo de dropout de 0,18 en la memoria léxica y Engram al repetir datos mejora el BPB. A partir del mismo estado en el paso 7.813 entrenamos dos ramas con la semilla 101. La mejora fue de 0,366 mBPB en el modelo sin interpolación ni frases y de 0,170 mBPB después de aplicar ambas técnicas. El intervalo del 95 % por remuestreo emparejado de documentos fue de 0,089 a 0,252 mBPB para la comparación final. Queda por medir la variación entre semillas.

## Qué cambia respecto a la base (#268)

Parte de `moe128-memoria-conjunta` (PR #267 y #268, de `pablosanchezcontento-afk`), entrenada desde cero con la semilla 101 sobre las primeras 500.000 filas de `rubenfb23/parametro-golfo-train` (revisión `afaac338583a34e7437504a26f2bfb12f7424285`).

Los cambios son cuatro:

1. Newton-Schulz de 5 iteraciones (4 + 1 de pulido) en los expertos MoE 3D (`--expert-ns-iters 5`, como en la PR #251 de Neorichi).
2. Un mínimo de 0,18 en el dropout de `lex_v6` y las tres capas `Engram` a partir de la primera fila repetida (paso 7.814 en adelante, `--repeat-memory-dropout-floor 0.18`). Para medir este cambio aparte, el entrenamiento se para en el paso 7.813 (`--stop-at-step 7813`) y desde ese mismo estado (`--fork-from`, con pesos, EMA, optimizador y RNG de CPU y CUDA) se bifurcan la rama principal (`T`, mínimo 0,18) y un control emparejado (`A`, mínimo 0,0).
3. Interpolación 80/20 en `ck_100` (`0,80 · EMA_100 + 0,20 · EMA_075` en FP32, como en #253/#254 y #273/#274), aplicada solo a los 714.224.790 parámetros entrenables de la red W7 antes de añadir las tablas. Los 4.616 parámetros de la compuerta `ng_*` y todos los búferes se quedan como en `ck_100`. Los cortes `ck_010` a `ck_075` no se interpolan.
4. Memoria de frases y reglas léxicas BPE de Baciyelmo v2 (`fj-blanco/baciyelmo-v2@65001e7060dc4255c281f3dfadb1f6f6592c1c2c`, PR #264/#265 y vectorización de #275) en los cinco cortes, respetando el prefijo de filas visto en cada corte (`76.480`, `191.232`, `382.464`, `500.000`, `500.000`), y evaluación en FP32 aislada por fila (`eval_row_isolated=True`, ventana fija de 1.000 tokens).

La diferencia total frente a `#268` (`0,942923` a `0,938964`, `-3,959 mBPB`) junta todos estos cambios y la diferencia de hardware y entorno. El efecto propio del mínimo de dropout de 0,18 es el que mide el control emparejado desde el paso 7.813.

También probamos una calibración causal de prefijo sin parámetros (`inference/prefix_calibration.py`) antes de tocar el examen, sobre `#268 ck_050` y las 2.048 filas `[382464, 384512)` no vistas hasta ese corte. Solo mejoró `+0,1515 mBPB` en conjunto (por debajo del umbral fijado de `0,20 mBPB`), con mediana por fila de `-0,191 mBPB` y mejora en solo el `35,3 %` de las filas. El diagnóstico de repetición empeoró `-0,2440 mBPB` porque la masa predicha de repetición en la ventana (`47,21 %`) ya coincidía con la tasa real (`47,31 %`). Se dejó desactivada antes de cualquier evaluación oficial.

## Parámetros y búferes

`leaderboard/verificar.py` cuenta todos los elementos de los tensores guardados en `ck_100/*.safetensors`. En `envio.json` declaramos ese número (`1.851.408.231`) para que coincida con el verificador, pero los pesos entrenables y los búferes de búsqueda son cosas distintas:

| Bloque en `ck_100` (`T_IP`) | Tipo | Elementos | Notas |
|---|---|---:|---|
| Red W7 (`alberti_v4_b_moe128g`) | Pesos entrenables (FP32) | 714.224.790 | Interpolados 80/20 en `ck_100` |
| Compuerta `ng_*` | Pesos entrenables (FP32) | 4.616 | Sin interpolar |
| **Suma de pesos entrenables** | | **714.229.406** | **Activos por token: 65.168.926** |
| Búferes de la red W7 (tablas del tokenizador, morfología y `router_bias`) | Búferes (`int64`/`float32`) | 599.131 | No entrenables |
| Tablas de conteo `R` (`ng_ck/cb/cs/pk/pa`, órdenes 3 a 7) | Búferes (`int64`/`int32`) | 601.177.934 | No entrenables |
| Búferes de frases y BPE (`br_index/edges/flags/bpe`) | Búferes (`int64`/`uint8`) | 535.401.760 | 495.375.439 registros, 6.422.737 aristas |
| **Total serializado en `safetensors`** | | **1.851.408.231** | Coincide con `verificar.py` |

En los demás cortes de `T_IP`, el total de elementos en `safetensors` es `890.245.988` (`ck_010`), `1.149.492.190` (`ck_025`), `1.572.627.455` (`ck_050`) y `1.851.408.231` (`ck_075`).

## Cómputo

- Datos: `rubenfb23/parametro-golfo-train@afaac338583a34e7437504a26f2bfb12f7424285` (shard 0 verificado por SHA-256 `1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766`).
- Recorrido: 500.000 filas distintas y 264.992 filas repetidas, 764.992.000 tokens objetivo en 11.953 pasos (`batch=64`, `micro=32`, contexto 1.000, 1,53 vueltas).
- `6 × N_act × D`: `6 × 65.168.926 × 764.992.000 = 299.122.242.231.552.000` FLOPs.
- Cuenta causal extendida (`flops_audit_w7.py` con NS-5 en expertos 3D): `289.077.340.945.774.378` FLOPs (modelo y atención causal `268,954e15`, optimizador NorMuon/NS-5 + AdEMAMix `19,295e15`, Canon `0,705e15`, reserva ROSA `0,098e15`, EMA `0,026e15` e índices hash `0,343e12`).
- Interpolación 80/20 en `ck_100`: `+2.142.674.370` ops FP32 (`3 × 714.224.790`).
- Total declarado (`máximo + interpolación`): **299.122.244.374.226.370** FLOPs (`0,293 %` por debajo de `3 × 10¹⁷`).
- Sensibilidad conservadora: si se sumara el cribado de desarrollo de 2.048 filas sobre `#268 ck_050` (`+5,12 × 10¹⁴` FLOPs), el total quedaría en `299.634.244.374.226.370` (`0,122 %` por debajo de `3 × 10¹⁷`).
- Ejecución de `T`: 1 × NVIDIA H200, `2,2114` horas de GPU (con dos reanudaciones), `96.092,6 tok/s`, pico de VRAM `77,49 GB`. En inferencia FP32 aislada por fila (`B=8` en H200), `T_IP ck_100` corre a `10.700,6 tok/s` (`0,7476 s/lote`).

## Resultados (examen v1.2-2026-12-28, 600 documentos, ventana de 1.000 tokens)

Evaluado con `lm_eval 0.4.13`, `transformers 4.57.6`, `prefix_token_id=1`, `dtype=float32`, `trust_remote_code=True`, `batch_size=8` y sin `--limit`.

### Cinco cortes de `T_IP`

| Corte | Paso / Tokens | Tabla / Filas `P` | ES | CA | GL | EU | **BPB ponderado** |
|---|---:|---|---:|---:|---:|---:|---:|
| `ck_010` | 1.195 / 76,48 M | `S1` / 76.480 | 1,055499 | 1,178202 | 1,230495 | 1,341508 | **1,17224047747621358** |
| `ck_025` | 2.988 / 191,23 M | `S3` / 191.232 | 0,946047 | 1,043970 | 1,100896 | 1,194106 | **1,04621320903362058** |
| `ck_050` | 5.976 / 382,46 M | `S6` / 382.464 | 0,897095 | 0,983152 | 1,039057 | 1,122484 | **0,98777653443556738** |
| `ck_075` | 8.964 / 573,70 M | `R` / 500.000 | 0,872328 | 0,950267 | 1,006223 | 1,083738 | **0,95697693711913606** |
| `ck_100` | 11.953 / 764,99 M | `R` / 500.000 + `I(80/20)` | 0,858208 | 0,930352 | 0,986911 | 1,061140 | **0,93896397359591076** |

### Comparación emparejada en `ck_100` (5.000 réplicas por documento, semilla `20261228`)

El remuestreo mide la variación debida a los 600 documentos del examen para estos pesos fijos; no mide la variación entre semillas de entrenamiento.

| Variante (`ck_100`) | Control `A` (mín. 0,0) | Rama `T` (mín. 0,18) | `A − T` (mBPB) | IC 95 % (mBPB) | `P(A > T)` |
|---|---:|---:|---:|---|---:|
| Sin `I` ni `P` | 0,941329 | 0,940964 | +0,3658 | `[+0,2684, +0,4605]` | 1,0000 |
| `+ I` (80/20) | 0,940019 | 0,939831 | +0,1881 | `[+0,1079, +0,2694]` | 1,0000 |
| `+ I + P` | 0,939134 | 0,938964 | +0,1700 | `[+0,0889, +0,2524]` | 1,0000 |

## Cambios solo de empaquetado frente a los hashes congelados

Los tres archivos del modelo y del optimizador coinciden byte a byte con los hashes SHA-256 guardados antes de la evaluación oficial. Los otros siete solo cambiaron rutas por defecto o rutas a los avisos `NOTICE` para vivir en `experimentos/joint-ns5-s101/`:

| Fichero | SHA-256 congelado | SHA-256 en esta carpeta | Cambio |
|---|---|---|---|
| `modeling_w7ngj.py` | `9d2e1c4e34b3...` | `9d2e1c4e34b3...` | Ninguno |
| `optim_w7.py` | `c0721ec1b7c6...` | `c0721ec1b7c6...` | Ninguno |
| `inference/modeling_joint_ns5.py` | `ddf147ff8f7a...` | `ddf147ff8f7a...` | Ninguno |
| `train_w7ng.py` | `ee8488ea57a4...` | `41ac8c8b182c...` | Valor por defecto de `--cache-dir` |
| `stages.sh` | `44e2cf9986c2...` | `ab5774813a19...` | Ruta de la carpeta y defaults relativos |
| `modal_research.py` | `e1c80d7fef2b...` | `3d5fc5a99ead...` | Ruta `EXP` al directorio del experimento |
| `inference/export_candidate.py` | `8ca23611d4a7...` | `39589f7138cc...` | Rutas locales a `LICENSE` y `NOTICE*` |
| `inference/screen_dev.py` | `722c6fd56948...` | `5f9103ad5410...` | Defaults de `--datos` y `--cache` |
| `inference/verify_gpu_checkpoint.py` | `bd4d4b11296e...` | `39900237dadd...` | Default de `--datos` |
| `inference/modal_eval.py` | `05cf037de257...` | `dc8699dad2eb...` | Rutas del contenedor a `experimentos/joint-ns5-s101/` |

## Reproducción

Desde la raíz del repositorio con Python 3.12 (dependencias fijadas en `experimentos/joint-ns5-s101/requirements.txt`):

```bash
python3 -m venv .venv && . .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r experimentos/joint-ns5-s101/requirements.txt
```

### Comprobaciones locales en CPU (ejecutadas sobre esta rama)

```bash
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests -v
python experimentos/joint-ns5-s101/test_fork.py
python -m unittest experimentos/joint-ns5-s101/test_prefix_calibration.py -v
python -m unittest experimentos/joint-ns5-s101/inference/test_inference.py -v
bash -n experimentos/joint-ns5-s101/stages.sh
```

### Entrenamiento, tablas, exportación y evaluación (GPU NVIDIA H200)

```bash
export RESEARCH_ROOT=resultados/joint-ns5-s101
export MINIGOLFO_CACHE=resultados/joint-ns5-s101/datos
export SEED=101
export STAGE_DEADLINE_UNIX=$(( $(date +%s) + 21600 ))

bash experimentos/joint-ns5-s101/stages.sh cache
bash experimentos/joint-ns5-s101/stages.sh tables
bash experimentos/joint-ns5-s101/stages.sh prefix 7813
bash experimentos/joint-ns5-s101/stages.sh primary
# Control emparejado opcional desde el mismo estado en el paso 7.813:
# bash experimentos/joint-ns5-s101/stages.sh control

# Auditoría de FLOPs:
PYTHONPATH=experimentos/joint-ns5-s101 python experimentos/joint-ns5-s101/flops_audit_w7.py \
  --preset alberti_v4_b_moe128g --max-rows 765000 --batch 64 --micro 32 --expert-ns-iters 5

# Exportar los cinco cortes de T_IP (I solo en ck_100, P en los cinco):
python experimentos/joint-ns5-s101/inference/export_candidate.py \
  --prefix-run resultados/joint-ns5-s101/s101/prefix \
  --arm-run resultados/joint-ns5-s101/s101/primary \
  --tables resultados/joint-ns5-s101/tables \
  --out resultados/joint-ns5-s101/s101/candidates/T_IP \
  --cuts ck_010,ck_025,ck_050,ck_075,ck_100 \
  --phrase-cache resultados/joint-ns5-s101/phrase_cache \
  --interp --phrase --row-isolated

# Comprobación en GPU sobre filas de entrenamiento (nunca el examen):
python experimentos/joint-ns5-s101/inference/verify_gpu_checkpoint.py \
  resultados/joint-ns5-s101/s101/candidates/T_IP/ck_100 \
  --datos resultados/joint-ns5-s101/datos

# Evaluación oficial:
python evals/bpb_heldout/tools/evaluar_ejecucion.py \
  resultados/joint-ns5-s101/s101/candidates/T_IP \
  --salida resultados/evals/T_IP \
  --device cuda:0 --batch-size 8 \
  --model-args-extra trust_remote_code=True,dtype=float32 \
  --log-samples
```

En la comprobación en GPU archivada de la ejecución original sobre H200 (`T_IP ck_100`, filas de entrenamiento `[123, 45678]`, `eval_row_isolated=True` en FP32), todos los valores fueron finitos, `max |logsumexp| = 2,38e-7`, diferencia antes del token 250 `1,91e-6`, lote frente a fila sola `3,81e-6`, permutación de filas `3,81e-6`, truncamiento `1,91e-6`, relleno derecho `1,91e-6` y reinicio en `<eos>` `0,0`.

## Licencia y atribuciones

Publicado bajo Apache-2.0 (`LICENSE`, `NOTICE` y los avisos `NOTICE-joint267`, `NOTICE-baciyelmo-v2`, `NOTICE-megafusion275`, `NOTICE-moe128-memoria` y `NOTICE-ns5`). Deriva de:

- `alberti-v4` (#193, Iznardo)
- `moe128-sobre-alberti-v4` (#212) y `moe128g-ns5` (#251, Neorichi)
- `moe128-memoria` (#246/#270) y `moe128-memoria-conjunta` (#267/#268, pablosanchezcontento-afk)
- `baciyelmo` (#253/#254) y `baciyelmo-v2` (#264/#265, fj-blanco)
- `ns5-memoria-interp` (#273/#274, VictorUceda)
- `mega-fusion-ns5` (#275/#276, EduardGilM)
