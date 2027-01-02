# moe128-memoria: moe128 + memoria de conteos de n-gramas de las filas de entreno

## Qué es

Parte de **moe128-sobre-alberti-v4** (Neorichi, PR #212, 0,9485), que a su vez parte de **alberti-v4** (Iznardo, PR #193). Los pesos de su red **no se tocan** en ninguno de los cinco cortes.

El único cambio es una capa fija a la salida. Es una memoria de conteos exactos de n-gramas (órdenes 3 a 7) sobre las filas de entreno que ese corte ya ha visto, mezclada con la distribución de la red mediante una compuerta pequeña (4.744 parámetros). La compuerta se ajusta en filas de entreno que no están en las tablas. El examen no se usa para nada.

Para cada orden c y cada posición t, la memoria busca el contexto de c tokens que acaba en t. Ese contexto da:

- B: las veces que se vio en las filas de entreno;
- A(v): las veces que fue seguido de cada token v (solo pares vistos al menos 2 veces);
- S: la suma de esas A guardadas.

La mezcla es

    p(v) = p_red(v) · (w0 + Σ_c w_c · (1 − S_c/B_c)) + Σ_c w_c · A_c(v)/B_c

y suma 1 por construcción. Los pesos w = softmax(compuerta) solo pueden ir a órdenes cuyo contexto está en la tabla (máscara). La compuerta suma dos términos:

- un MLP 18 → 64 → 6 sobre rasgos baratos: la entropía y el log-p máximo de la red, log(1+t) y, por orden, si hay contexto, log(1+B) y S/B;
- una capa lineal 523 → 6 sin sesgo, iniciada a cero, sobre el estado final de la red normalizado (rms_norm de x_final, 512) y los pesos de sus 11 ramas de salida (mix_probs).

Es estrictamente causal: solo mira ids[..t] y las tablas guardadas en el checkpoint.

## Resultado (examen v1.2, ventana de 1.000 tokens)

| | moe128 (PR #212) | con memoria | Cambio |
|---|---:|---:|---:|
| ES | 0,8666 | 0,8639 | −0,31 % |
| CA | 0,9381 | 0,9362 | −0,20 % |
| GL | 0,9975 | 0,9943 | −0,31 % |
| EU | 1,0737 | 1,0699 | −0,35 % |
| **Ponderado (ck_100)** | **0,94848** | **0,94564** | **−0,30 %** |

Los cinco cortes:

| Corte | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|
| ck_010 | 1,0588 | 1,1817 | 1,2355 | 1,3491 | 1,1768 |
| ck_025 | 0,9492 | 1,0474 | 1,1051 | 1,2014 | 1,0505 |
| ck_050 | 0,9006 | 0,9866 | 1,0450 | 1,1298 | 0,9925 |
| ck_075 | 0,8771 | 0,9548 | 1,0117 | 1,0914 | 0,9624 |
| ck_100 | 0,8639 | 0,9362 | 0,9943 | 1,0699 | 0,9456 |

`results_ck_0XX.json` y `results_ck_100.json` son la salida de `evals/bpb_heldout/tools/evaluar_ejecucion.py`, filtrada con `preparar_envio.filtrar`, con `trust_remote_code=True,dtype=float32` y los pesos de la revisión indicada abajo. ck_100 se evaluó con `--batch-size 1` en una RTX 5070 y los otros cuatro cortes con `--batch-size 8` en una B200. Repetir ck_100 en la B200 con `--batch-size 8` da el mismo ponderado (0,94564), con diferencias por lengua de 1e-6 o menos.

Pesos: [Pablosc528/minigolfo-moe128-memoria-s101](https://huggingface.co/Pablosc528/minigolfo-moe128-memoria-s101), revisión `e735b776d6123bafcce1345a527b55a61cc06d40`, con una carpeta por corte.

## Datos de cada corte

Cada corte usa solo filas que ya había visto en su entreno (pasos·p/100 × 64 filas, en el orden oficial). Las tablas y las filas de ajuste no se solapan:

| Corte | Filas vistas por la red | Tablas (filas) | Ajuste de la compuerta (filas) |
|---|---|---|---|
| ck_010 | 0–76.479 | 0–62.399 | 76.230–76.479 (250) |
| ck_025 | 0–191.231 | 0–187.199 | 190.932–191.231 (300) |
| ck_050 | 0–382.463 | 0–374.399 | 382.164–382.463 (300) |
| ck_075 | todas (0–499.999) | 0–499.199 | 499.600–499.999 (400) |
| ck_100 | todas (0–499.999) | 0–499.199 | 499.200–499.999 (800) |

## Cómputo

Se declara la base de moe128 (2,99101e17) más lo que añade esta memoria, en total **2,9941e17 ≤ 3e17**:

- **Pasadas hacia delante sin gradiente** de la red de cada corte sobre sus filas de ajuste: 2.050 filas × 1000 tokens. Cada fila cuesta 2·N_act·T = 2·65.164.310·1000 = 1,3033e11, más la atención causal (4·18·384·Σ(t+1) = 1,384e10). En total, 2,955e14.
- **Ajuste de la compuerta**: 250 pasos de Adam con el lote completo, 6 × 4.744 parámetros × 2,05e6 tokens × 250 = 1,46e13.
- **Tablas**: hash, ordenación y recuento con enteros, sin operaciones de coma flotante (unos 1e12 enteros en total).

Las pruebas para elegir la variante no entran en esa cuenta. Esas pruebas (otras 1.600 filas hacia delante y ajustes de compuertas en filas de entreno) suman unos 5e14. No usaron el examen. Para el campo `tokens`, las 2.050 filas de ajuste cuentan como filas repetidas: no se lee ninguna fila más allá de la 500.000.

## Comandos

Desde esta carpeta, con los pesos de moe128 de Neorichi en `PESOS/ck_XXX` y la caché de tokens del dataset oficial (las primeras filas en orden, `prep_datos.py`):

```bash
# 1) tablas
python ngram_tablas.py --rangos 0:62400  --cmin 3 --cmax 7 --salida NGRAM/S1
python ngram_tablas.py --rangos 0:187200 --cmin 3 --cmax 7 --salida NGRAM/S3
python ngram_tablas.py --rangos 0:374400 --cmin 3 --cmax 7 --salida NGRAM/S6
python ngram_tablas.py --filas 499200 --salida NGRAM/R499200
# 2) salidas y estado de la red en las filas de ajuste (sin gradiente)
python ng_red_w7h.py PESOS/ck_010 76230 250 red_ck_010.npz
python ng_red_w7h.py PESOS/ck_025 190932 300 red_ck_025.npz
python ng_red_w7h.py PESOS/ck_050 382164 300 red_ck_050.npz
python ng_red_w7h.py PESOS/ck_075 499600 400 red_ck_075.npz
python ng_red_w7h.py PESOS/ck_100 499200 800 red_ck_100.npz
# 3) ajuste de la compuerta y empaquetado (semilla 0)
python ngram_empaqueta_w7.py --ck PESOS/ck_010 --tablas NGRAM/S1 --red red_ck_010.npz --salida OUT/ck_010 --estado --iters 250
python ngram_empaqueta_w7.py --ck PESOS/ck_025 --tablas NGRAM/S3 --red red_ck_025.npz --salida OUT/ck_025 --estado --iters 250
python ngram_empaqueta_w7.py --ck PESOS/ck_050 --tablas NGRAM/S6 --red red_ck_050.npz --salida OUT/ck_050 --estado --iters 250
python ngram_empaqueta_w7.py --ck PESOS/ck_075 --tablas NGRAM/R499200 --red red_ck_075.npz --salida OUT/ck_075 --estado --iters 250
python ngram_empaqueta_w7.py --ck PESOS/ck_100 --tablas NGRAM/R499200 --red red_ck_100.npz --salida OUT/ck_100 --estado --iters 250
```

La ruta de la caché de tokens se pasa con `GOLFO_TOKENS` en `ng_red_w7h.py` y con `--tokens` en los otros dos scripts.

`modeling_w7ng.py` de cada checkpoint es el `modeling_w7.py` de moe128 byte a byte, seguido de `ng_addon_w7.py`.

## Ficheros

- `ng_addon_w7.py`: la memoria y la compuerta (clase `Gen27W7NGForCausalLM`, hereda de la de moe128 sin cambiarla). `w7_dist_full` repite la cuenta del forward original y devuelve también x_final y mix_probs; su diferencia máxima con el forward original es 1,9e-6.
- `ngram_tablas.py`: construye las tablas.
- `ng_red_w7.py`, `ng_red_w7h.py`: pasadas de la red sin gradiente en las filas de ajuste.
- `ngram_empaqueta_w7.py`, `ngram_empaqueta.py`, `modeling_paola_golfo.py`: ajuste de la compuerta y escritura del checkpoint (de este último solo se usan las funciones de consulta de las tablas).
- `prueba_estado_w7.py`, `prueba_knn_w7.py`: las pruebas con las que se eligió la variante (ajuste en el 75 % de las filas de ajuste de ck_100 y medida en el 25 % restante).
- `comprueba_w7ng.py`: causalidad, lote, suma 1 y compuerta apagada.
- `prep_datos.py`: caché de tokens desde el parquet oficial (revisión afaac33).
- `results_ck_010.json` a `results_ck_100.json`: resultados del examen de los cinco cortes.

## Comprobaciones

Con `comprueba_w7ng.py` sobre el ck_100 final, en filas de entreno:

- Causalidad: cambiar el token 250 no cambia nada antes de él (diferencia máxima 0).
- Invariancia al lote: evaluar dos filas juntas o por separado da lo mismo (diferencia máxima 0).
- La distribución suma 1: logsumexp de la salida, error máximo 2,4e-7.
- Con la compuerta toda en la red, la salida es la de moe128: diferencia máxima 4,8e-7.

## Qué se probó

En las filas de ajuste de ck_100 (ajuste en el 75 %, medida en el 25 %; nll de la red sola 2,3884):

| Variante | nll | Mejora |
|---|---:|---:|
| Órdenes 3–7, compuerta MLP | 2,3794 | 0,38 % |
| Órdenes 3–12 | 2,3787 | 0,40 % |
| Órdenes 3–7 + compuerta que ve el estado de la red | 2,3780 | **0,44 %** |
| Órdenes 3–12 + estado | 2,3777 | 0,45 % |
| Descuento absoluto aprendido + más rasgos | — | 0,42 % |
| Estado + descuento tipo Kneser-Ney | 2,3779 | 0,44 % (+0,003) |
| Estado + caché de n-gramas de la propia ventana | 2,3780 | 0,44 % (la compuerta no la usa) |
| kNN-LM con 600.000 estados de la red (`prueba_knn_w7.py`) | — | −0,27 % (empeora) |

Se eligió órdenes 3–7 con estado, porque 3–12 dobla el tamaño de las tablas para un 0,01 % más. Pasados ~400 pasos, la compuerta con estado empieza a sobreajustar, y por eso se usan 250. Promediar las salidas de ck_075 y ck_100 parecía mejor en esas filas, pero solo porque ck_075 las vio más recientemente: se descartó.
