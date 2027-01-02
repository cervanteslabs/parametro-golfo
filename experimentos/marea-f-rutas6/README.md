# marea-f-rutas6

Partimos de **Iberia Marea Rutas Foco Plus F** (FranciscoAndreo, [PR #325](https://github.com/cervanteslabs/parametro-golfo/pull/325), envío [#326](https://github.com/cervanteslabs/parametro-golfo/pull/326), 0,934005) y cambiamos una sola cosa, solo en `ck_100`: el lector de rutas de Marea pasa de 3 rutas de expertos a **6**, con la receta «todas@0,5» del piloto de VictorUceda ([PR #304](https://github.com/cervanteslabs/parametro-golfo/pull/304)):

- 0,5 · top-8, la ruta habitual;
- 0,1 · cada una de estas 5: 8.º→9.º; 8.º→9.º solo si el margen entre el 8.º y el 9.º es menor que 0,5; top-9; top-10; top-7.

En Marea F, la salida ya es una mezcla en probabilidad (logaddexp) de 3 rutas: 0,5·top-8 + 0,25·(8.º→9.º) + 0,25·top-9. Cada ruta es una lectura completa de Marea: red, compuerta, lector, archivo, respaldo y Foco. Aquí se mezclan 6 lecturas completas del mismo modo. Es la misma receta de [ns5-frases-compuerta-rutas6](https://github.com/cervanteslabs/parametro-golfo/pull/320) (#320/#321) y de [picaro-v8-frases-rutas6](https://github.com/cervanteslabs/parametro-golfo/pull/330) (#330/#331).

No se reentrena nada, no se ajusta ningún parámetro y no se toca ningún peso, tabla, índice ni Foco de Marea F. Sin la clave `e5_rutas` en el config, el módulo da la salida publicada de Marea F.

Base: #326

Pesos: [neorichi/minigolfo-marea-f-rutas6](https://huggingface.co/neorichi/minigolfo-marea-f-rutas6), revisión `53db605cc8925cf8ba79ddc910a6c2ba7571f310`.

## Resultado

Examen común de `ck_100` ([results_ck_100.json](results_ck_100.json)), con lm-eval 0.4.13, FP32, `prefix_token_id=1` y lote 1:

| ck_100 | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|
| Marea F (#326) | 0,853846 | 0,926605 | 0,980456 | 1,055272 | 0,934005 |
| x0: Marea F examinada aquí | 0,853847 | 0,926604 | 0,980457 | 1,055271 | 0,934005 |
| **marea-f-rutas6** | **0,853794** | **0,926543** | **0,980406** | **1,055184** | **0,933944** |
| Δ frente a x0 (mBPB) | −0,053 | −0,060 | −0,051 | −0,087 | −0,061 |

- Mejoran las cuatro lenguas, y EU es la que más gana.
- Cumple la regla de envío prerregistrada: 0,9339441649 < min(0,9340051761; x0 = 0,9340049898).
- Se examinó una sola vez y tardó 41 min en una RTX 4070 Ti SUPER; x0 tardó 21 min.
- La ganancia es pequeña: Marea F ya mezcla 3 rutas, y pasar a 6 añade −0,061 mBPB. llull-v6 (#329, Greg3001), que mezcla 5 rutas con la salida de `ck_075`, llega más abajo (0,933871).

## Qué cambia

Solo cambia `ck_100`. Sus 4 shards, el índice de los shards, el tokenizador y las tablas son los de `FranJAndreo/iberia-marea-rutas-foco-plus-f-s102@b435358c`, byte a byte. `ck_010` a `ck_075` y los ficheros de la raíz también son los de Marea F byte a byte.

- **`modeling_marea.py`:** lo genera [e5_rutas.py](e5_rutas.py) a partir del publicado, cuyo SHA-256 (`a9e7b2f2…`) comprueba antes. Hace tres sustituciones, cada una exactamente una vez:
  - `_route_moe` toma `k = moe_topk + _E5_EXTRA.get(route, 0)`;
  - `route_indices` añade la ruta 3 (8.º→9.º si `sel[8.º] − sel[9.º] < 0,5`, sobre las puntuaciones con sesgo, como en la #304) y las rutas 4 y 5 (top-10 y top-7);
  - el lector de rutas recorre `_e5_rutas(config)`, que por defecto devuelve las 3 rutas de Marea F con 0,5/0,25/0,25 y comprueba que los pesos suman 1 y que las rutas existen.
  - Lleva el aviso de modificación de la §4b de Apache-2.0 en la línea 2.
- **`config.json`:** el de Marea F, más `e5_rutas = [[0, 0,5], [1, 0,1], [3, 0,1], [2, 0,1], [4, 0,1], [5, 0,1]]` y `e5_receta`.
- **SHA-256** de `ck_100` ([sha256_e5a_ck100.txt](sha256_e5a_ck100.txt), tomado de la variante examinada): `config.json` `3cd36b7d…` y `modeling_marea.py` `284cad9c…`. El de `e5_rutas.py` es `7267d360…`.

[empaqueta_e5a.py](empaqueta_e5a.py) monta las variantes desde la copia de Marea F:
- `e5a`: la que se envía;
- `apagado`: el módulo nuevo con el config de Marea F, sin `e5_rutas`.

[descarga_marea.py](descarga_marea.py) comprueba el tamaño y el SHA-256 de LFS de cada shard contra el Hub, y el SHA-1 de blob del resto. [e5_test_cpu.py](e5_test_cpu.py) prueba la receta en CPU antes de alquilar la máquina: las rutas 0 a 2 son bit a bit las publicadas y las 6 son causales.

## Comprobaciones

Todas sobre `ck_100`, con tokens sintéticos y antes de cualquier examen:

- **Identidad** ([identidad.txt](identidad.txt)), con `randint(2, 16384, (2, 1000))` y `(4, 128)`, semilla 123:
  - con el módulo apagado, la salida es la de Marea F con diferencia 0,0 exacta en log-probabilidad y en probabilidad;
  - Marea F pasada dos veces también da 0,0.
- **`verify_hf.py` de la #325** ([verify_e5a.json](verify_e5a.json)) sobre E5-A: futuro, lote, orden, repetición y truncado con diferencia 0,0, logsumexp 2,4e-7 y efecto de la memoria 0,51. Pico de 10,2 GiB.
- **PR #149** ([pr149_criterio.json](pr149_criterio.json)): `future_diff` 0,0 y lote 0,0 en E5-A y en Marea F, y logsumexp 2,4e-7 en los dos.
- **Control** (`examen_x0.json`): Marea F sin tocar, examinada aquí, da 0,9340049898, frente a 0,9340051761 en la #326 (−1,9e-7, dentro de la tolerancia prerregistrada de 1e-5).

## Cómputo

Se parte de los 298.211.452.237.154.574 FLOPs de la #326. Se suman el piloto de la #304, del que sale la receta, y cada pasada de la red en las comprobaciones. Marea rellena cada fila a 1.000 tokens en cada ruta, así que cada llamada cuesta filas × coste de una fila. El coste de una fila se midió con `FlopCounterMode` en GPU, en FP32 ([flops_e5a.py](flops_e5a.py), [flops_publicado.json](flops_publicado.json) y [flops_e5a.json](flops_e5a.json)); [cuentas_e5a.py](cuentas_e5a.py) hace la suma con enteros ([cuentas.json](cuentas.json)).

| Paso | FLOPs |
|---|---:|
| Piloto de la #304 (VictorUceda; 1.156 pasadas en `ck_025` y `ck_050`), que eligió «todas@0,5» | 168.933.100.000.000 |
| Identidad, prueba de la #149 y medida de FLOPs sobre Marea F (29 filas con 3 rutas, a 703.135.342.464) | 20.390.924.931.456 |
| `verify_hf.py`, prueba de la #149 y medida de FLOPs sobre E5-A (36 filas con 6 rutas, a 1.406.572.674.816) | 50.636.616.293.376 |
| **Añadido** | **239.960.641.224.832** |
| **Total** | **298.451.412.878.379.406**, por debajo de 3e17 |

- **Cortes:** lo añadido queda por debajo de 261.819.672.413.664, así que `ck_075` sigue por encima del 74,5 % del total.
- **Coste por fila:** una fila de 1.000 tokens cuesta 7,03e11 FLOPs con 3 rutas y 1,41e12 con 6. El examen es inferencia y no se cuenta.
- **Tokens:** los 745.536.000 de Marea F más las 1.156 pasadas de 1.000 tokens del piloto de la #304 dan 746.692.000. Las comprobaciones usan tokens sintéticos.
- **Filas repetidas:** 246.692, así que tokens − 1000·filas repetidas = 5e8.
- **Parámetros:** los de Marea F; las rutas nuevas no añaden ninguno.

## Prerregistro

[preregistro_e5a.md](preregistro_e5a.md) se escribió a las 13:57:45 UTC del 1-ene y se subió al fork en el commit `220b67a`, antes de alquilar ninguna máquina para E5-A y antes de cualquier examen. No se cambió después. Fija:
- la receta, sin piloto nuevo;
- las comprobaciones y sus criterios de parada;
- el orden de los exámenes: primero x0, con su tolerancia, y después E5-A, una sola vez;
- la regla de envío: solo si E5-A < min(0,9340051761; x0);
- el tope de lo que pueden añadir las comprobaciones (8,1e13), para que `ck_075` siga en el 75 %.

Todas las comprobaciones pasaron a la primera, y el examen no se usó para elegir nada.

## Reproducir

En una GPU de 16 GB o más: `bash job_e5a.sh`, con el código empaquetado en `/root/code.tgz` y `W` en `/root/job.env`. El script:
1. instala el entorno fijado (torch 2.11.0 con CUDA 12.8, transformers 4.57.6, lm-eval 0.4.13 y datasets 4.4.2);
2. descarga `ck_100` de Marea F (9,7 GB) y comprueba sus huellas;
3. monta las variantes y mide los FLOPs;
4. hace las comprobaciones y las cuentas;
5. examina x0, comprueba su tolerancia y examina E5-A una sola vez.

## Créditos

- FranciscoAndreo: Iberia Marea Rutas Foco Plus F (#325/#326) y su cadena. Sus NOTICE van tal cual en los pesos, y `verify_hf.py` es el de la #325, sin cambios.
- VictorUceda: la mezcla de rutas y el piloto «todas@0,5» (#304/#305) y las rutas de picaro-v7 (#306/#307).
- Greg3001: llull-v6 (#329), que también mezcla más rutas sobre Marea F.

Licencia: Apache-2.0. El detalle está en [NOTICE](NOTICE).
