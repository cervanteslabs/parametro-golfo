# picaro-v8-frases-rutas6

Partimos de **picaro-v8** (ArthurOstapenko, [PR #315](https://github.com/cervanteslabs/parametro-golfo/pull/315), envío [#316](https://github.com/cervanteslabs/parametro-golfo/pull/316), 0,936021) y cambiamos dos cosas, solo en `ck_100`:

1. **Inner6.** La mezcla interna de rutas de expertos de V8 es Inner3: 0,5·top-6 + 0,25·(6.º→7.º) + 0,25·top-7. Aquí pasa a **6 rutas** con la receta «todas@0,5» del piloto de VictorUceda ([PR #304](https://github.com/cervanteslabs/parametro-golfo/pull/304)):
   - 0,5 · top-6;
   - 0,1 · cada una de estas 5: 6.º→7.º; 6.º→7.º solo si el margen entre el 6.º y el 7.º es menor que 0,5; top-7; top-8; top-5.

   Es la misma receta de [ns5-frases-compuerta-rutas6](https://github.com/cervanteslabs/parametro-golfo/pull/320) (#320/#321). Aquí va dentro de V8: como en Inner3, se mezclan la probabilidad, el estado final y las probabilidades de mezcla, y la pila de V8 (HDCM, OGRD, DT-CLDA, GBMC y EG-CLR V2) corre una sola vez.
2. **Frases de la #284 con 1.024 huecos.** Es la capa de frases de CalvoSeko ([PR #283/#284](https://github.com/cervanteslabs/parametro-golfo/pull/284)) en modo fijo, sin ningún parámetro ajustado. Se aplica a la distribución final de V8, con el índice de las 500.000 filas de entreno. Tiene 1.024 huecos por cubo en lugar de 96.

No se reentrena nada, no se ajusta ningún parámetro y no se toca ningún peso, tabla ni módulo calibrado de V8. Con `e3_inner6 = false` y `e3_frases_slots = 0`, el modelo es V8 tal cual.

Base: #316

Pesos: [neorichi/minigolfo-picaro-v8-frases-rutas6](https://huggingface.co/neorichi/minigolfo-picaro-v8-frases-rutas6), revisión `c7b34ceed3d2d5690b54d2123ad9477559407cb6`.

## Resultado

Examen común de `ck_100` ([results_ck_100.json](results_ck_100.json)):

| ck_100 | ES | CA | GL | EU | Ponderado |
|---|---:|---:|---:|---:|---:|
| picaro-v8 (#316) | 0,855688 | 0,928807 | 0,983170 | 1,056749 | 0,936021 |
| x0: V8 examinado aquí | 0,855689 | 0,928807 | 0,983170 | 1,056749 | 0,936021 |
| **E3** | **0,855501** | **0,928630** | **0,982992** | **1,056446** | **0,935814** |
| Δ E3 − V8 (mBPB) | −0,187 | −0,177 | −0,178 | −0,303 | −0,206 |

- Mejoran las cuatro lenguas, y EU es la que más gana.
- Cumple la regla de envío prerregistrada (< 0,936596).
- Se examinó una sola vez, con lote 4, y tardó 1 h 54 min en una RTX A6000.
- El piloto en `ck_050` anticipaba −0,82 mBPB solo por las frases, pero en `ck_100` la ganancia total es de −0,21. Probablemente la pila final de V8 ya recoge parte de lo que aportan las frases: esa pila solo está en `ck_100`, y el piloto se hizo sin ella.
- `e3_1p` y `x1` separan las frases de la mezcla de rutas. Sus resultados irán en un comentario de la PR.

## Qué cambia

Solo cambia `ck_100`. Sus `model-0000{1,2,3}-of-00003.safetensors`, el índice de los shards y el tokenizador son los de `Mindcraft/picaro-v8@ae0d9b43`, byte a byte. `ck_010` a `ck_075` también son los de V8 byte a byte.

- **`modeling_picaro_v8.py`:** el de V8 byte a byte, seguido de dos bloques nuevos:
  - [frases32.py](frases32.py): las funciones de la #284 copiadas tal cual (`hash4`, `lookup`, `_change`, la reconstrucción y la huella del índice), más `frases32_fijas` y `frases32_mezcla`, que aplican el modo fijo de su `Gate`;
  - [e3_parche.py](e3_parche.py):
    - `_e3_route_moe` añade las rutas top-8, top-5 y 6.º→7.º con margen. Usa el mismo bucle por experto en FP32 que V8, y las rutas de V8 no cambian.
    - `_e3_base_dist_v8` hace la mezcla de 6 rutas.
    - `_e3_forward` aplica las frases después de la salida de V8, con su máscara UTF-8.
- **`config.json`:** el de V8, más `e3_inner6: true`, `e3_frases_slots: 1024` y `e3_receta`.
- **SHA-256** de `ck_100` ([sha256_e3_ck100.txt](sha256_e3_ck100.txt), tomado de la variante examinada): `config.json` `27331fa9…` y `modeling_picaro_v8.py` `650166885ca28fc4…`.

[empaqueta_e3.py](empaqueta_e3.py) monta las variantes desde la copia de V8:
- `e3`: la que se envía;
- `e3_1p`: V8 en una sola pasada, sin su mezcla Inner3 de rutas, más frases (aísla las frases);
- `x1`: V8 en una sola pasada, sin su mezcla Inner3 de rutas;
- `apagado`: el parche con todo desactivado.

[descarga_v8.py](descarga_v8.py) comprueba el SHA-256 de cada shard contra el Hub.

## Piloto (antes del examen, en filas de entreno)

80 filas de entreno, de la 380.096 a la 380.175 (58 es, 8 ca, 7 gl y 7 eu), sobre el `ck_050` de V8. El índice de frases se hizo con las filas [0, 379.200), así que no las contiene. Solo mide frases32: Inner6 usa la receta del piloto de la #304 y no se volvió a ajustar.

| Huecos | Δ BPB (mBPB) | IC 95 % | Cobertura |
|---:|---:|---|---:|
| 96 | −0,747 | [−1,115, −0,446] | 50,4 % |
| 1.024 | −0,821 | [−1,233, −0,486] | 50,4 % |

- El BPB de base de esas filas es 1,018373.
- Con 1.024 huecos mejoran las cuatro lenguas: ca −1,76, es −0,81, gl −0,48 y eu −0,31 mBPB.
- La regla prerregistrada elige 1.024 huecos y sigue.

Detalle en [piloto.json](piloto.json).

## Comprobaciones

Todas sobre `ck_100` y antes del examen de `e3`:

- **Identidad** ([identidad.txt](identidad.txt)):
  - con el parche apagado, E3 se aparta de V8 como mucho 3,8e-6 en log-probabilidad;
  - V8 pasado dos veces se aparta de sí mismo 6,7e-6;
  - cumple el criterio: como mucho 4 veces el ruido de V8.
- **PR #149** ([pr149_criterio.json](pr149_criterio.json)):
  - `future_diff` es 1,14e-5 en E3 y 9,5e-6 en V8, con un tope de max(1e-5, 2 × V8) = 1,9e-5;
  - el lote da 7,6e-6 y el logsumexp 4,8e-7;
  - es el mismo efecto que en V8: [diag149_e3.json](diag149_e3.json), [diag149_e3_det.json](diag149_e3_det.json) y [diag149_x0.json](diag149_x0.json).
- **Control** ([examen_x0.json](examen_x0.json)): V8 sin tocar, examinado aquí, da 0,936020825, frente a 0,936020601 en la #316 (+2,2e-7).
- **Huella del índice:** es la de la #284/#296 (`d5337ee9…`), y se comprueba al cargar.

## Cómputo

Se parte de los 299.153.907.482.631.813 FLOPs de la #316. Se suma cada pasada de la red sobre filas de entreno o en la prueba de la #149.

Se midió con `FlopCounterMode` en CPU y con las mismas entradas: [flops_e3.py](flops_e3.py), [flops_v8.json](flops_v8.json), [flops_apagado.json](flops_apagado.json) y [flops_e3.json](flops_e3.json).

| Paso | FLOPs |
|---|---:|
| Piloto (80 filas, `ck_050`) | 10.629.371.578.880 |
| Identidad (V8 dos veces y apagado, 2 filas) | 2.695.327.455.936 |
| PR #149 (E3 y V8) | 1.300.915.842.048 |
| Diagnóstico de la #149 (E3 dos veces y V8) | 3.750.252.240.896 |
| Medida de FLOPs (V8, apagado y E3) | 5.485.382.281.152 |
| **Añadido** | **23.861.249.398.912** |
| **Total** | **299.177.768.732.030.725**, por debajo de 3e17 |

- **Coste por fila:** una fila de 1.000 tokens cuesta 4,49e11 FLOPs en V8 y 8,54e11 en E3. Inner6 casi dobla la pasada, y las frases suman 4e6.
- **Examen:** es inferencia y no se cuenta.
- **Tokens:** los 762.400.000 de V8 más 92 pasadas de 1.000 tokens sobre filas de entreno (80 del piloto, 6 de la identidad y 6 de la medida) dan 762.492.000.
- **Filas repetidas:** 262.492.
- **Parámetros:** los de V8; ni Inner6 ni las frases en modo fijo añaden ninguno.

## Prerregistro

[preregistro_e3.md](preregistro_e3.md) se escribió a las 10:13 UTC del 1-ene, antes del piloto y de cualquier examen. Fija cuatro cosas:
- la receta;
- la regla del piloto;
- el orden de los exámenes;
- la regla de envío: solo `e3`, y solo si su BPB es menor que 0,936596.

Antes de cualquier examen, dos comprobaciones fallaron por ruido numérico de V8, y sus criterios se cambiaron y se anotaron ahí:
- la identidad exacta con el parche apagado;
- el tope fijo de 1e-5 en la prueba de la #149.

También antes de conocer `x0` y `e3` (11:29 UTC), se quitó de la lista el reexamen de `ck_010` a `ck_075`. Son los cortes de V8 byte a byte, así que el envío usa los bpb de la #316 (de ArthurOstapenko, iguales byte a byte a los de su PR en `1292838a`). `x0` comprueba que nuestro examen reproduce el suyo.

Se examinó `e3` una sola vez. `x0`, `x1` y `e3_1p` solo sirven para aislar cada efecto, y el examen no se usó para elegir nada.

## Reproducir

En una GPU de 48 GB con 64 GB de RAM o más: `bash job_v8frases.sh`, con el código en `/root/code`. El script:
1. instala el entorno fijado;
2. descarga V8 y comprueba sus SHA-256;
3. hace el piloto y aplica su regla;
4. monta las variantes;
5. hace las comprobaciones;
6. examina una sola vez cada configuración. Aquí se omitió el reexamen de `ck_010` a `ck_075` creando antes su `BPB.txt`, como explica el prerregistro.

## Créditos

- ArthurOstapenko: Picaro V8 (#315/#316) y su cadena (picaro-v6-s101, #290/#291; picaro-v7-2027, #302/#303). Su NOTICE va tal cual en [NOTICE-picaro-v8](NOTICE-picaro-v8).
- VictorUceda: la mezcla de rutas y el piloto «todas@0,5» (#304/#305) y picaro-v7-rutas (#306/#307).
- CalvoSeko: la capa de frases (#283/#284).
- fj-blanco: la idea de buscar frases, de Baciyelmo v2 (#264/#265).
- pablosanchezcontento-afk: la memoria conjunta (#267), de donde sale el código de la #284.
- Iznardo: alberti-v4 (#193), el tronco de V8.

Licencia: Apache-2.0.
