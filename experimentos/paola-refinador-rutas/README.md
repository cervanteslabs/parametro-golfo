# paola-refinador-rutas (Paola E5)

Examen oficial de ck_100 (BPB, menos es mejor; `results_ck_100.json` en esta carpeta):

| ES | CA | GL | EU | Ponderado |
|---:|---:|---:|---:|---:|
| 0,856711 | 0,929310 | 0,984496 | 1,059073 | **0,937260** |

Pesos: [Pablosc528/minigolfo-paola-refinador-rutas](https://huggingface.co/Pablosc528/minigolfo-paola-refinador-rutas),
revisión `4c7eea86f61abdfc9322ab118cc7e7bf7fc19ab6` (cinco carpetas, ck_010 … ck_100).

Base: #287 (moe128g-ns5-memoria-conjunta-interp, Neorichi). La red y sus tablas de n-gramas no se reentrenan. Todo lo
que se añade se usa al evaluar y solo se ajusta con filas del prefijo de entreno, en orden.

## Qué cambia respecto a #287

1. **Frases, pares BPE y compuerta** de frases-compuerta (CalvoSeko, #283/#284), que se inspira en Baciyelmo v2
   (fj-blanco, #264/#265). La compuerta de 483 parámetros se reajusta con la red de #287 congelada. Se sigue el
   procedimiento de su `fit_gate.py`: filas 191.232–192.255 y 382.464–383.487, semilla 101. El índice busca 1.536
   candidatos por cubo en vez de 96, elegido en desarrollo con filas de entreno que ck_050 aún no había visto
   (desde la 383.488). Scripts: `paola_c2.py`, `compacto.py`, `paola_e3b.py`.
2. **Solo en ck_100: mezcla final** 0,95·p(ck_100) + 0,05·p(ck_075) de la misma trayectoria. La idea es de CalvoSeko
   (#288/#289). `previous.safetensors` es el ck_075 de #287, que comparte las tablas con ck_100. Script: `paola_e2.py`.
3. **Solo en ck_100: mezcla de rutas de expertos** 0,5·top-6 + 0,25·(6.º experto por el 7.º) + 0,25·top-7 en la rama
   principal (VictorUceda, #304/#305/#307). Script: `hace_e4.py`.
4. **Solo en ck_100: refinador de la cohorte final (código propio).** Toma las 64 candidatas finales de cada posición
   y les reparte de nuevo la masa con un MLP pequeño. Sus rasgos son: probabilidades de la red y de cada memoria,
   acuerdo entre ellas, bytes del token, prefijo BPE y cuatro rasgos del documento (apariciones previas del token).
   Conserva la masa total de la cohorte, y el resto del vocabulario no cambia. Se aplica en cada pasada de la
   tubería antes de mezclar.
   - Preajuste en una caché de 1.400 filas tras ck_050.
   - Afinado en las filas 264.992–265.631: 512 de ajuste y 128 de validación, secuenciales. Son las siguientes en
     orden al final de la segunda pasada del tronco.
   - Durante la calibración se excluye el tramo [249.600, 312.000) de las tablas, del índice y de las excepciones
     BPE, para que las filas de calibración no se encuentren a sí mismas. Después se restauran las tablas completas.
   - Scripts: `cache_cal.py`, `cache_cal100.py`, `tablas_l4.py`, `indice_l4.py`, `ajusta_modulos.py`, `hace_e5.py`.
5. Ingeniería para caber en una GPU de 12 GB: el índice de frases y las tablas de n-gramas se quedan en la CPU. Las
   búsquedas y lecturas de enteros corren allí; el producto y la suma, en la GPU. No cambia las cuentas (verificado
   frente al forward original: 9,5e-7 por token como máximo).

`modeling_w7ngj_ck100.py` y `modeling_w7ngj_ck075.py` son los modelados de esos cortes. Los de todos los cortes
están en su carpeta de HF. `control_generico.py` es el control previo al examen: causalidad, normalización, lote y
reinicio, sobre el texto de NOTICE y LICENSE, sin filas de entreno.

| Corte | Contenido |
|---|---|
| ck_010 … ck_075 | paso 1. La compuerta se usa desde ck_050, como en #284 |
| ck_100 | pasos 1–5 |

## Filas repetidas y tokens

Se declaran **269.080 filas repetidas** (cuenta conservadora; se pide revisión de la interpretación):

| Concepto | Filas |
|---|---:|
| Tronco de #287 (segunda pasada, filas 0–264.991) | 264.992 |
| Compuerta (filas 191.232–192.255 y 382.464–383.487, como en #284) | 2.048 |
| Preajuste del refinador (caché tras ck_050) | 1.400 |
| Afinado del refinador (filas 264.992–265.631) | 640 |

Tokens: 769.080.000. Filas distintas: 500.000.

## FLOPs

Se declaran **2,99993e17**. Cuenta conservadora con todo lo exploratorio. El forward completo por fila, medido, es
1,44175676e11 FLOPs:

| Partida | FLOPs |
|---|---:|
| Tronco de #287 (su envío) | 2,99122242231552e17 |
| Compuerta, 2.048 filas, y reserva | 2,98026e14 |
| Piloto de rutas heredado de #305 y sus comprobaciones | 1,7329e14 |
| Comprobaciones | 2,88e12 |
| Caché tras ck_050 (1.400 filas y comprobación) | 2,0199e14 |
| Ajustes exploratorios del refinador y de otros módulos descartados | ≈4,0e13 |
| Preajuste del refinador | 2,55e13 |
| Control de una variante descartada | ≈5e12 |
| Caché en ck_100 (641 filas) | 9,2417e13 |
| Memoria de documento en la caché de ck_050 | 8,138e12 |
| Afinado del refinador en ck_100 (dos variantes) | 1,2738e13 |
| Verificación y control de E5 | 3,31e12 |
| Variante descartada del refinador (FiLM) | 7,316e12 |
| **Total** | **≈2,99993e17** (margen ≈7e12) |

El examen oficial no se cuenta porque es inferencia sobre el examen. El examen no se usó para elegir ni ajustar
nada: las variantes se compararon en filas de entreno.

## Créditos

- Neorichi, #287, #286, #251, #212: red, receta y pesos.
- Iznardo, #193: alberti-v4.
- CalvoSeko, #283/#284 y #288/#289: frases, pares BPE, compuerta y mezcla final con el corte anterior.
- fj-blanco, #253/#254 y #264/#265: interpolación de cortes y memoria de frases.
- VictorUceda, #273/#274 y #304/#305/#307: receta 0,8/0,2 y mezcla de rutas.

Ver NOTICE. Licencia Apache-2.0.
