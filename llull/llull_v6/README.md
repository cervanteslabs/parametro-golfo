# llull-v6: lectura de varias rutas y mezcla con ck_075 sobre iberia-marea-f

Código propio de Greg3001 (Apache-2.0). No entrena ni cambia pesos: envuelve dos cortes ya publicados y combina sus log-probabilidades.

- **Base:** `iberia-marea-rutas-foco-plus-f-s102` de FranciscoAndreo (#325/#326), `FranJAndreo/iberia-marea-rutas-foco-plus-f-s102` @ `b435358c`. Sus ck_010 a ck_075 se publican sin cambios.
- **Rutas del modelo final:** mezcla en probabilidad de 5 lecturas completas con los mismos pesos. La ruta normal (top-8) pesa 0,5, y cada una de las otras cuatro pesa 0,125: cambiar el 8.º experto por el 9.º, top-9, top-10 y top-7. La base mezcla 3 rutas (0,5/0,25/0,25). La idea de promediar rutas es de VictorUceda (#304) y la de usar más de tres, de Neorichi (#320/#321).
- **Rutas del corte del 75 %:** 0,5 top-8 y 1/6 para cada una de top-9, top-10 y top-7.
- **Mezcla final:** `log p = log(0,95·p_100 + 0,05·p_075)`, posición a posición, sobre la misma trayectoria. La idea es de CalvoSeko (#288/#289) y de #318.

## Archivos

| Archivo | Qué hace |
|---|---|
| `modeling_llull_mezcla.py` | Clase `LlullMezclaForCausalLM`. Carga `final__*` y `prev__*` de la misma carpeta, instala las recetas de rutas (`route_style="marea"` usa el argumento `route` del `forward` de la base y cambia `moe_topk` en cada capa) y mezcla. Con `alpha=0` y sin recetas, devuelve el modelo final tal cual. |
| `montar_mezcla.py` | Crea la carpeta plana de ck_100 con enlaces a los pesos de los dos cortes y el `config.json` con la receta. |
| `test_mezcla.py` | Pruebas con modelos de juguete en CPU (14 casos: `alpha` 0/1/0,05, causalidad, lote, normalización, carga con `AutoModel`, carpeta plana, mezclador en línea) y con los modelos reales en GPU (`--marea FINAL PREV`, `--rutas`, `--rutas-prev`, `--real`). |
| `calib_sin_auto.py` | Ensayo descartado sobre picaro-v8: resta de forma exacta las filas de calibración de las tablas de conteo y de frases, y busca temperatura y desplazamiento de masa fuera del top-48 en filas de entreno. Sale T=1, β=0: picaro ya está calibrado. |
| `config_ck_100.json` | `config.json` del ck_100 examinado, sin las configuraciones de los dos submodelos. |

## Cómo se monta y se comprueba

```bash
python llull/llull_v6/montar_mezcla.py --final marea-f/ck_100 --prev marea-f/ck_075 --out runs/llull-v6/ck_100 \
  --alpha 0.05 --link --estilo-rutas marea \
  --rutas '[[0,null,0.5],[1,null,0.125],[2,null,0.125],[0,10,0.125],[0,7,0.125]]' \
  --rutas-prev '[[null,0.5],[9,0.16666666666666666],[10,0.16666666666666666],[7,0.16666666666666666]]'
python llull/llull_v6/test_mezcla.py                                    # CPU: ALL MEZCLA TESTS PASSED
python llull/llull_v6/test_mezcla.py --marea marea-f/ck_100 marea-f/ck_075   # GPU: MAREA TEST PASSED
```

En la GPU, la receta de 3 rutas (0,5/0,25/0,25) reproduce el `IberiaMareaRutas` de la base con una diferencia máxima de 0,0 en las log-probabilidades, y con una sola ruta reproduce el ck_075 también con 0,0. Por tanto, lo que cambia el resultado son solo las dos rutas añadidas y la mezcla.

## Resultado (examen único, `lm-eval 0.4.13`, FP32, ventana de 1.000)

| | BPB ponderado | ES | CA | GL | EU |
|---|---:|---:|---:|---:|---:|
| Base #326 | 0,934005 | 0,853846 | 0,926605 | 0,980456 | 1,055272 |
| llull-v6 | **0,933871** | 0,853734 | 0,926501 | 0,980301 | 1,055085 |

En picaro-v8 (#316), las mismas piezas dieron −0,17 mBPB: 0,93602 → 0,93585 (solo la mezcla con ck_075, −0,084; 5 rutas, −0,076; rutas en ck_075, −0,008). Probé y descarté el mezclador en línea de pesos fijos (0,93602, sin ganancia) y la calibración sin auto-aciertos (T=1, β=0).
