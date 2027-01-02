# Resultados en la instancia (30-12-2026)

Este es un borrador de trabajo y no es un envío. El BPB es el ponderado oficial en ck_100 (examen v1.2).

## Cambios sobre machado (PR 131)

El código de esta rama sale de `ours4`, que es `ours2` más la rama n-grama. Con `ngram_orders` vacío, el valor por defecto, la rama n-grama no hace nada. Los ensayos d448 a d1024lm y ref_u100k se ejecutaron con `ours2`.

- `train_gen27.py`: `z_loss_scale` pasa a ser un tensor, lo que evita recompilaciones de Dynamo. Se añaden `--unique-rows`, `--cfg` (overrides JSON de Gen27Config) y `--ademamix`.
- `optim_gen27.py`: AdEMAMix como opción dentro de NorMuonV4.
- `modeling_gen27.py`: `lex_drop` (dropout por tabla lex) y la rama de tablas n-grama (ours4).
- `herramientas/gap_check.py`: brecha de memorización, que compara la NLL de las filas reservadas con la de las vistas.
- `herramientas/build_ngram.py`: tablas de conteo n-grama en CPU.

## Completo (100 %, 1.888M tokens)

| Run | Filas únicas | BPB |
|---|---|---|
| machado s101 | 1.888.000 | 0,9399 |
| machado s102 | 1.888.000 | 0,9398 |
| machado (full500k_ref) | 500.000 | 1,0063 |

## Ensayos al 20 %, sin repetición (377,6M tokens)

| Run | BPB |
|---|---|
| ref_fix | 1,0450 |
| engram159 | 1,0433 |
| machado bake | 1,0453 |
| lang-alpha 0,75 | 1,0467 |
| ngram234 | 1,0640 |
| ademamix | 1,0810 |

## Ensayos al 20 %, 100.000 filas únicas (repetidas)

| Run | BPB |
|---|---|
| ref (d320) | 1,2600 |
| wd 0,05 | 1,2557 |
| g8 | 1,2610 |
| engram159 | 1,3028 |
| d448 | 1,1462 |
| **d512** | **1,1200** |
| d512 + wd 0,05 | 1,1208 |
| d640 | 1,1311 |
| d768 | 1,1505 |
| d896lm | 1,1920 |
| d1024lm | 1,2170 |

## Lectura

- Con la regla de 500k filas (PR #157), machado pierde 66 mBPB.
- Con los datos repetidos, un modelo más ancho memoriza menos. d512 es el mejor (−140 mBPB frente a d320); a partir de d640 empeora porque le faltan tokens.
- Siguiente paso: d512 completo con 500k filas, para comparar con 1,0063.
