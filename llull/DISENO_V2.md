# llull-v2: diseño

Estado a 2026-12-30 19:12 UTC. Lo medido va con cifra; lo demás son hipótesis.

## De qué parto

| Hecho | Dato | Fuente |
|---|---|---|
| Con 500.000 filas, menos activos y más vueltas gana | `machado-eco`: 31,3 M activos × 3 vueltas = **0,9737**; `alberti-v3`: 91,7 M × 1 vuelta = 0,9780 | PR #165, #159 |
| Repetir con tablas sin wd memoriza | `machado` al 20 %, 3,78 vueltas, tablas con wd=0: +215 mBPB | nuestro ensayo |
| Con wd suave en las tablas, 3 vueltas no degradan | `ck_050` 0,9962 → `ck_075` 0,9784 → `ck_100` 0,9737 | PR #165 |
| Las filas de tabla no cuestan FLOPs | 600 M → 1.040 M totales con el mismo 2,9356e17 | nuestra auditoría |
| Tablas de 1B con 1 vuelta: poca ganancia real | `ck_010` 1,2272 frente a 1,2305 de `alberti-v3` (−3,3) | `llull_s101` |
| Los ensayos al 20 % de `alberti-v3` no sirven | misma config, semillas 101 y 102: 1,4109 y 1,7045 (294 mBPB de diferencia) | nuestros ensayos |

## Hipótesis

`machado-eco` redujo las tablas de 262k a 131k cubos para no memorizar en 3 vueltas, y le quedan 6,2 % de FLOPs sin usar. Si el wd suave basta para que unas tablas grandes no memoricen, podemos sumar memoria dispersa (tablas, Engram, más expertos) sin coste de FLOPs y aprovechar el margen.

## Configuración candidata

Base: preset `machado_eco` (14L × d=384, MoE-48 top-3 + compartido 448, `lex_v6`, ROSA, puntero 4×32, NorMuon V4 + AdEMAMix, wd 0,005 en tablas, lote 100, 3 vueltas exactas con `--wrap-rows 500000`).

| Pieza | `machado-eco` | llull-v2 | Por qué |
|---|---|---|---|
| Tablas `lex_v6` | 10 × 131k | 10 × **720k** | más memoria sin FLOPs |
| Engram | no | capas **1 y 7** (de #124) | −92 al 20 % sobre `alberti-v3` sin repetir (ensayo ruidoso) |
| Expertos | 48 | **64** | +44 M totales, +0,09 M activos |
| Capas (variante) | 14 | **15** | usa el margen de FLOPs |
| Totales / activos | 281 M / 31,3 M | 939 M / 31,7 M (952 M / 33,0 M con 15L) | |
| FLOPs (6ND, el que limita) | 2,8144e17 | 2,8557e17, margen 4,8 % (2,9724e17, margen 0,9 % con 15L) | auditado |

## Ensayos en cola (20 %: 100.000 filas × 3 vueltas, lote 100, 3.000 pasos)

1. `eco_ref` semilla 101 y semilla 102. Mide el ruido antes de creer nada.
2. `v2_lex720k_eng17_e64`: la combinación.
3. Piezas sueltas sobre eco: tablas de 262k, tablas de 524k, Engram 1+7, 64 expertos.
4. `v2_l15_…`: la combinación con 15 capas.

Si la diferencia entre semillas de `eco_ref` supera la mejora de una variante, esa variante no cuenta como ganadora.

## Lo que falta probar (llull-v2.1)

- wd de las tablas mayor (0,01) si las tablas grandes memorizan en el ensayo.
- Evaluar `ck_100` sin EMA (`--save-raw-ck100`): −0,4 en #152 y #143.
- Residual x0 y sufijos de 16 tokens (Quijote V5): hay que portarlos.
- Estabilizar los picos de gradiente del paso ~1000.
