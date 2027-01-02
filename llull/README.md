# llull

Experimentos de Greg3001 para Minigolfo bajo la regla de las primeras 500.000 filas. Parto del código de `alberti-v3` (Iznardo, #159) y de `machado-eco` (Iznardo, #165), los dos bajo Apache-2.0, y les añado opciones para auditar y ensayar sin tocar su receta.

Estado a 2026-12-30: el run completo de `llull` (alberti-v3 con tablas léxicas de 720.896 filas) está en marcha. Las cifras de `ENSAYOS.md` son las que he medido; lo que no tiene cifra está marcado como hipótesis.

## Qué hay aquí

| Carpeta | Contenido |
|---|---|
| `alberti_v3/` | Código de `alberti-v3` (commit `140f9d5`) con mis parches. Con la receta de `llull` da los mismos logits, gradientes y grupos del optimizador que el original (`tests/`). |
| `machado/` | Código de `machado` (Iznardo, #131) con los cambios que usé para estudiarlo bajo la regla de 500k: z_loss corregido, `--unique-rows`, `--cfg-override`, AdEMAMix, `lex_drop` y rama n-grama (`build_ngram.py`, apagada por defecto), más `gap_check.py` y `RESULTADOS.md`. |
| `machado_eco/` | Código de `machado-eco` (commit `6559995`) con los mismos parches. Con su preset da los mismos logits, gradientes y grupos del optimizador que el original. |
| `machado_eco2/` | `machado_eco/` más dropout léxico (`lex_drop`) y residual (`resid_drop`), apagados por defecto. Apagados, da los mismos logits, gradientes y grupos del optimizador que `machado-eco` original; en evaluación no cambian nada. |
| `machado_eco4/` | `machado_eco2/` más doble hash coprimo en las tablas léxicas (`lex_double_hash`, idea de #77) y tres flags de la fase de repetición: `--reg-start-frac` (activa el dropout desde esa fracción), `--wd-pairs-late` y `--lr-pairs-late-mult` (weight decay y learning rate de las tablas desde ese punto). Apagados, da los mismos logits y gradientes que `machado_eco2/`. |
| `machado_eco6/` | `machado_eco4/` más `--reg-end-frac`/`--reg-end-scale` (baja el dropout de forma lineal al final) y una tercera fase de mezcla de datos (`--mix3-start-frac`, `--mix3-lang-alpha`, `--mix3-byte-beta`, `--mix3-wiki-boost`). Sin esos flags, da los mismos logits, gradientes y pesos de fila que `machado_eco4/`. |
| `parches/` | Los scripts que aplican los parches sobre el código original. |
| `scripts/` | Cola de ensayos para 4 GPUs, lanzadores de ensayos y runs completos, evaluación y subida por checkpoint a Hugging Face, chequeo de memorización (`machado/gap_check.py`). |
| `tests/` | Prueba de equivalencia entre el código original y el parcheado. |
| `datos_ensayos/` | Tablas de BPB oficiales, curvas de entrenamiento (`*.curva.jsonl`), receta y presupuesto de cada ejecución (`*.meta.txt`), cola completa y salida de los tests. |
| `ENSAYOS.md` | Tabla con todos los resultados. |
| `DISENO_V2.md` | Diseño de llull-v2 y ensayos pendientes. |

## Parches

Todos están apagados salvo que se activen por argumento:

- `--cfg-override JSON`: cambia campos del preset (por ejemplo `{"lex_v4_buckets": 720896}`).
- `--audit-only` y `--audit-rows N`: imprime el presupuesto de FLOPs con N filas y sale sin entrenar.
- `--unique-rows N` (solo `alberti_v3/`): repite las primeras N filas en orden hasta llenar el presupuesto. Sirve para ensayos al 20 % con la misma proporción de datos que la regla.
- `lex_drop`: dropout por tabla léxica en entrenamiento. Por defecto 0.
- Engram (idea de engram-moe-20m, hsilvosa, #124): `engram_layers`. Por defecto vacío. Sus tablas van al grupo disperso del optimizador y cuentan como inactivas en el auditor.
- `GF_NO_RESUME=1`: no guarda instantáneas de reanudación (el disco de 75 GB no da para ellas).

## Lo que he medido

1. **Reproducción de `machado`** (1.888.000 filas únicas, Datos ampliados): 0,9399 y 0,9398 con las semillas 101 y 102, frente al 0,9393 declarado.
2. **El precio de la regla de 500k para `machado`**: con la misma arquitectura y los mismos FLOPs, 500.000 filas únicas repetidas 3,78 veces dan 1,0063, 66,4 mBPB peor. El BPB empeora en el último tramo (`ck_075` 0,9894 → `ck_100` 1,0063): el modelo memoriza las filas repetidas durante el enfriamiento.
3. **Memorización**: en los ensayos con repetición, la pérdida en filas vistas queda hasta 0,4 nats por debajo de la de filas reservadas (`gap_*.json`).
4. **Anchura con datos repetidos** (ensayos al 20 % sobre `machado`): d=512 baja 140 mBPB frente a d=320; d=640 baja 129; d=768, 110. Más ancho que eso empeora con lote 128.
5. **Lo que no funcionó** (al 20 % sobre `machado`): una rama n-grama aparte (+19), AdEMAMix también sobre las tablas dispersas (+36), Engram con datos repetidos (+43).
6. **Ensayos al 20 % de `alberti-v3` no son fiables**: la misma configuración da 1,4109 con la semilla 101 y 1,7045 con la 102. Todos tienen picos de gradiente hacia el paso 1.000.
7. **Tablas de 720.896 filas en `alberti-v3`** (1.040 M totales, 91,7 M activos, mismos FLOPs): en `ck_010`, 1,2272 frente a 1,2305 de `alberti-v3` (−3,3 mBPB).

## Reproducir

```bash
cd llull/alberti_v3
python train_gen27.py --preset alberti_v3 --out runs/llull_s101 --cache-dir cache --seed 101 \
  --max-rows 500000 --batch 50 --micro 25 --cuts 10,25,50,75,100 \
  --global-rw-norm --smooth-ramp --cfg-override '{"lex_v4_buckets": 720896}'
```

Auditar sin entrenar: añade `--audit-only --audit-rows 500000`. La prueba de equivalencia está en `scripts/run_equiv.sh`.

## Créditos

- `machado`, `alberti-v3` y `machado-eco`: Iznardo (#131, #159, #165), Apache-2.0.
- Engram multicapa: hsilvosa (#124).
- Evaluación y auditoría: las herramientas del repositorio (`evals/bpb_heldout`, `leaderboard/`).
