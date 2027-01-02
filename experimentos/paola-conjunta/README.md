# Paola Conjunta: UltraGolfo-v9 con memoria de n-gramas entrenada junto con la red

Este envío reentrena desde cero la red de UltraGolfo-v9 (ikergarcia1996, #347/#348) con su código. Cambia una cosa:
la compuerta de la memoria de n-gramas se entrena **junto con la red** (idea de #267), en lugar de calibrarse solo al
final sobre una red congelada.

El último corte obtiene **0,9257316 BPB**. Lleva el ajuste posterior de la v9 y, en la lectura de `ck_100`, la mezcla
0,05 con `ck_075` y la penalización de `<bos>`/`<eos>`, con los módulos de Neorichi (#355) sin cambios.

| Corte | ES | CA | GL | EU | Ponderado | UltraGolfo-v9 (#348) |
|---|---:|---:|---:|---:|---:|---:|
| `ck_010` | 1,067035 | 1,204065 | 1,253505 | 1,362268 | 1,190782 | 1,194330 |
| `ck_025` | 0,942205 | 1,040745 | 1,097278 | 1,191314 | 1,042750 | 1,045322 |
| `ck_050` | 0,888671 | 0,974508 | 1,030313 | 1,113708 | 0,979174 | 0,982082 |
| `ck_075` | 0,863230 | 0,940175 | 0,994441 | 1,073747 | 0,946965 | 0,950041 |
| `ck_100` | 0,846262 | 0,917345 | 0,972128 | 1,046659 | **0,925732** | 0,927032 |
| `ck_100` sin mezcla ni penalización (control) | 0,846585 | 0,917721 | 0,972705 | 1,047158 | 0,926151 | |

Pesos: [Pablosc528/minigolfo-paola-conjunta](https://huggingface.co/Pablosc528/minigolfo-paola-conjunta/tree/2dbe8fe389a50f97dfce761d52dae6567e0e2ddf)
(revisión `2dbe8fe389a50f97dfce761d52dae6567e0e2ddf`). `ck_100/` incluye `prev__model.safetensors` (los pesos de
`ck_075`) y los módulos de la mezcla.

Examen: lm-eval 0.4.13, FP32, `prefix_token_id=1`, `max_length=1000`, lote 4, en una A100 80 GB con `HF_HUB_OFFLINE=1`.
Cada corte se examinó una vez. El control se examinó para informar y no se usó para elegir nada.

## Qué cambia respecto a UltraGolfo-v9

- **Memoria conjunta de n-gramas** (`pg_trainer/ng_joint.py` y cambios en `train.py`):
  - Durante el entreno, cada lote consulta tablas exactas de n-gramas de órdenes 3 a 7, con límites de documento.
  - Las tablas se construyen solo con filas de tramos anteriores, de 62.400 filas: S1…S8 en la primera pasada.
  - En la segunda pasada (filas repetidas) se usan tablas L_k sin el tramo del propio lote.
  - La compuerta de n-gramas (`gates["ng"]`, la misma forma que la de la v9) recibe gradiente de la pérdida
    0,5·NLL(mezcla) + 0,5·NLL(red). La red sigue aprendiendo con su propia pérdida.
  - Cada corte exporta su compuerta en `ng_joint.safetensors`.
  - La construcción de tablas es entera y no suma FLOPs. La compuerta y la mezcla se cobran en `flops_audit.json`.
- **Ajuste posterior:**
  - `pg_posthoc/fit_posthoc_v9.py --ng-joint` arranca la compuerta de n-gramas desde la compuerta conjunta de
    `ck_100`, interpolada 0,8/0,2 con la de `ck_075` como los pesos.
  - Después calibra como la v9: 2.048 filas, el tramo [249.600, 312.000) fuera de las tablas y rutas6.
  - Los cortes anteriores llevan su propia compuerta conjunta, sin ninguna calibración futura.
- **Lectura de `ck_100`** (`montar_final.py`):
  - log(0,95·p100 + 0,05·p075), con p075 la salida del paquete `ck_075` del mismo entreno (#329);
  - después, ln 256 restado a los ids 0 y 1 y renormalización (#325).
  - Módulos: `modeling_fin_texto.py` y `modeling_fin_texto_mezcla.py` de Neorichi (#355), byte a byte.
  - La receta se fijó antes de examinar nada.

El resto (arquitectura, optimizador, calendario, regularización, semilla 101, datos, orden de filas) es el de la
configuración `config_gu840.json` de la v9. Nuestra configuración es `config_paola_conjunta.json`.

## Entreno y cómputo

- 12.247 pasos × 64 filas × 1.000 tokens en una H200 (Modal): 10.289 s, 76.181 tok/s, VRAM máxima 69,2 GB.
- FLOPs del entreno (`flops_audit.json`, con el mismo criterio que la v9): 297.121.000.820.882.877.
- FLOPs del ajuste posterior (`posthoc_audit.json`): total 298.534.333.301.560.188, por debajo de 3e17.
- El examen es inferencia y no se cuenta.

## Reproducir

```bash
python -m pg_trainer.train --config config_paola_conjunta.json   # out: run1
bash ajuste.sh       # ajuste posterior, paquetes de los 5 cortes y montaje de ck_100
bash examinar.sh /data/final/ck_100 final_ck_100 4
```

`modal_paola.py` es el lanzador que se usó en Modal. `preparar.sh`, `ajuste.sh` y `examinar.sh` son los de la A100.

## Material de terceros

- ikergarcia1996: UltraGolfo-v9 y GolfoUltra v8 (#334/#335/#347/#348), con todo su código (Apache-2.0).
  `pg_trainer/LICENSE.nanochat` se conserva.
- Neorichi: `modeling_fin_texto*.py` (#355, Apache-2.0).
- FranciscoAndreo: la penalización de `<bos>`/`<eos>` (#325).
- Greg3001: la mezcla con el corte anterior (#329), con la idea de CalvoSeko (#288/#289).
- La memoria de n-gramas entrenada con la red sigue la idea de #267.

Licencia: Apache-2.0. Véase NOTICE.
