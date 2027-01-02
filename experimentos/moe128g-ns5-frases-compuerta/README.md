# moe128g-ns5-frases-compuerta

Aplica la receta de **frases-compuerta-s101** de CalvoSeko ([PR #283](https://github.com/cervanteslabs/parametro-golfo/pull/283)/[#284](https://github.com/cervanteslabs/parametro-golfo/pull/284)) a nuestra red, **moe128g-ns5-memoria-conjunta-interp** ([PR #287](https://github.com/cervanteslabs/parametro-golfo/pull/287)). No se cambia ningún hiperparámetro ni ninguna regla. Lo único que cambia respecto a la #284 es la red de cada corte.

- En ck_010 a ck_075 es la de [moe128g-ns5-memoria-conjunta](https://github.com/cervanteslabs/parametro-golfo/pull/286): la receta de la #267 (pablosanchezcontento-afk) con Newton-Schulz de 5 iteraciones en los expertos ([#251](https://github.com/cervanteslabs/parametro-golfo/pull/251)).
- En ck_100 es su corte interpolado, 0,8·W(ck_100) + 0,2·W(ck_075), de la #287.

Base: #287

## Relación con la #294/#295 (VictorUceda)

Este experimento se prerregistró a las 20:35 UTC y corrió desde las 20:41 en una RTX 4090. Mientras tanto, a las 21:33, VictorUceda publicó en la [#295](https://github.com/cervanteslabs/parametro-golfo/pull/295) la misma combinación (la receta de la #284 sobre la #287), con una diferencia: usa la compuerta de la #284 tal cual, sin reajustarla.

| Corte | #295 (compuerta de la #284) | Aquí (compuerta reajustada) | Δ (mBPB) |
|---|---:|---:|---:|
| ck_010 | 1,171922 | 1,171922 | 0,000 |
| ck_025 | 1,045259 | 1,045259 | 0,000 |
| ck_050 | 0,986367 | 0,986351 | −0,016 |
| ck_075 | 0,955900 | 0,955918 | +0,018 |
| ck_100 | 0,938196 | 0,938205 | +0,009 |

- **ck_010 y ck_025 (regla fija):** coinciden a 6 decimales, aunque la #295 examina con lote 1 y aquí con lote 2.
- **ck_050 a ck_100:** la compuerta reajustada se aparta hasta 0,21 de la heredada, pero el BPB cambia menos de 0,02 mBPB, en los dos sentidos. La compuerta se transfiere entre redes de la misma arquitectura.
- **Qué es este experimento:** una reproducción independiente de la #295, con la compuerta reajustada. Su envío formal va en su propia PR (`leaderboard/envios/2026-S53/moe128g-ns5-frases-compuerta/`), como pide `AGENTS.md` a toda PR que publique resultados de Minigolfo.

## Resultados

BPB del examen común (lm-eval 0.4.13, FP32, `prefix_token_id=1`, lote 2), con los 600 documentos en cada corte. La base es la [#287](https://github.com/cervanteslabs/parametro-golfo/pull/287).

| Corte | #287 | Este experimento | Δ (mBPB) | Filas del índice | Compuerta |
|---|---:|---:|---:|---:|---|
| [10 %](results_ck_010.json) | 1,175840 | 1,171922 | −3,92 | 76.480 | Regla fija |
| [25 %](results_ck_025.json) | 1,047519 | 1,045259 | −2,26 | 191.232 | Regla fija |
| [50 %](results_ck_050.json) | 0,989096 | 0,986351 | −2,75 | 382.464 | Primer tramo |
| [75 %](results_ck_075.json) | 0,958129 | 0,955918 | −2,21 | 500.000 | Ambos tramos |
| [100 %](results_ck_100.json) | 0,940296 | **0,938205** | **−2,09** | 500.000 | Ambos tramos |

En ck_100, por lengua:

| | ES | CA | GL | EU |
|---|---:|---:|---:|---:|
| #287 | 0,858868 | 0,931441 | 0,988202 | 1,064102 |
| Este experimento | 0,857549 | 0,930174 | 0,985597 | 1,060155 |

- **Comparación con la #284:** la #284 ganó 2,03 mBPB en ck_100 sobre la #267. Aquí, sobre nuestra red, la ganancia es de 2,09 mBPB. Los dos cambios se suman casi sin solaparse.
- **Prerregistro:** antes de ver el examen se fijó el criterio de envío, ck_100 < 0,940296 (el de la #287). Solo se examinó esta configuración, y el examen no se usó para elegir nada.
- **La compuerta:** la reajustada se aparta de la de CalvoSeko hasta 0,206 en el primer tramo y 0,211 en el segundo. Es lo esperable, porque la red es otra. Los registros de los dos tramos están en `gate-ck_025.json` y `gate-ck_050.json`.

### Comprobaciones

Se hicieron sin gradiente, en filas de entreno o tokens aleatorios, nunca en el examen.

| Comprobación | Resultado |
|---|---|
| Causalidad en ck_100, con las filas de entreno 0 y 1, perturbando desde la posición 300 (`comprueba_ck100.json`) | diferencia en el pasado 1,9e-6, lote 2,9e-5, logsumexp 5,5e-7: ok |
| PR #149 con tokens aleatorios (`pr149_ck100.json`) | futuro 0, lote 1,9e-5, logsumexp 4,8e-7: ok |
| Cargador portátil del Hub frente a la exportación evaluada (`prueba_hub.json`) | logits iguales hasta 1,9e-6 en ck_010 y 3,8e-6 en ck_100 |
| `montar_kit.py --out KIT` y `verify_release.py --kit KIT --results . --fits .` | receta, tokenizador, resultados originales, manifiestos, compuerta y FLOPs: ok. El kit montado es idéntico byte a byte al evaluado, salvo los manifiestos de puntuación, rehechos con nuestros resultados |

## Por qué se puede aplicar tal cual

- **Misma estructura que la red de la #284:** nuestra red tiene la misma arquitectura que la de la #267. Su `config.json` y su `modeling_w7ngj.py` son idénticos byte a byte (SHA-256 `9d2e1c4e…`), y lo mismo sus tablas de n-gramas. En la exportación de la #284, el primer fichero de cada corte es tal cual el `model.safetensors` de la #267. Aquí es el nuestro, con el mismo tamaño y los mismos tensores.
- **El índice no depende de la red:** el índice de frases y la tabla de pares BPE (el segundo fichero) salen solo de las filas de entreno de cada corte y del tokenizador. `rebuild.py` los reconstruye y exige el SHA-256 de la #284, y aquí salen idénticos.
- **La compuerta sí depende de la red,** así que se reajusta con su `fit_gate.py`, sin cambios:
  - semilla 101, AdamW 0,004, EMA 0,02 y lote 2;
  - nuestros ck_025 y ck_050 congelados;
  - dos lecturas en orden de 1.024 filas, desde las filas 191.232 y 382.464.
- **Qué compuerta va en cada corte:** la media móvil tras el primer tramo es la de ck_050, y la del final, la de ck_075 y ck_100. ck_010 y ck_025 usan la regla fija, como en la #284.
- **Sin mezcla de dos redes:** no se usa la mezcla de dos redes de la #289. El equipo aún debe decidir si la admite.

## Contenido

| Fichero | Qué es |
|---|---|
| `receta/` | El kit de la #284, montado con su `assemble.py` y adaptado con `adaptar_kit.py` y `fijar_compuerta.py`. Lleva `rebuild.py`, `prefix_index.py`, `prefix_bpe.py`, la configuración, el código de modelo evaluado y los hashes de cada corte. Como en la #283, los manifiestos van en `scores/manifest-ck_NNN.json` y el tokenizador se toma del repo, porque el leaderboard toma cualquier `ck_NNN.json` como resultado de lm-eval. `receta/README.md` es el de CalvoSeko sin cambios y describe su exportación (0,940893, sobre la red de la #267); aquí `rebuild.py` descarga nuestra red (revisión `762ded1`) y el resultado es 0,938205. |
| `montar_kit.py` | Monta el kit desde `receta/` y lo verifica (adaptado de `assemble.py` de CalvoSeko, sin descargas) |
| `fit_gate.py`, `gate.py`, `prepare_hub.py` | De CalvoSeko, byte a byte |
| `verify_release.py` | De CalvoSeko, con la tabla PINS de nuestras exportaciones |
| `adaptar_kit.py` | Cambia el origen del primer fichero por nuestro repo de pesos y actualiza los hashes |
| `fijar_compuerta.py` | Pone en `config.json` la compuerta reajustada y actualiza los hashes |
| `comprueba_frases.py` | Causalidad, normalización y lote en filas de entreno, nunca en el examen |
| `job_frases.sh` | El trabajo completo que se ejecutó en una RTX 4090 |
| `results_ck_*.json` | Resultados originales de lm-eval de los 5 cortes. La tabla PINS de `verify_release.py` fija sus bytes |
| `manifiestos.py` | Rehace `receta/scores/manifest-ck_*.json` y los PINS con esos resultados, en el formato de la #284 |
| `prueba_hub.py` | Compara los logits del cargador portátil de Hugging Face con los de la exportación evaluada |
| `comprueba_ck100.json`, `pr149_ck100.json`, `prueba_hub.json`, `entorno.json` | Comprobaciones y entorno |
| `gate-ck_025.json`, `gate-ck_050.json` | Registros de los dos tramos del ajuste: historial, compuerta final y media móvil |

## Reproducir

Para comprobar la evidencia sin GPU ni descargas:

```bash
python montar_kit.py --out KIT
python verify_release.py --kit KIT --results . --fits .
```

Revisa antes el código. Hace falta Python 3.12, CUDA, una GPU de 24 GB y unos 50 GB de disco.

```bash
pip install torch 'transformers==4.57.6' 'lm_eval[hf]==0.4.13' 'datasets==4.4.2' 'pyarrow==27.0.0' 'huggingface_hub==0.36.2' 'numpy==2.3.5' safetensors
python montar_kit.py --out KIT                         # si no lo has montado ya
python KIT/rebuild.py --cut all --out MODELOS          # nuestra red + índice reconstruido; comprueba todos los hashes
python fit_gate.py --kit KIT --models MODELOS --out NUEVO   # reajuste de la compuerta (el kit ya trae el resultado)
lm_eval --model hf --model_args pretrained=MODELOS/ck_100,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks --batch_size 2 --output_path SALIDA
python verify_release.py --kit KIT --results . --models MODELOS --cut ck_100   # también los modelos reconstruidos
```

`fit_gate.py` muestra la diferencia máxima con la compuerta que trae el kit. La aritmética de CUDA puede variar algo entre entornos. Los pesos de Hugging Face usan el cargador portátil de la #284 (`prepare_hub.py`), que reconstruye el índice en CPU al cargar y comprueba su SHA-256. Por eso no se redistribuye el corpus.
