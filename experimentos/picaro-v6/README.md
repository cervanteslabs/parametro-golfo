# Picaro V6 (`picaro-v6-s101`) — Co-entrenamiento Clean-CLB S=2 + B=48/NS-5 + Memoria conjunta + Frases/HMM + DFA UTF-8

Experimento para **Parámetro Minigolfo** bajo el presupuesto estricto (`≤ 3,0 × 10¹⁷` FLOPs y `≤ 500.000` filas distintas en orden secuencial del primer fichero de `rubenfb23/parametro-golfo-train`, revisión `afaac338583a34e7437504a26f2bfb12f7424285`), modelo único de una sola pasada.

## Resultados oficiales (`bpb_heldout v1.2`, FP32, `lm_eval==0.4.13`, `prefix_token_id=1`)

| Etapa / variante (`ck_100`) | ES | CA | GL | EU | **Ponderado** |
|---|:---:|:---:|:---:|:---:|:---:|
| `Picaro V6` base (co-entrenado `r3..r7` + DFA UTF-8, sin interp ni frases) | `0,8596` | `0,9330` | `0,9896` | `1,0637` | **`0,9411`** |
| **`Picaro V6` completo** (`+ 0,8/0,2 ck_100/ck_075` + memoria frases/HMM + DFA) | **`0,8583`** | **`0,9315`** | **`0,9874`** | **`1,0609`** | **`0,9393`** (`0,939267`) |

Evolución oficial en los 5 cortes (`ck_010` → `ck_100`):
- `ck_010`: `1,1399` (`ES 1,0256 · CA 1,1448 · GL 1,1974 · EU 1,3064`)
- `ck_025`: `1,0437` (`ES 0,9439 · CA 1,0433 · GL 1,0975 · EU 1,1902`)
- `ck_050`: `0,9879` (`ES 0,8970 · CA 0,9839 · GL 1,0389 · EU 1,1226`)
- `ck_075`: `0,9598` (`ES 0,8746 · CA 0,9542 · GL 1,0091 · EU 1,0868`)
- `ck_100`: **`0,9393`** (`ES 0,8583 · CA 0,9315 · GL 0,9874 · EU 1,0609`)

Verificación estricta PR `#149` en los 5 cortes (`ck_010..ck_100`, FP32 GPU): `future_diff = 0,0`, `batch_diff = 0,0`, `logsumexp_err ≤ 3,58e-7`.

## Reproducción

```bash
# 1. Tablas causales exactas S1..S8, L0..L4, R (con máscara <eos> y unanimidad M/B)
python experimentos/picaro-v6/tablas_gpu_v6.py --tokens /tmp/pg_cache/shard_0_tokens.uint16 --out /tmp/v6_joint_tables

# 2. Entrenamiento conjunto desde cero (15.800 pasos x B=48 = 758.400 filas: 500.000 distintas + 258.400 repetidas)
python experimentos/picaro-v6/train_picaro_v6.py \
  --use-clean-clb --clb-streams 2 --batch 48 --micro 48 \
  --max-rows 758400 --wrap-rows 500000 --lr-matrix 0.0110 --expert-ns-iters 5 \
  --ema-rate 0.0015 --fast-ema-warmup --cuts 10,25,50,75,100 --ademamix \
  --save-raw-ck100 --ck100-mode blend50 --ngram-cmin 3 --ngram-cmax 7 --ngram-net-w 0.5 \
  --seed 101 --cache-dir /tmp/pg_cache --ngram-dir /tmp/v6_joint_tables --out /tmp/picaro_v6_run

# 3. Memoria causal de frases de aparición única por prefijo de corte (75840, 189600, 379200, 500000)
python experimentos/picaro-v6/phrase_memory_v6.py \
  --tok /tmp/pg_cache/tokenizer.json --tokens-bin /tmp/pg_cache/shard_0_tokens.uint16 \
  --caps 75840,189600,379200,500000 --out /tmp/v6_phrase_mem
```

## Material de terceros y reconocimientos

Ver `NOTICE` para las atribuciones completas (Apache-2.0) a `@Iznardo`, `@Neorichi`, `@pablosanchezcontento-afk`, `@fj-blanco`, `@VictorUceda`, `@rubenfb23`, `@hsilvosa`, `@FranciscoAndreo`, `@Greg3001`, `@RHerAle`, `@Javipercor`, `@EduardGilM` y `@CalvoSeko`.
