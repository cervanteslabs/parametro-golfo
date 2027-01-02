# `clb-moe128-joint-mem` — Parámetro Minigolfo (`0,9372` BPB)

Entrenamiento completo desde cero en una única **NVIDIA RTX 4090 (24 GB)** para **Parámetro Minigolfo** (`≤ 3,0 × 10¹⁷` FLOPs, `500.000` filas únicas en orden secuencial de `rubenfb23/parametro-golfo-train` @ `afaac338583a34e7437504a26f2bfb12f7424285`).

Combina `Clean-CLB S=2 + MoE-128×160 top-6 + Engram + ROSA + Pointer 4h + memoria causal conjunta 3..7g` (apoyándose en las ideas previas del repositorio en `#193`, `#212`, `#264`, `#267`, `#285` y `#290`) con optimizaciones específicas para entrenar en 24 GB de VRAM, interpolación `80/20` (`ck_100`/`ck_075`), memoria causal de frases/BPE/DFA UTF-8 y mezcla de 3 rutas MoE (`0,50·top-6 + 0,25·(6.º→7.º) + 0,25·top-7`, `#305/#307`) en `ck_100`.

## Resultados oficiales (`bpb_heldout v1.2`, `lm_eval==0.4.13`, FP32, `prefix_token_id=1`)

| Checkpoint | Tokens | Tabla causal | ES | CA | GL | EU | **BPB Ponderado** |
|---|---:|---|---:|---:|---:|---:|---:|
| `ck_010` | 75,84 M | `S1` + frases `75.840` | 1,0257 | 1,1448 | 1,1976 | 1,3095 | **1,1406** |
| `ck_025` | 189,60 M | `S3` + frases `189.600` | 0,9437 | 1,0430 | 1,0988 | 1,1926 | **1,0444** |
| `ck_050` | 379,20 M | `S6` + frases `379.200` | 0,8971 | 0,9837 | 1,0389 | 1,1243 | **0,9882** |
| `ck_075` | 568,80 M | `R` + frases `500.000` | 0,8723 | 0,9506 | 1,0065 | 1,0844 | **0,9572** |
| **`ck_100`** | **758,40 M** | `R` + frases `500.000` + `80/20` + 3 rutas MoE | **0,8566** | **0,9283** | **0,9857** | **1,0588** | **`0,9372`** (`0,937219`) |

## Optimizaciones añadidas para 1× RTX 4090 (24 GB)

- **Activation checkpointing selectivo (`--ckpt-mode every2`)** en 9/18 capas + `torch.compile` por bloque y en `engrams`.
- **`SafeAdEMAMixOptim` vectorizado (`torch._foreach_*`)** y **Newton-Schulz NS-5 compilado por forma estática** (`optim_picaro_v6.py`).
- **`EMA` FP32 en RAM de CPU (`--cpu-ema --ema-every 16`)** (ahorra `2,7 GB` de VRAM) y **tablas causales `3..7g` bajo demanda en 8 cubetas (`< 2 GB` VRAM) con *prefetch* asíncrono en CPU (`--tablas-cpu`)** (ahorra `3,6 GB` de VRAM y `~30 GB` de disco).
- Eliminación de las 12 sincronizaciones GPU→CPU por paso en el bucle de microbatches.
- Soporte de mezcla de 3 rutas MoE en inferencia (`route_mix_mode="top6_swap7_top7"`) en `modeling_picaro_v6.py` y `package_clb_moe128.py`.

## Reproducción

```bash
# 1. Entrenamiento completo desde cero (15.800 pasos x B=48 = 758,4 M tokens, 500k filas únicas)
python experimentos/clb-moe128-joint-mem/train_picaro_v6.py \
  --use-clean-clb --clb-streams 2 --batch 48 --micro 8 \
  --max-rows 758400 --wrap-rows 500000 --lr-matrix 0.0110 --expert-ns-iters 5 \
  --ema-rate 0.0015 --fast-ema-warmup --cuts 10,25,50,75,100 --ademamix \
  --save-raw-ck100 --ck100-mode blend50 --ngram-cmin 3 --ngram-cmax 7 --ngram-net-w 0.5 \
  --ckpt-mode every2 --cpu-ema --ema-every 16 --tablas-cpu --thermal-guard \
  --resume-every-min 60 --seed 101 \
  --cache-dir resultados/clb-moe128-joint-mem/cache \
  --ngram-dir resultados/clb-moe128-joint-mem/joint_tables \
  --out resultados/clb-moe128-joint-mem/run_s101

# 2. Tablas causales de evaluación y memorias de frases por prefijo
python experimentos/clb-moe128-joint-mem/tablas_gpu_v6.py \
  --tokens resultados/clb-moe128-joint-mem/cache/shard_0_tokens.uint16 \
  --out resultados/clb-moe128-joint-mem/joint_tables --sets S1,S3,S6,R
python experimentos/clb-moe128-joint-mem/phrase_memory_v6.py \
  --tok tokenizer/spanislm-16k-baseline/tokenizer.json \
  --tokens-bin resultados/clb-moe128-joint-mem/cache/shard_0_tokens.uint16 \
  --caps 75840,189600,379200,500000 --out resultados/clb-moe128-joint-mem/phrase_mem

# 3. Empaquetado de ck_010..ck_075 y ck_100 (con 80/20 + 3 rutas MoE)
python experimentos/clb-moe128-joint-mem/package_clb_moe128.py \
  --run resultados/clb-moe128-joint-mem/run_s101 \
  --tables resultados/clb-moe128-joint-mem/joint_tables \
  --phrase-dir resultados/clb-moe128-joint-mem/phrase_mem \
  --out resultados/clb-moe128-joint-mem/pkg_s101 \
  --cuts ck_100 --interp-alpha 0.20 --route-mix top6_swap7_top7
```

## Material de terceros y atribuciones

Ver [NOTICE](NOTICE) para las atribuciones completas bajo licencia Apache-2.0.
