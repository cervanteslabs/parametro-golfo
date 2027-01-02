# ns5-frases-compuerta-rutas6

Partimos de **moe128g-ns5-frases-compuerta** ([PR #296](https://github.com/cervanteslabs/parametro-golfo/pull/296), envío [#317](https://github.com/cervanteslabs/parametro-golfo/pull/317)) y solo cambiamos una cosa: en `ck_100` se mezclan **6 rutas de expertos**. Usamos la receta «todas@0,5» del piloto de VictorUceda ([PR #304](https://github.com/cervanteslabs/parametro-golfo/pull/304)/[#305](https://github.com/cervanteslabs/parametro-golfo/pull/305)). No se reentrena nada y no se añade ningún parámetro.

Base: #317

Pesos: [neorichi/minigolfo-ns5-frases-compuerta-rutas6-s101](https://huggingface.co/neorichi/minigolfo-ns5-frases-compuerta-rutas6-s101), revisión `6fbceff88d1b639546f9f4e3ce5cefe801f8de08`.

## Resultado

BPB del examen común (lm-eval 0.4.13, FP32, `prefix_token_id=1`, lote 2), con los 600 documentos: [results_ck_100.json](results_ck_100.json).

| ck_100 | ES | CA | GL | EU | **Ponderado** |
|---|---:|---:|---:|---:|---:|
| #296/#317 (una ruta) | 0,857549 | 0,930174 | 0,985597 | 1,060155 | 0,938205 |
| **Este experimento (6 rutas)** | **0,857237** | **0,929723** | **0,985028** | **1,059621** | **0,937769** |
| Δ (mBPB) | −0,31 | −0,45 | −0,57 | −0,53 | **−0,44** |

- **Mejora en las 4 lenguas.** La mejora es mayor en GL y EU.
- **Comparación con la #305**, de VictorUceda: son 3 rutas sobre la #295, que es la misma red con la compuerta heredada, y dan 0,937867. Con 6 rutas sobre nuestra compuerta reajustada se ganan 0,10 mBPB más.
- **Los otros cortes no cambian.** `ck_010` a `ck_075` son los de la #296 byte a byte, y sus resultados de lm-eval son los de la #296/#317. Solo `ck_100` mezcla rutas.

## Qué cambia

Solo cambia `ck_100`. `model.safetensors` y los ficheros del tokenizador son los de la #296 byte a byte. [job_rutas.py](job_rutas.py) hace lo siguiente:

- **`modeling_w7ngj.py`:** sobre el de la #296, aplica el parche de dos líneas de la #304 en `_route_moe`:
  - `k = _RUTA["k"] or self.moe_topk`;
  - `top_idx = _RUTA_PICK(sel_scores, k)`.
- **Bloque final:** añade el bloque final de la #304, que envuelve `forward`. Cada ruta es una pasada completa: red, memoria de n-gramas, frases, compuerta y pares BPE. Las 6 se mezclan en probabilidad y después se renormaliza.
  - 0,5 · ruta normal (top-6).
  - 0,1 · cada una de estas 5:
    - el 6.º experto sustituido por el 7.º;
    - lo mismo, pero solo si el margen entre el 6.º y el 7.º es menor que 0,5;
    - top-7;
    - top-8;
    - top-5.
  - En cada ruta, los pesos de los expertos se renormalizan.
- **`config.json`:** es el de la #296, más `mezcla_rutas: true`, `mezcla_rutas_receta` y `origen_red_compuerta`.

SHA-256 del `ck_100` empaquetado ([sha256_ck100.txt](sha256_ck100.txt)):

- `config.json`: `327cf58c…`
- `modeling_w7ngj.py`: `4487f831…`

## Por qué estas 6 rutas

- **La receta viene del piloto de VictorUceda en la #304** ([registro.txt de la #304](https://github.com/cervanteslabs/parametro-golfo/pull/304)). El piloto se hizo sobre esta misma red, con dos paneles de 96 filas de entreno.
- **Resultados del piloto:**
  - «todas@0,5» fue la mejor mezcla en los dos paneles: −0,493 mBPB, con IC95 [−0,572; −0,408] y [−0,574; −0,414];
  - la mezcla de 3 rutas que eligió la #305 dio −0,406 y −0,411.
- **No repetimos el piloto.** Su cómputo y sus 1.156 pasadas se declaran en este envío.
- **Prerregistro:** la receta y el criterio de envío (BPB de `ck_100` < 0,938205, el de la #296) se fijaron antes de lanzar el trabajo, a las 09:36 UTC del 1-ene.
  - Se examinó una sola configuración, una sola vez.
  - El examen no se usó para elegir nada.

## Comprobaciones

Se hicieron antes del examen, sin gradiente y sin tocar el examen: [comprobaciones.json](comprobaciones.json) y [pr149_ck100.json](pr149_ck100.json).

- **Carga estricta:** sin claves perdidas ni inesperadas.
- **Suma 1:** la suma de las probabilidades se aparta de 1 como mucho 3,1e-7 en una secuencia aleatoria y 4,2e-7 en las filas de entreno.
- **Causalidad:** se perturban los tokens desde la posición 600.
  - Antes de 600, las probabilidades cambian como mucho 1,4e-9.
  - Después cambian hasta 0,75, como debe ser.
- **Mezcla frente a una sola ruta, en las filas de entreno 0 y 1:**
  - la NLL pasa de [0,107865; 0,155680] a [0,107932; 0,155558];
  - las probabilidades difieren hasta 0,11.
- **Prueba de la PR #149**, con tokens aleatorios:
  - diferencia en el futuro: 0,0;
  - lote: 1,05e-5;
  - logsumexp: 2,4e-7.
- **Coste:** una pasada con mezcla tarda 1,32 s por documento de 1.000 tokens en una RTX 4090, con un pico de VRAM de 14,5 GB. El examen tardó 33 minutos.

## Cómputo

| Sumando | FLOPs |
|---|---:|
| Entreno de la red (#286, 6·N_act·D) | 2,99122242231552e17 |
| Ajuste de la compuerta (#296, estimación de la #284) | 6,171539712e14 |
| Comprobaciones de la #296 (13 pasadas de 600 tokens y 9 de 128) | 1,233651602928e12 |
| Piloto de rutas de la #304 (1.156 pasadas de 1.000 tokens, declarado por su autor) | 1,689331e14 |
| Comprobaciones de aquí (4 pasadas de 1.000 tokens con mezcla y 2 sin ella) | 3,795753496e12 |
| PR #149 de aquí (9 pasadas de 128 tokens con mezcla) | 9,26810919936e11 |
| **Total** | **2,99914285518770864e17 ≤ 3e17** |

- **Fórmula por pasada:** 2·N_act·T + 4·18·384·T(T+1)/2.
  - N_act = 65.168.926 con 6 expertos.
  - Cada experto de más suma 2.949.120 parámetros activos. Las 6 rutas suman 396.911.796.
- **Filas repetidas:**
  - `tokens` = 767.040.000 de la #296 + 1.156.000 del piloto + 14.000 de las comprobaciones en filas de entreno (2 filas × 7 pasadas) + 7.800 de las comprobaciones de la #296 = **768.217.800**.
  - `filas_repetidas` = 267.040 + 1.156 + 14 + 8 = **268.218**.
- **El examen cuesta 6 pasadas por documento.** Eso es inferencia y no entra en la cuenta.

## Reproducir

En cualquier GPU de 24 GB con 32 GB de RAM o más (como en la #296), desde una máquina limpia: `bash job_rutas.sh`.

1. Instala el entorno fijado.
2. Descarga `ck_100` de `neorichi/minigolfo-moe128g-ns5-frases-compuerta-s101@e730d98d` y comprueba sus SHA-256.
3. Empaqueta el corte, hace las comprobaciones y la PR #149, y examina una sola vez.

[registro.txt](registro.txt) es el resumen del registro de la ejecución.

## Créditos

- VictorUceda: el parche, la mezcla de rutas y el piloto (#304/#305).
- CalvoSeko: la capa de frases y la compuerta (#283/#284).
- pablosanchezcontento-afk: la memoria conjunta (#267).
- fj-blanco: Baciyelmo y Baciyelmo v2 (#253/#254, #264/#265).
- Iznardo: alberti-v4 (#193).

Detalle en [NOTICE](NOTICE). Licencia: Apache-2.0.
