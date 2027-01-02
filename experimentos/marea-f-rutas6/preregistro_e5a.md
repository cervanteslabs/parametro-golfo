# Prerregistro de E5-A (6 rutas «todas@0,5» sobre Marea F, #326)

Escrito el 2027-01-01T13:57:45Z. Autor: Neorichi. Antes de alquilar ninguna máquina para E5-A y antes de cualquier examen de esta configuración.

## Qué era público al escribirlo

- La #329 (Greg3001): 0,9338709332, 1.º.
- La #330/#331 (E3, nuestra): 0,935814, 3.º.
- No se conocen todavía `e3_1p` ni `x1`.
- Ninguno de estos resultados decide la receta, los umbrales ni los pesos.
- **Expectativa:** el 2.º puesto, con una probabilidad de ser 1.º de ≈ 0,03.

## Base

- **Repo:** `FranJAndreo/iberia-marea-rutas-foco-plus-f-s102@b435358c420ada878e314948208da28d922bf8e0` (#325/#326, FranciscoAndreo).
- **`ck_100/modeling_marea.py`:** SHA-256 `a9e7b2f23efb6620dc62a2fdd57ddbc3e5b0a6fcfa27cb5690c126754bda4206`.
- **Shards de `ck_100`:** 2.858.523.608, 4.460.403.456, 2.368.094.254 y 1.199.368 bytes, con su SHA-256 LFS del Hub.
- **BPB oficial:** 0,9340051760801455 (ES 0,853846, CA 0,926605, GL 0,980456, EU 1,055272).

## El cambio

En `ck_100`, la salida es una mezcla en probabilidad (logaddexp) de 6 rutas: 0,5·R0 + 0,1·R1 + 0,1·R3 + 0,1·R2 + 0,1·R4 + 0,1·R5.

| Ruta | Qué expertos usa |
|---|---|
| R0 | top-8, la habitual |
| R1 | 8.º→9.º |
| R3 | 8.º→9.º solo si sel[8.º] − sel[9.º] < 0,5, sobre las puntuaciones con sesgo (la regla de la #304) |
| R2 | top-9 |
| R4 | top-10 |
| R5 | top-7 |

- Cada ruta es la tubería completa de Marea F: red → compuerta → lector → archivo → respaldo → Foco.
- **Config:** `e5_rutas = [[0,0.5],[1,0.1],[3,0.1],[2,0.1],[4,0.1],[5,0.1]]`. Sin esa clave, la salida es la publicada.
- **SHA-256:** se anotan el de `e5_rutas.py` y el del módulo final, con el aviso de modificación de Apache-2.0 §4b, antes del examen.

## Lo que no cambia

- Pesos, tablas, índices, Foco y `ck_010` a `ck_075`, byte a byte.
- Las frases de la #284 quedan fuera por diseño: un cambio cada vez.

## Origen de la receta

- Sin piloto nuevo. La receta es «todas@0,5» del piloto publicado de la #304 (VictorUceda): −0,493 mBPB, con IC95 [−0,572; −0,408] en `ck_050` y [−0,574; −0,414] en `ck_025`.
- Se hereda y se declara en las cuentas, como en la #321.

## Comprobaciones antes de examinar (con tokens sintéticos, sin filas de entreno ni de examen)

- **Identidad:** el módulo apagado frente al publicado, con `randint(2, 16384, (2, 1000))` y `(4, 128)`, semilla 123.
  - Se exige 0,0 exacto.
  - Si no da 0,0: como mucho 4 veces el ruido del publicado contra sí mismo, ≤ 1e-5 en log-p y ≤ 1e-6 en p.
- **`verify_hf.py`** de la #325, con sus umbrales.
- **`pr149.py`:** futuro ≤ max(1e-5, 2 × el del publicado), lote < 5e-5 y logsumexp < 1e-5.
- **`FlopCounterMode`:** una fila con 6 rutas y otra con 3.
- **Parada:** si falla cualquiera, no se examina. Se arregla la implementación, no la receta.

## Exámenes

- **Orden:** primero x0 (el `ck_100` publicado tal cual) y después E5-A. Un examen por configuración.
- **Entorno:** lm-eval 0.4.13, FP32, `prefix_token_id=1`, lote 1 y un `HF_MODULES_CACHE` por variante.
- **Tolerancia de x0:**
  - si |x0 − 0,9340051761| ≤ 1e-5, se sigue;
  - si no, se corrige el entorno y se repite x0 una sola vez;
  - si sigue fuera, se compara solo con x0 y se declara.
- `ck_010` a `ck_075` no se reexaminan.

## Regla de envío

- **Se envía E5-A si y solo si E5-A < min(0,9340051761; x0).**
- Si no, se publica el resultado negativo, sin ningún fichero puntuable, y no se prueba ninguna otra receta, peso ni umbral.
- La alternativa «#329 con todas@0,5» (E5-D) queda descartada desde ahora y no se hará.

## Cuentas

- **Piloto heredado de la #304:** 168.933.100.000.000 FLOPs y 1.156 pasadas, declaradas como filas repetidas.
  - tokens = 746.692.000 y filas_repetidas = 246.692, así que tokens − 1000·filas_repetidas = 5e8.
- **FLOPs** = 298.211.452.237.154.574 + 168.933.100.000.000 + C, donde C son las comprobaciones medidas.
- **Parada si C > 8,1e13.** Así `ck_075` sigue redondeando al 75 %: la suma no puede pasar de 261.819.672.413.664.

## Créditos y licencia

- FranciscoAndreo (#325/#326) y VictorUceda (#304/#305/#306). También se citan la #320/#321 y la #329 (Greg3001).
- El aviso de la §4b va en `modeling_marea.py`. Se mantienen intactos LICENSE y los NOTICE de la base, y se añade uno propio.
