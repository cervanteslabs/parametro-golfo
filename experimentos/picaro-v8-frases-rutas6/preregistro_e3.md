# Prerregistro de E3 (frases32 + Inner6 sobre picaro-v8)

Escrito el 2027-01-01T10:13:06Z, antes de lanzar el piloto y antes de cualquier examen. Autor: Neorichi.

## Base

- La base es picaro-v8 (ArthurOstapenko, PR #315/#316): `Mindcraft/picaro-v8@ae0d9b433b184d23a78885e857457b1af3abc0a6`.
- Su resultado oficial es 0,936021. Con una sola pasada, su README da 0,9364.
- No se reentrena nada. No cambia ningún peso, ninguna tabla ni ningún módulo calibrado de V8.

## Auditoría previa (CPU, solo filas de entreno, ya hecha)

- El índice se construye con las filas [0, 379.200). Se consulta en [380.096, 380.296), 198.551 posiciones.
- El índice de la #284 propone una continuación, y la memoria de frases de V6/V8 no propone nada, en el **0,622 %** de los tokens. El umbral para seguir era 0,3 %.
- Casi todo procede del tope de 128 apariciones de V6 (0,606 %).
- En esos tokens, p(y) = 0,85.
- Por lengua: ES 0,36 %, CA 0,05 %, GL 1,33 % y EU 2,21 %.

## Piloto (GPU, una pasada por fila)

- **Modelo:** ck_050 de V8, que es V6 al 50 % con su memoria de frases #265.
- **Filas:** las 80 de entreno [380.096, 380.176). Ni ck_050 ni el índice las han visto.
- **Índice de frases:** filas [0, 379.200).
- **Variantes:** frases32 en modo fijo, profundidad 32, con 96 o con 1.024 huecos.
- **Medida:** Δ en mBPB sobre todos los tokens del piloto, con bytes UTF-8 por token.
- **IC95:** bootstrap pareado por filas, 10.000 remuestreos, semilla 0.
- **Regla:**
  - Se usan 1.024 huecos solo si mejoran a 96 en al menos 0,05 mBPB. Si no, 96.
  - **Se sigue** si la variante elegida da Δ ≤ −0,25 mBPB y su IC95 superior es < 0.

## Exámenes (uno por configuración, en este orden)

1. **x0:** V8 tal cual. Debe reproducir 0,936021 ± 1e-5. Si no, se anota y E3 se compara con x0.
2. **e3:** V8 + Inner6 ("todas@0,5" de VictorUceda, #304/#306) + frases32 con los huecos del piloto. Si el piloto no sigue, e3 es V8 + Inner6 sin frases.
3. **e3_1p:** V8 de una pasada + frases32. Solo si el piloto sigue. Sirve para aislar frases32; no se envía.
4. **x1:** V8 de una pasada tal cual. Sirve para aislar; no se envía.
5. **ck_010..ck_075:** los de V8 tal cual. Son los cortes del envío.

## Comprobaciones antes de examinar

- El parche apagado da una salida idéntica a V8 (diferencia máxima 0,0) en 2 filas de entreno.
- La PR #149 pasa sobre e3.

## Envío

- Solo se envía **e3**, y solo si su BPB es **< 0,936596**, es decir, si mejora el 2.º puesto actual.
- No se elige nada más con el examen: ni semillas, ni huecos, ni pesos de rutas.
- No se examina ninguna configuración más.
- Cuentas:
  - tokens = 762.400.000 + 80.000 del piloto;
  - filas_repetidas = 262.400 + 80;
  - FLOPs = los 299.153.907.482.631.813 de V8, más el piloto medido con FlopCounterMode, más las comprobaciones.

## Cambio de una comprobación (10:30 UTC, antes de cualquier examen)

- **Qué falló:** la comprobación de identidad exigía que la diferencia máxima fuera 0,0, y no lo fue.
  - Con el parche apagado, la salida se aparta de V8 como mucho 3,8e-6 en log-probabilidad y 3e-7 en probabilidad, en el 1 % de las posiciones.
  - No hay NaN ni infinitos.
  - La causa probable son las sumas atómicas no deterministas de la GPU (por ejemplo, `index_put_` con acumulación en la memoria de n-gramas).
- **Nuevo criterio:** se pasa V8 dos veces contra sí mismo. El parche apagado no puede apartarse de V8 más de 4 veces ese ruido, y como mucho 1e-5 en log-probabilidad y 1e-6 en probabilidad.
- **Qué no cambia:** el piloto, los huecos, las variantes, el orden de los exámenes y la regla de envío.

## Cambio del criterio de la PR #149 (10:40 UTC, antes de cualquier examen)

- **Qué falló:** la prueba de la PR #149 en E3 dio `future_diff` = 1,14e-5, por encima del tope de 1e-5. El lote (7,6e-6) y el logsumexp (4,8e-7) cumplieron.
- **Diagnóstico** (`diag149.py`, misma semilla y mismas entradas de 4×128):

  | | Misma entrada dos veces | Futuro cambiado, log-p / p | Valores que cambian | Reparto |
  |---|---:|---:|---:|---|
  | V8 sin tocar | 0,0 | 9,5e-6 / 5,4e-7 | 59 % | uniforme en las posiciones 0–63 |
  | E3 | 0,0 | 1,14e-5 / 6,4e-7 | 55 % | uniforme en las posiciones 0–63 |

  Es el mismo efecto en V8 y en E3, con 2 ulps de diferencia. No es ruido aleatorio, porque la misma entrada da lo mismo. Tampoco es una fuga lógica: no se concentra junto a la posición 64 y es del orden del redondeo. Encaja con el bucle por experto de V8, donde cuántos tokens van a cada experto depende de todo el lote. V8 pasa el tope de 1e-5 por poco.
- **Nuevo criterio:**
  - se pasa `pr149.py` también sobre V8;
  - el `future_diff` de E3 no puede superar max(1e-5, 2 × el de V8);
  - el lote sigue por debajo de 5e-5 y el logsumexp por debajo de 1e-5.
- **Qué no cambia:** lo demás del prerregistro.


## Cambio de la lista de exámenes (11:29 UTC, antes de conocer x0 y e3)

- **Qué cambia:** no se reexaminan `ck_010`, `ck_025`, `ck_050` ni `ck_075`. Sus bpb en el envío son los de la PR #316, del examen de ArthurOstapenko.
- **Por qué:**
  - esos cuatro cortes de E3 son los de V8 byte a byte: los 34 ficheros `ck_*` del repo de pesos tienen el mismo tamaño y el mismo SHA-256 de LFS que en `Mindcraft/picaro-v8@ae0d9b43`;
  - reexaminarlos costaría ~3,5 h de GPU y daría los mismos números;
  - x0 (V8 tal cual en `ck_100`) sigue en la lista y comprueba que nuestro examen reproduce el de la #316.
- **Qué no cambia:** el examen de e3, la regla de envío, e3_1p, x1 y el orden de los exámenes que quedan.
