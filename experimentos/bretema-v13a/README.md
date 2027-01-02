# Brétema v13a

Brétema v13a añade una séptima lectura al corte final de GolfoUltra v8 de ikergarcia1996. Conserva todos los pesos, índices y cortes del envío #335. La nueva lectura aporta el 30 % de la probabilidad final y las seis rutas originales conservan sus proporciones dentro del 70 % restante.

La ruta gradual toma catorce candidatos cuando la red activa diez expertos. Para cada candidato multiplica su peso original por la sigmoide de cuatro veces la distancia al punto medio entre los expertos 10 y 11, dividida por la diferencia entre las puntuaciones de los expertos 8 y 12 con un mínimo de 10⁻⁶. Después normaliza los pesos. La ruta mantiene los índices y la recuperación causal del modelo base.

La selección se hizo con el corte del 25 %, sobre 128 filas posteriores del dataset de entrenamiento. La variante elegida se comprobó en otras 512 filas posteriores, 128 por lengua. La diferencia ponderada en esa confirmación fue de −0,0000356 BPB. Los cuatro idiomas mejoraron y el límite superior del intervalo por remuestreo pareado fue −0,0000258 BPB. `sondeo.json` y `confirmacion.json` conservan la comparación con la mezcla de seis rutas. Las alternativas A–D combinan pendientes 4 y 8 con pesos del 30 y 50 %.

## Reproducción

Desde la raíz del repositorio, descarga solo el corte de referencia en la revisión indicada. El modelo también necesita el primer archivo oficial de entrenamiento en la caché para verificar el prefijo del índice. Revisa el código antes de ejecutar la comprobación y el examen en un entorno aislado sin red. Usa una carpeta nueva para cada resultado.

```bash
D=experimentos/bretema-v13a
R=resultados/bretema-v13a
hf download Iker/golfo-ultra-v8-posthoc-s101 \
  --revision 0605821d746e659a976eab897a96a9699d34849a \
  --include 'ck_100/*' --local-dir "$R/base"
python "$D/montar.py" "$R/base/ck_100" "$R/ck_100"

lm_eval --model hf \
  --model_args "pretrained=$R/ck_100,prefix_token_id=1,max_length=1000,trust_remote_code=True,dtype=float32" \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size 1 --output_path "$R/eval" --seed 0,1234,1234,1234
python evals/bpb_heldout/tools/bpb_ponderado.py "$R/eval"
```

La evaluación usa lm-eval 0.4.13 y transformers 4.57.6. Los resultados y pesos de los cuatro cortes anteriores proceden del envío #335. El cambio añade una pasada de inferencia por ventana al último corte.

El entrenamiento original está descrito en la [PR #334](https://github.com/cervanteslabs/parametro-golfo/pull/334). Se conserva la licencia Apache-2.0 y las atribuciones del modelo original en NOTICE.
