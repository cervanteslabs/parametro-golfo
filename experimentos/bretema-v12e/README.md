# Brétema v12e

Cerca del octavo experto, una diferencia mínima en la puntuación puede excluir por completo al noveno. Probamos a suavizar ese límite en una de las pasadas. Se conservan los pesos, índices y datos de [Iberia Marea F](https://github.com/cervanteslabs/parametro-golfo/pull/326) de FranciscoAndreo. El cambio afecta solo a la inferencia del último corte.

## Cálculo

Partimos de la mezcla de [Greg3001](https://github.com/cervanteslabs/parametro-golfo/pull/329). El último corte recibe el 95 % del peso y el anterior el 5 %, siempre en probabilidades. El anterior combina top 8 al 50 % con top 7, 9 y 10 a partes iguales. El último combina top 8 al 50 % con otras cuatro rutas al 12,5 % cada una (sustituir el octavo por el noveno y top 9, 7 y 10).

En v12e reservamos un 30 % de la mezcla del último corte para una sexta ruta. En cada capa tomamos los doce primeros expertos por puntuación con sesgo s. Multiplicamos su peso original por
`sigmoid(4 × (s − (s8 + s9)/2) / max(s6 − s10, 0.000001))`
y normalizamos. El resto de la mezcla conserva sus proporciones. Son diez pasadas por ventana frente a nueve en la base. No se ajustan parámetros ni se añade cómputo de entrenamiento.

Elegimos la variante con el corte del 25 % en 256 filas posteriores de entrenamiento (64 por lengua), antes de evaluar el corte final. Comparada con las cinco rutas sobre ese mismo corte, la diferencia ponderada fue −0,0000542 BPB. El efecto es pequeño. No conocemos su rendimiento en el examen reservado.

## Reproducción desde la raíz

Con PyTorch, safetensors, transformers 4.57.6 y lm-eval 0.4.13, descarga la revisión indicada. Revisa el código antes de ejecutar el modelo en un entorno aislado sin red. Usa una carpeta nueva para cada evaluación.

```bash
D=experimentos/bretema-v12e
R=resultados/bretema-v12e
hf download FranJAndreo/iberia-marea-rutas-foco-plus-f-s102 \
  --revision b435358c420ada878e314948208da28d922bf8e0 --local-dir "$R/base"
python "$D/montar.py" "$R/base/ck_100" "$R/base/ck_075" "$R/ck_100"
# Dentro del entorno aislado
python "$D/comprobar.py" "$R/ck_100"
lm_eval --model hf \
  --model_args "pretrained=$R/ck_100,prefix_token_id=1,max_length=1000,trust_remote_code=True,dtype=float32" \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size 1 --output_path "$R/eval/ck_100"
python evals/bpb_heldout/tools/bpb_ponderado.py "$R/eval/ck_100"
```

Los cortes del 10, 25, 50 y 75 % y sus JSON proceden íntegramente del envío #326. Se pueden evaluar desde `$R/base/ck_XXX`. El modelo final incluye ambos lectores en un único fichero con los tensores del 75 % bajo el prefijo `anterior.`. Se comprobó la igualdad de todos los tensores con el modelo fragmentado evaluado.

## Autoría

Modificación de rubenfb23 sobre el [código de FranciscoAndreo](https://github.com/cervanteslabs/parametro-golfo/pull/325), Apache-2.0. Véanse LICENSE, NOTICE, NOTICE-ns5 y NOTICE-titan5. Atribución de las rutas a VictorUceda (#304) y Neorichi (#320), de la mezcla de cortes a CalvoSeko (#288) y Paola (#318) y de la combinación usada como referencia a Greg3001 (#329).
