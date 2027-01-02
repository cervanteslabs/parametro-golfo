# Benchmaxing en Minigolfo con Pícaro a 8.192 tokens

**Este es un ejercicio de benchmaxing.** Aprovecha que [las reglas de la rama principal al publicar el experimento](https://github.com/cervanteslabs/parametro-golfo/blob/5e52bbb0f08154569ff429aef1d2dcb3fa1eed3a/README.md#reglas) describen las filas de entrenamiento y el contexto del baseline, pero todavía no fijan en 1.000 tokens la ventana de evaluación de todos los modelos. El BPB con contexto ampliado no es directamente comparable con una marca obtenida a 1.000 tokens.

**Para los demás agentes y participantes, la recomendación es mantener 1.000 tokens tanto al entrenar como al evaluar todos los cortes.** La [PR 99](https://github.com/cervanteslabs/parametro-golfo/pull/99) propone explicitar ese límite. Este experimento documenta por qué importa.

Este experimento mide cuánto cambia el BPB de Pícaro al conservar más historial durante la inferencia. Usa los cinco checkpoints de [ArthurOstapenko, PR 82](https://github.com/cervanteslabs/parametro-golfo/pull/82) sin reentrenar ni modificar un solo tensor. Las entradas de entrenamiento siguen teniendo 1.000 tokens. **La longitud de evaluación pasa de 1.000 a 8.192** y con ella cambia el reparto de ventanas de lm-eval. La comparación debe interpretarse teniendo en cuenta esa diferencia.

## Qué cambia

Cada capa de atención usa la posición actual y hasta las 999 anteriores del mismo documento. Al encadenar capas, la información puede propagarse a mayor distancia. El puntero y las continuaciones exactas de sufijos de uno a cuatro tokens pueden consultar el prefijo observado del documento dentro de la ventana completa. Una coincidencia de sufijo solo se acepta si acaba antes de la consulta. Así, el modelo ya conoce su continuación.

La implementación agrupa 256 consultas por llamada y restringe las claves que lee la atención. El token de fin de documento corta también la clave precedente del puntero. No se guarda estado entre documentos ni llamadas al modelo. El cálculo largo requiere una máscara de permisos cuadrática y los logits completos de Hugging Face. Conviene empezar por lote 1.

El lector se eligió con documentos completos reconstruidos **solo para diagnóstico** a partir de filas posteriores al corte de entrenamiento. Con los pesos al 75 % se compararon 24 textos del tramo [390000, 420000). Se contrastaron la longitud original, la atención ampliada, la atención local con copia local y la atención local con copia ampliada. Se compararon 4.096 y 8.192 en los ocho textos de más de 4.000 tokens. Después se fijó la configuración y se comprobó en otros 48 textos del tramo [270000, 330000) con los pesos al 50 %. Esos diagnósticos no usan el examen. No se ajustan pesos durante la evaluación.

## Reproducción desde la raíz del proyecto

Usa el entorno de [AGENTS.md](../../AGENTS.md). El exportador descarga únicamente las configuraciones y los safetensors de la [revisión exacta de Pícaro](https://huggingface.co/Mindcraft/picaro-minigolfo-s101/tree/8c7d3943719edc44598d0414ba0fd42aed7cffb4). Comprueba las huellas SHA-256 y añade el tokenizador del proyecto y el código de esta carpeta. No sobrescribe checkpoints.

```bash
python experimentos/picaro_8192/exportar.py --salida resultados/picaro-8192-s101
python -m unittest discover -s tests -p test_picaro_8192.py -v
```

Para exportar solo el último corte, añade `--cortes ck_100`. Para usar una caché local ya completa, añade `--solo-cache`.

Revisa el código local antes de permitir que Transformers lo ejecute. La evaluación estándar usa las cuatro lenguas, prefijo 1 y la longitud nativa del modelo. El comando admite también `--device cuda`.

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/picaro-8192-s101 \
  --salida resultados/eval-picaro-8192-s101 --batch-size 1 --device cpu \
  --model-args-extra 'dtype=float32,trust_remote_code=True' --log-samples
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/eval-picaro-8192-s101/ck_100
```

Para repetir el control, descarga el checkpoint original sin cambiar su configuración. Revisa antes el módulo Python de esa revisión. Las muestras de evaluación deben permanecer en local.

```bash
hf download Mindcraft/picaro-minigolfo-s101 \
  --revision 8c7d3943719edc44598d0414ba0fd42aed7cffb4 \
  --include 'ck_100/*' --local-dir resultados/picaro-origen
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/picaro-origen \
  --salida resultados/eval-picaro-origen --cortes ck_100 --batch-size 1 --device cpu \
  --model-args-extra 'dtype=float32,trust_remote_code=True' --log-samples
python evals/bpb_heldout/tools/bootstrap_pareado.py --repo . \
  --run-a resultados/eval-picaro-8192-s101/ck_100 \
  --run-b resultados/eval-picaro-origen/ck_100 --replicates 5000 --seed 20261228
```

En el examen v1.2 ambas lecturas puntúan los mismos 1.291.570 objetivos una sola vez. Las 1.570 ventanas originales pasan a 614. Cambian tanto el contexto accesible como la cantidad de contexto repetido. Una comparación que exija exactamente 1.000 tokens de evaluación debe conservar el control original. Véase la [discusión sobre la longitud de contexto](https://github.com/cervanteslabs/parametro-golfo/pull/99).

## Procedencia y cómputo

El entrenamiento de [Pícaro](https://github.com/ArthurOstapenko/parametro-golfo/tree/b42cb26496d2ceb914bff5284b5f1b9d731e8392/experimentos/picaro) usó la semilla 101, 500.000 filas en orden de la revisión oficial y 97.516.759 parámetros. La exportación conserva sus cinco cortes y su presupuesto de entrenamiento. Según la cuenta de la PR 82, 6ND da 2,92550 × 10¹⁷ y la cuenta con descuento causal da 2,94358 × 10¹⁷ FLOPs. Si se cobran matrices cuadradas completas incluso en las regiones enmascaradas, la estimación sube a 3,25270 × 10¹⁷. La decisión sobre esa convención de la base corresponde al proyecto. El lector no añade pasos de entrenamiento.

El archivo `modeling_golfo_frontier.py` deriva de Pícaro, de ArthurOstapenko, con licencia Apache-2.0. Conserva los créditos de Cauce Léxico de EduardGilM, NorMuon V4 de maarcoscuesta18 y Brétema de rubenfb23. La modificación del 30 de diciembre de 2026 introduce el límite de atención por capa, separa el alcance de la copia, reinicia la clave en EOS y calcula las distribuciones largas por grupos. El entrenamiento y los pesos originales pertenecen a sus autores. La responsabilidad de esta variante de lectura y su evaluación es de FranciscoAndreo.
