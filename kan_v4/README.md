# Lexical mHC2 Cross-SplineKAN v4 para Minigolfo

Experimento de una semilla (`101`) derivado de la exploración iterativa sobre `kan_v3` y consolidado mediante cuatro componentes ortogonales validados en iso-FLOPs: transporte residual doblemente estocástico de dos corrientes (`mHC2`), splines cruzadas temporales limpias en fronteras EOS (`cross_spline`), banco léxico compacto con atención rotatoria local y puntero de copia causal con sufijos exactos, y optimización Headwise-64 QKV NorMuon (`NS=3`).

Alcanza **`1,0291` de BPB ponderado** (`1,029135`) en `evals/bpb_heldout` v1.2 — **−11,95 %** (`−0,1396` BPB) sobre el baseline GPT-98M (`1,1688`) y **−0,0038** sobre `kan_v3` (`1,0330`) — con **`106.280.287` parámetros** (`−21,8 M` frente a `kan_v3`, `79.018.303` activos por token) y **499.968.000 tokens** (`7.812` pasos completos) dentro de `3 × 10¹⁷` FLOPs (`2,9963 × 10¹⁷`, `99,88 %`).

## Arquitectura (`lexical_mhc2_cross_splinekan`)

Doce bloques independientes de ancho `704`, once cabezas de `64` y FFN de `2.528` canales:

1. **Transporte residual doblemente estocástico (`mHC2`, `StreamRead`)**: dos corrientes residuales mezcladas antes de atención y FFN mediante matrices 2×2 exactamente doblemente estocásticas (`[[p, 1-p], [1-p, p]]`), sin necesidad de iteraciones Sinkhorn, colapsadas al final mediante softmax aprendido. Mantiene plana la escala RMS de entrada al FFN a lo largo de las 12 capas (`1,47–1,61`).
2. **Cross-SplineKAN (`cross_spline`)**: cada canal evalúa una spline cuadrática C¹ de 5 nudos (`0, ±0,6, ±1,5`; 30.336 curvas en FP32) inicializada en el prior par `z² / √2` (`a=0, b=1/√2, c=-1/√2, d..g=0`), combinada con un producto cruzado entre la mitad pareja y el paso anterior filtrado por delimitador EOS (`one`):

       p_t = pad(z_{t-1}) · one_t,   r_t = swap_halves(p_t)
       y_t = spline5(z_t + coupling · r_t) + scale · z_t · r_t · (1 + 0,5 tanh(p_t))

3. **Atención con prior local rotatorio y puerta por cabeza**: convolución causal de 3 pasos con máscara EOS (`one`, `two`), QK-Norm, RoPE, desplazamientos locales en espacio rotado (`aux_cos_q`, `aux_cos_k`, manteniendo al 100 % `scaled_dot_product_attention(..., is_causal=True)`), *value residuals* desde la primera capa y puerta sigmoide por cabeza (`gate_proj`).
4. **Banco léxico compacto, KAN de lectura y copia causal con evidencia**:
   - Tres tablas de dimensión `96`: `131.072` cubetas de bigramas + `16.384` unigramas exactos de `prev` y `16.384` de `older` (ahorrando `21,8 M` de parámetros respecto a las tres tablas completas de `kan_v3`), moduladas por una puerta sigmoide dependiente del token (`proj_lex_gate`).
   - Spline residual `kan_read` de 7 nudos (`spline7`) en la salida antes de `readout`.
   - Puntero de copia causal intradocumento de 2 cabezas (estrictamente dentro del mismo segmento EOS) enriquecido con coincidencia exacta de sufijos (`r = 1..3`), caché empírica de continuaciones y spline de 3 nudos (`delta3`) sobre la evidencia logarítmica de recuentos. En entrenamiento marginaliza solo el objetivo; en inferencia devuelve log-probabilidades.

## Optimización y presupuesto de FLOPs

- **Optimizador (`kan_v4/optim.py`)**: Headwise-64 QKV NorMuon (separa las 33 cabezas de Q/K/V en bloques de `64 × 704` con `NS=3` iteraciones Newton–Schulz, normalización de varianza por filas y *cautious decay* `0,05`) + AdamW con warmups rápidos por grupo (`10/16/20/16/25/25` pasos), `betas=(0.8, 0.999)` en `readout` y `(0.9, 0.95)` en el resto, y caída lineal en el último 60 % hasta el `1,5 %` del pico.
- **Auditoría exacta (`kan_v4/audit.py`)**: contabilidad entera conservadora (2 FLOPs/MAC, factor `3×` sobre el pase directo, atención cuadrada completa `T²`, sin descuentos por BF16). Cobra explícitamente `mHC2`, `spline_cross_kan` (`57·m`), convolución con máscara EOS, puerta por cabeza, desplazamientos rotatorios, `kan_read`, banco léxico con puerta, puntero de copia completo (sufijos `r=1..3`, caché y `delta3`), `lm_head`, entropía cruzada, Newton–Schulz (`NS=3`), escalares Muon/AdamW, recorte y margen auxiliar. Total: `299.630.188.659.999.456` FLOPs (`99,877 %` de `3 × 10¹⁷`).

## Reproducción

Desde la raíz del repositorio con Python 3.12 y 1× GPU NVIDIA (probado en 1× H200 SXM5 141GB con PyTorch `2.16.0+cu132`, `microbatch=64` y `net.compile(dynamic=False)` en `39,9 min`, pico `74,23 GiB` VRAM; en GPUs de 80 GB usar `--microbatch 16` o `32`):

```bash
python -m pip install torch==2.16.0 -r kan_v4/requirements.txt
python -m unittest -v kan_v4.test_kan_v4
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m kan_v4.run_remote --microbatch 64
python -m kan_v4.verify resultados/kan_v4
```

Para entrenamiento manual paso a paso:

```bash
python -m kan_v4.get_data
python -u -m kan_v4.train --microbatch 64
for ck in ck_010 ck_025 ck_050 ck_075 ck_100; do
  lm_eval --model hf \
    --model_args pretrained=resultados/kan_v4/s101/$ck,prefix_token_id=1,trust_remote_code=True \
    --tasks spanislm_bpb_heldout \
    --include_path evals/bpb_heldout/tasks \
    --batch_size auto \
    --output_path resultados/kan_v4/eval_bpb/$ck
  python evals/bpb_heldout/tools/bpb_ponderado.py resultados/kan_v4/eval_bpb/$ck
done
python -u -m kan_v4.diagnose
```
