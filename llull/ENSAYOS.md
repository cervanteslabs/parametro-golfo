# Resultados de los ensayos

Evaluación oficial (`evaluar_ejecucion.py`: lm-eval, `max_length=1000`, FP32). BPB por lengua y ponderado (0,4 ES + 0,2 CA + 0,2 GL + 0,2 EU). Se actualiza a medida que terminan los runs.

- `bake_*`: ensayo al 20 % del cómputo. `u100k` = 100.000 filas únicas repetidas hasta el 20 %. Los `bake_a3_*` y `bake_1b_*` usan 100.000 filas en una pasada.
- `machado_s10*`: `machado` completo con 1.888.000 filas únicas (Datos ampliados). `full500k_ref_s101`: `machado` completo con 500.000 filas únicas repetidas.
- `llull_s101`: run completo de alberti-v3 con tablas de 720.896 filas.
- `v2_*`: runs completos sobre `machado-eco` (3 pasadas exactas a las filas 0..499.999). `v2_eco_ref` es eco sin cambios; el resto cambia lo que dice la columna Override.

| Ejecución | Corte | ES | CA | GL | EU | Ponderado | Override | Argumentos extra |
|---|---|---:|---:|---:|---:|---:|---|---|
| `b1_p18_l262_eng_drop_s101` | ck_010 | 1,0717 | 1,1952 | 1,2488 | 1,3651 | 1,1905 | | |
| `b1_p18_l262_eng_drop_s101` | ck_025 | 0,9685 | 1,0701 | 1,1292 | 1,2281 | 1,0729 | | |
| `b1_p18_l262_eng_drop_s101` | ck_050 | 0,9207 | 1,0084 | 1,0673 | 1,1557 | 1,0146 | | |
| `b1_p18_l262_eng_drop_s101` | ck_075 | 0,8955 | 0,9765 | 1,0351 | 1,1161 | 0,9837 | | |
| `b1_p18_l262_eng_drop_s101` | ck_100 | 0,8789 | 0,9537 | 1,0137 | 1,0907 | 0,9632 | | |
| `b2_p18_l720_eng_drop_s101` | ck_010 | 1,0689 | 1,1938 | 1,2484 | 1,3617 | 1,1884 | | |
| `b2_p18_l720_eng_drop_s101` | ck_025 | 0,9669 | 1,0692 | 1,1267 | 1,2237 | 1,0707 | | |
| `b2_p18_l720_eng_drop_s101` | ck_050 | 0,9189 | 1,0094 | 1,0655 | 1,1539 | 1,0133 | | |
| `b2_p18_l720_eng_drop_s101` | ck_075 | 0,8946 | 0,9772 | 1,0342 | 1,1144 | 0,9830 | | |
| `b2_p18_l720_eng_drop_s101` | ck_100 | 0,8812 | 0,9584 | 1,0175 | 1,0947 | 0,9666 | | |
| `bake_1b_lrp004_s101` | ck_100 | 1,2830 | 1,4029 | 1,4894 | 1,6013 | 1,4119 | `{"lex_v4_buckets": 720896}` | `--preset alberti_v3 --max-rows 100000 --batch 50 --micro 25 --unique-rows 100000 --lr-pairs 0.004` |
| `bake_a3_1b_s101` | ck_100 | 1,2821 | 1,4029 | 1,4848 | 1,6026 | 1,4109 | `{"lex_v4_buckets": 720896}` | `--preset alberti_v3 --max-rows 100000 --batch 50 --micro 25 --unique-rows 100000` |
| `bake_a3_1b_s102` | ck_100 | 1,5730 | 1,7046 | 1,7977 | 1,8739 | 1,7045 | `{"lex_v4_buckets": 720896}` | `--preset alberti_v3 --max-rows 100000 --batch 50 --micro 25 --unique-rows 100000 --seed 102` |
| `bake_a3_engram_s101` | ck_100 | 1,3241 | 1,4390 | 1,5245 | 1,6384 | 1,4500 | `{"engram_layers": [1, 7, 13]}` | `--preset alberti_v3 --max-rows 100000 --batch 50 --micro 25 --unique-rows 100000` |
| `bake_a3_ref_s101` | ck_100 | 1,4097 | 1,5322 | 1,6293 | 1,7303 | 1,5422 | `{}` | `--preset alberti_v3 --max-rows 100000 --batch 50 --micro 25 --unique-rows 100000` |
| `bake_ademamix_s101` | ck_100 | 0,9825 | 1,0745 | 1,1351 | 1,2304 | 1,0810 | `{}` | `--ademamix` |
| `bake_d1024lm_u100k_s101` | ck_100 | 1,1032 | 1,2159 | 1,2735 | 1,3891 | 1,2170 | `{"hidden_size": 1024, "attn_dim": 1024, "intermediate_size": 3968, "lex_v4_buckets": 65536, "moe_experts": 16}` | `--max-rows 93824 --micro 8 --unique-rows 100000` |
| `bake_d448_u100k_s101` | ck_100 | 1,0214 | 1,1392 | 1,2088 | 1,3404 | 1,1462 | `{"hidden_size": 448, "attn_dim": 384, "intermediate_size": 1728}` | `--max-rows 258560 --micro 32 --unique-rows 100000` |
| `bake_d512_u100k_s101` | ck_100 | 1,0072 | 1,1138 | 1,1799 | 1,2918 | 1,1200 | `{"hidden_size": 512, "attn_dim": 512, "intermediate_size": 1984}` | `--max-rows 217088 --micro 32 --unique-rows 100000` |
| `bake_d512_wd05_u100k_s101` | ck_100 | 1,0079 | 1,1153 | 1,1800 | 1,2931 | 1,1208 | `{"hidden_size": 512, "attn_dim": 512, "intermediate_size": 1984}` | `--max-rows 217088 --micro 32 --wd-matrix 0.05 --unique-rows 100000` |
| `bake_d640_u100k_s101` | ck_100 | 1,0215 | 1,1259 | 1,1900 | 1,2967 | 1,1311 | `{"hidden_size": 640, "attn_dim": 640, "intermediate_size": 2432}` | `--max-rows 166912 --micro 32 --unique-rows 100000` |
| `bake_d768_u100k_s101` | ck_100 | 1,0409 | 1,1483 | 1,2086 | 1,3136 | 1,1505 | `{"hidden_size": 768, "attn_dim": 768, "intermediate_size": 2944}` | `--max-rows 133888 --micro 32 --unique-rows 100000` |
| `bake_d896lm_u100k_s101` | ck_100 | 1,0807 | 1,1903 | 1,2494 | 1,3592 | 1,1920 | `{"hidden_size": 896, "attn_dim": 896, "intermediate_size": 3392, "lex_v4_buckets": 65536, "moe_experts": 16}` | `--max-rows 111104 --micro 32 --unique-rows 100000` |
| `bake_engram159_s101` | ck_100 | 0,9502 | 1,0375 | 1,0945 | 1,1838 | 1,0433 | `{"engram_layers": [1, 5, 9]}` | `` |
| `bake_engram159_u100k_s101` | ck_100 | 1,1134 | 1,3066 | 1,4001 | 1,5806 | 1,3028 | `{"engram_layers": [1, 5, 9]}` | `--unique-rows 100000` |
| `bake_g8_u100k_s101` | ck_100 | 1,0825 | 1,2637 | 1,3490 | 1,5274 | 1,2610 | `{"moe_experts": 128, "moe_topk": 8, "moe_expert_dim": 96}` | `--unique-rows 100000` |
| `bake_la075_s101` | ck_100 | 0,9547 | 1,0397 | 1,0985 | 1,1860 | 1,0467 | | |
| `bake_llull0_s101` | ck_100 | 1,4179 | 1,5411 | 1,6292 | 1,7309 | 1,5474 | `{"engram_layers": [1, 7, 13], "lex_v4_buckets": 720896}` | `--preset alberti_v3 --max-rows 100000 --batch 50 --micro 25 --unique-rows 100000` |
| `bake_machado_s101` | ck_100 | 0,9519 | 1,0384 | 1,0979 | 1,1863 | 1,0453 | | |
| `bake_ngram234_s101` | ck_100 | 0,9649 | 1,0605 | 1,1157 | 1,2139 | 1,0640 | `{"ngram_orders": [2, 3, 4], "ngram_buckets": [16384, 16777213, 33554393]}` | `--ngram-files 2:/workspace/ngram/ngram_o2.npz,3:/workspace/ngram/ngram_o3.npz,4:/workspace/ngram_hi/ngram_o4.npz` |
| `bake_ref_fix_s101` | ck_100 | 0,9516 | 1,0383 | 1,0967 | 1,1869 | 1,0450 | `{}` | `` |
| `bake_ref_u100k_s101` | ck_100 | 1,0860 | 1,2617 | 1,3461 | 1,5203 | 1,2600 | `{}` | `--unique-rows 100000` |
| `bake_wd05_u100k_s101` | ck_100 | 1,0839 | 1,2567 | 1,3393 | 1,5145 | 1,2557 | `{}` | `--wd-matrix 0.05 --unique-rows 100000` |
| `c16_p18_regfase60_cool_s101` | ck_010 | 1,0682 | 1,1918 | 1,2456 | 1,3620 | 1,1872 | | |
| `c16_p18_regfase60_cool_s101` | ck_025 | 0,9654 | 1,0671 | 1,1243 | 1,2246 | 1,0693 | | |
| `e1b_v2_dbl_s101` | ck_010 | 1,0640 | 1,1868 | 1,2408 | 1,3572 | 1,1826 | | |
| `e1b_v2_dbl_s101` | ck_025 | 0,9618 | 1,0630 | 1,1203 | 1,2188 | 1,0651 | | |
| `e1b_v2_dbl_s101` | ck_050 | 0,9158 | 1,0041 | 1,0611 | 1,1498 | 1,0093 | | |
| `e1b_v2_dbl_s101` | ck_075 | 0,8935 | 0,9737 | 1,0316 | 1,1131 | 0,9811 | | |
| `e1b_v2_dbl_s101` | ck_100 | 0,8805 | 0,9546 | 1,0138 | 1,0936 | 0,9646 | | |
| `e2_v2_dbl_eco6_s101` | ck_010 | 1,0646 | 1,1854 | 1,2404 | 1,3562 | 1,1822 | | |
| `e2_v2_dbl_eco6_s101` | ck_025 | 0,9616 | 1,0606 | 1,1187 | 1,2181 | 1,0641 | | |
| `e2_v2_dbl_eco6_s101` | ck_050 | 0,9159 | 1,0031 | 1,0612 | 1,1507 | 1,0094 | | |
| `e2_v2_dbl_eco6_s101` | ck_075 | 0,8943 | 0,9741 | 1,0325 | 1,1156 | 0,9821 | | |
| `e2_v2_dbl_eco6_s101` | ck_100 | 0,8836 | 0,9579 | 1,0181 | 1,0977 | 0,9682 | | |
| `e4_v2_dbl_720k_eco6_s101` | ck_010 | 1,0620 | 1,1852 | 1,2387 | 1,3506 | 1,1797 | | |
| `e4_v2_dbl_720k_eco6_s101` | ck_025 | 0,9594 | 1,0593 | 1,1165 | 1,2130 | 1,0615 | | |
| `e4_v2_dbl_720k_eco6_s101` | ck_050 | 0,9129 | 1,0011 | 1,0564 | 1,1440 | 1,0055 | | |
| `e4_v2_dbl_720k_eco6_s101` | ck_075 | 0,8922 | 0,9725 | 1,0282 | 1,1107 | 0,9792 | | |
| `e4_v2_dbl_720k_eco6_s101` | ck_100 | 0,8876 | 0,9642 | 1,0240 | 1,1071 | 0,9741 | | |
| `e5_v2_dbl_eco6_drop0_s101` | ck_010 | 1,0667 | 1,1893 | 1,2437 | 1,3630 | 1,1859 | | |
| `e5_v2_dbl_eco6_drop0_s101` | ck_025 | 0,9658 | 1,0668 | 1,1250 | 1,2258 | 1,0698 | | |
| `e5_v2_dbl_eco6_drop0_s101` | ck_050 | 0,9179 | 1,0055 | 1,0640 | 1,1535 | 1,0118 | | |
| `e5_v2_dbl_eco6_drop0_s101` | ck_075 | 0,8943 | 0,9736 | 1,0322 | 1,1148 | 0,9818 | | |
| `e5_v2_dbl_eco6_drop0_s101` | ck_100 | 0,8807 | 0,9546 | 1,0140 | 1,0931 | 0,9646 | | |
| `full500k_ref_s101` | ck_010 | 1,0112 | 1,1270 | 1,1804 | 1,2878 | 1,1235 | | |
| `full500k_ref_s101` | ck_025 | 0,9269 | 1,0240 | 1,0787 | 1,1696 | 1,0252 | | |
| `full500k_ref_s101` | ck_050 | 0,9025 | 0,9899 | 1,0483 | 1,1346 | 0,9956 | | |
| `full500k_ref_s101` | ck_075 | 0,8964 | 0,9814 | 1,0419 | 1,1310 | 0,9894 | | |
| `full500k_ref_s101` | ck_100 | 0,9023 | 1,0012 | 1,0647 | 1,1609 | 1,0063 | | |
| `llull_s101` | ck_010 | 1,1048 | 1,2301 | 1,2881 | 1,4081 | 1,2272 | `{"lex_v4_buckets": 720896}` | `` |
| `llull_s101` | ck_025 | 0,9896 | 1,0991 | 1,1567 | 1,2633 | 1,0996 | `{"lex_v4_buckets": 720896}` | `` |
| `llull_s101` | ck_050 | 0,9339 | 1,0258 | 1,0832 | 1,1739 | 1,0301 | `{"lex_v4_buckets": 720896}` | `` |
| `llull_s101` | ck_075 | 0,9076 | 0,9907 | 1,0478 | 1,1340 | 0,9975 | `{"lex_v4_buckets": 720896}` | `` |
| `llull_s101` | ck_100 | 0,8907 | 0,9689 | 1,0249 | 1,1060 | 0,9762 | `{"lex_v4_buckets": 720896}` | `` |
| `machado_s101` | ck_010 | 1,0114 | 1,1271 | 1,1799 | 1,2888 | 1,1237 | | |
| `machado_s101` | ck_025 | 0,9273 | 1,0230 | 1,0786 | 1,1693 | 1,0251 | | |
| `machado_s101` | ck_050 | 0,8937 | 0,9768 | 1,0314 | 1,1188 | 0,9829 | | |
| `machado_s101` | ck_075 | 0,8739 | 0,9497 | 1,0036 | 1,0852 | 0,9572 | | |
| `machado_s101` | ck_100 | 0,8601 | 0,9304 | 0,9853 | 1,0636 | 0,9399 | | |
| `machado_s102` | ck_010 | 1,0114 | 1,1269 | 1,1793 | 1,2865 | 1,1231 | | |
| `machado_s102` | ck_025 | 0,9271 | 1,0232 | 1,0778 | 1,1684 | 1,0247 | | |
| `machado_s102` | ck_050 | 0,8929 | 0,9771 | 1,0315 | 1,1188 | 0,9826 | | |
| `machado_s102` | ck_075 | 0,8729 | 0,9496 | 1,0039 | 1,0857 | 0,9570 | | |
| `machado_s102` | ck_100 | 0,8594 | 0,9303 | 0,9850 | 1,0647 | 0,9398 | | |
| `v2_combo_s101` | ck_010 | 1,0081 | 1,1230 | 1,1775 | 1,2830 | 1,1200 | `{"lex_v4_buckets": 720896, "engram_layers": [1, 7], "moe_experts": 64}` | `` |
| `v2_combo_s101` | ck_025 | 0,9273 | 1,0215 | 1,0776 | 1,1668 | 1,0241 | `{"lex_v4_buckets": 720896, "engram_layers": [1, 7], "moe_experts": 64}` | `` |
| `v2_combo_s101` | ck_050 | 0,9086 | 0,9955 | 1,0568 | 1,1430 | 1,0025 | `{"lex_v4_buckets": 720896, "engram_layers": [1, 7], "moe_experts": 64}` | `` |
| `v2_eng_e64_s101` | ck_010 | 1,0135 | 1,1293 | 1,1841 | 1,2924 | 1,1265 | `{"engram_layers": [1, 7], "moe_experts": 64}` | `` |
| `v2_eng_e64_s101` | ck_025 | 0,9335 | 1,0278 | 1,0855 | 1,1770 | 1,0315 | `{"engram_layers": [1, 7], "moe_experts": 64}` | `` |
| `v2_eng_e64_s101` | ck_050 | 0,9022 | 0,9858 | 1,0454 | 1,1279 | 0,9927 | `{"engram_layers": [1, 7], "moe_experts": 64}` | `` |
| `v2_eng_e64_s101` | ck_075 | 0,8872 | 0,9672 | 1,0260 | 1,1096 | 0,9754 | `{"engram_layers": [1, 7], "moe_experts": 64}` | `` |
| `v2_eng_e64_s101` | ck_100 | 0,8831 | 0,9668 | 1,0296 | 1,1135 | 0,9752 | `{"engram_layers": [1, 7], "moe_experts": 64}` | `` |
| `v2_lex524k_s101` | ck_010 | 1,0132 | 1,1289 | 1,1840 | 1,2896 | 1,1258 | `{"lex_v4_buckets": 524288}` | `` |
| `v2_lex524k_s101` | ck_025 | 0,9308 | 1,0261 | 1,0830 | 1,1709 | 1,0283 | `{"lex_v4_buckets": 524288}` | `` |
| `v2_lex524k_s101` | ck_050 | 0,9083 | 0,9951 | 1,0552 | 1,1379 | 1,0010 | `{"lex_v4_buckets": 524288}` | `` |
| `v2_p18_l720_s101` | ck_010 | 1,0664 | 1,1898 | 1,2441 | 1,3581 | 1,1849 | `{"hidden_size": 512, "num_hidden_layers": 18, "attn_dim": 512, "moe_layers": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17], "moe_expert_dim": 320, "lex_v4_buckets": 720896}` | `` |
| `v2_p18_l720_s101` | ck_025 | 0,9627 | 1,0637 | 1,1208 | 1,2194 | 1,0659 | `{"hidden_size": 512, "num_hidden_layers": 18, "attn_dim": 512, "moe_layers": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17], "moe_expert_dim": 320, "lex_v4_buckets": 720896}` | `` |
| `v2_p18_l720_s101` | ck_050 | 0,9150 | 1,0037 | 1,0596 | 1,1479 | 1,0082 | `{"hidden_size": 512, "num_hidden_layers": 18, "attn_dim": 512, "moe_layers": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17], "moe_expert_dim": 320, "lex_v4_buckets": 720896}` | `` |
| `v2_p18_l720_s101` | ck_075 | 0,8958 | 0,9774 | 1,0342 | 1,1175 | 0,9841 | `{"hidden_size": 512, "num_hidden_layers": 18, "attn_dim": 512, "moe_layers": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17], "moe_expert_dim": 320, "lex_v4_buckets": 720896}` | `` |
| `v2_p18_l720_s101` | ck_100 | 0,8925 | 0,9721 | 1,0329 | 1,1171 | 0,9814 | `{"hidden_size": 512, "num_hidden_layers": 18, "attn_dim": 512, "moe_layers": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17], "moe_expert_dim": 320, "lex_v4_buckets": 720896}` | `` |
