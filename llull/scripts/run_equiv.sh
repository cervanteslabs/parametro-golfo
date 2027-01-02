#!/usr/bin/env bash
set -u
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8
. /workspace/.venv/bin/activate
T=/root/cpu; O=/tmp/eqv; mkdir -p $O
L1=/workspace/l1/experimentos/alberti-v3; ECO=/workspace/eco/experimentos/machado-eco
run() { nice -n 19 python -I $T/equiv_test.py "$@"; }
pair() { # name pristine patched preset ov
  echo "=== equivalence $1 $(date -u +%T)"
  run $2 $4 "$5" $O/$1_p.pt & run $3 $4 "$5" $O/$1_x.pt & wait
  python -I $T/equiv_cmp.py $O/$1_p.pt $O/$1_x.pt
}
pair a3_llull_s101 /tmp/pristine/a3 $L1 alberti_v3 '{"lex_v4_buckets": 720896}'
pair a3_default /tmp/pristine/a3 $L1 alberti_v3 '{}'
pair eco_default /tmp/pristine/eco $ECO machado_eco '{}'
echo "=== EQUIV_DONE $(date -u +%T)"
