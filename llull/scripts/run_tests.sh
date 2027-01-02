#!/usr/bin/env bash
# CPU-only tests (<= 2 heavy processes at a time). Results in /workspace/logs/cpu_tests.log
set -u
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8
. /workspace/.venv/bin/activate
T=/root/cpu; O=/tmp/eqv; mkdir -p $O
L1=/workspace/l1/experimentos/alberti-v3; ECO=/workspace/eco/experimentos/machado-eco
run() { nice -n 19 python -I $T/equiv_test.py "$@"; }
echo "=== equivalence alberti-v3 pristine vs l1 (llull_s101 config) $(date -u +%T)"
run /tmp/pristine/a3 alberti_v3 "{\"lex_v4_buckets\": 720896}" $O/a3_1b_p.pt & run $L1 alberti_v3 "{\"lex_v4_buckets\": 720896}" $O/a3_1b_l1.pt & wait
python $T/equiv_cmp.py $O/a3_1b_p.pt $O/a3_1b_l1.pt
echo "=== equivalence alberti-v3 pristine vs l1 (default) $(date -u +%T)"
run /tmp/pristine/a3 alberti_v3 "{}" $O/a3_p.pt & run $L1 alberti_v3 "{}" $O/a3_l1.pt & wait
python $T/equiv_cmp.py $O/a3_p.pt $O/a3_l1.pt
echo "=== equivalence machado-eco pristine vs patched (default) $(date -u +%T)"
run /tmp/pristine/eco machado_eco "{}" $O/eco_p.pt & run $ECO machado_eco "{}" $O/eco_x.pt & wait
python $T/equiv_cmp.py $O/eco_p.pt $O/eco_x.pt
for d in $L1 $ECO; do echo "=== authors test_integrity.py in $d $(date -u +%T)"; (cd $d && nice -n 19 python test_integrity.py 2>&1 | tail -25); done
echo "=== repo unit tests $(date -u +%T)"
(cd /workspace/pg && nice -n 19 python -m unittest discover -s tests -p "test_*.py" 2>&1 | tail -6)
echo "=== CPU_TESTS_DONE $(date -u +%T)"
