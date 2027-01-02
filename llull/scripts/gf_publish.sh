#!/usr/bin/env bash
# Publish one finished full run as an llull-vN envío: HF upload (5 cks, verified) + envío skeleton in /root/envios/NAME.
# Usage: bash gf_publish.sh TAG NAME "BASE_TEXT"     e.g. bash gf_publish.sh v2_p18_l720_s101 llull-v2 "Parte de machado-eco (Iznardo, #165)."
set -uo pipefail
TAG=$1; NAME=$2; BASE=$3; W=/workspace; RUN=$W/runs/$TAG; SEED=101; REPO=Greg3001/minigolfo-$NAME-s$SEED
. $W/.venv/bin/activate
echo "PUBLISH $TAG as $NAME -> $REPO start=$(date -u +%T)"
until grep -q EVAL_DONE $W/logs/evalpipe_$TAG.log 2>/dev/null; do sleep 60; done
for c in 010 025 050 075 100; do grep -q "ck_$c" $W/eval_${TAG}_ck$c/tabla_bpb.md || { echo "MISSING eval ck_$c"; exit 1; }; done
OV=$(python -c "import json;print(json.dumps(json.load(open('$RUN/receta.json')).get('cfg_override',{})))" 2>/dev/null || echo "{}")
OV=$(grep -o -E "ov=\{.*\} start" $W/logs/$TAG.log | head -1 | sed -e 's/^ov=//' -e 's/ start$//')
for c in 010 025 050 075 100; do
  for try in 1 2 3; do python /root/gf_hf_ck.py $RUN/ck_$c $REPO ck_$c $SEED && break; echo "retry ck_$c"; sleep 30; done || { echo "UPLOAD_FAIL ck_$c"; exit 1; }
done
python /root/gf_hf_readme2.py $RUN $REPO $TAG $NAME "$BASE" "$OV" $SEED | tee $W/logs/publish_$NAME.sha
E=$W/eval_${TAG}_all; rm -rf $E; mkdir -p $E; for c in 010 025 050 075 100; do ln -s $W/eval_${TAG}_ck$c/ck_$c $E/ck_$c; done
rm -rf /root/envios/$NAME; mkdir -p /root/envios
( cd $W/pg && python leaderboard/preparar_envio.py --nombre $NAME --run $RUN --eval $E --semana 2026-S53 --salida /root/envios/$NAME )
cp $RUN/receta.json /root/envios/$NAME/_receta.json; grep -m1 "^V2RUN" $W/logs/$TAG.log > /root/envios/$NAME/_v2run.txt
echo "=== PUBLISH_READY $NAME $(date -u +%T)"
