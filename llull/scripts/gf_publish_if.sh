#!/usr/bin/env bash
# Publish TAG as NAME only if its ck_100 weighted BPB <= MAX (and ck_075 <= MAX75). Usage: gf_publish_if.sh TAG NAME MAX MAX75 "BASE"
TAG=$1; NAME=$2; MAX=$3; MAX75=$4; BASE=$5; W=/workspace
until grep -q EVAL_DONE $W/logs/evalpipe_$TAG.log 2>/dev/null; do sleep 60; done
b100=$(grep ck_100 $W/eval_${TAG}_ck100/tabla_bpb.md | awk -F"|" '{print $(NF-1)}' | tr -d " *" | tr , .)
b075=$(grep ck_075 $W/eval_${TAG}_ck075/tabla_bpb.md | awk -F"|" '{print $(NF-1)}' | tr -d " *" | tr , .)
echo "GATE $TAG ck_075=$b075 (max $MAX75) ck_100=$b100 (max $MAX) $(date -u +%T)"
if awk -v a="$b100" -v m="$MAX" -v b="$b075" -v n="$MAX75" 'BEGIN{exit !(a+0>0 && a<=m && b<=n)}'; then
  echo "GATE PASS -> publishing $NAME"; bash /root/gf_publish.sh $TAG $NAME "$BASE"
else echo "GATE FAIL -> not publishing"; fi
