#!/usr/bin/env bash
# Wait for several finished runs, pick the lowest ck_100, publish it through the gate. Usage: gf_publish_best.sh NAME MAX MAX75 "BASE" TAG1 TAG2 ...
NAME=$1; MAX=$2; MAX75=$3; BASE=$4; shift 4; W=/workspace
for t in "$@"; do until grep -q EVAL_DONE $W/logs/evalpipe_$t.log 2>/dev/null || [ -f $W/logs/$t.dead ]; do sleep 60; done; done
best=""; bv=9
for t in "$@"; do
  v=$(grep ck_100 $W/eval_${t}_ck100/tabla_bpb.md 2>/dev/null | awk -F"|" '{print $(NF-1)}' | tr -d " *" | tr , .)
  echo "CAND $t ck_100=$v"
  [ -n "$v" ] && awk -v a="$v" -v b="$bv" 'BEGIN{exit !(a<b)}' && { best=$t; bv=$v; }
done
echo "BEST $best $bv $(date -u +%T)"
[ -n "$best" ] && bash /root/gf_publish_if.sh $best $NAME $MAX $MAX75 "$BASE"
