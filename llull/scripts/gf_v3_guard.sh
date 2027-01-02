#!/usr/bin/env bash
# Disk guard for the llull-v3 round: a run whose ck_075 is not below MAX75 cannot be published
# as v3, so its weights are freed once evaluated. If free disk drops below 5 GB, the run with the
# worst latest checkpoint is freed too. Usage: gf_v3_guard.sh MAX75 TAG...
MAX75=$1; MAX=$2; shift 2; W=/workspace; L=$W/logs/gf_queue.log; declare -A G
val() { grep "ck_$2" $W/eval_${1}_ck$2/tabla_bpb.md 2>/dev/null | awk -F"|" '{print $(NF-1)}' | tr -d " *" | tr , .; }
while :; do
  for t in "$@"; do
    [ -n "${G[$t]}" ] && continue
    v=$(val $t 075)
    if [ -n "$v" ] && awk -v a="$v" -v b="$MAX75" 'BEGIN{exit !(a>=b)}'; then
      G[$t]=1; echo "$(date -u +%T) v3-guard: $t ck_075=$v >= $MAX75, not a v3 candidate, freeing weights" >> $L
      nohup bash /root/gf_disk_guard.sh $t > /dev/null 2>&1 &
      continue
    fi
    v=$(val $t 100)
    if [ -n "$v" ] && awk -v a="$v" -v b="$MAX" 'BEGIN{exit !(a>b)}'; then
      G[$t]=1; echo "$(date -u +%T) v3-guard: $t ck_100=$v > $MAX, not a v3 candidate, freeing weights" >> $L
      nohup bash /root/gf_disk_guard.sh $t > /dev/null 2>&1 &
    fi
  done
  free=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 5 ]; then
    worst=""; wv=0
    for t in "$@"; do
      [ -n "${G[$t]}" ] && continue
      for c in 075 050 025 010; do v=$(val $t $c); [ -n "$v" ] && break; done
      [ -n "$v" ] && awk -v a="$v" -v b="$wv" 'BEGIN{exit !(a>b)}' && { worst=$t; wv=$v; }
    done
    if [ -n "$worst" ]; then G[$worst]=1; echo "$(date -u +%T) v3-guard: disk ${free}G, freeing worst run $worst ($wv)" >> $L; nohup bash /root/gf_disk_guard.sh $worst > /dev/null 2>&1 & fi
  fi
  sleep 120
done
