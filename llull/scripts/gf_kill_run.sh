#!/usr/bin/env bash
# Early-stop one full run (frees its GPU for the daemon): kill its trainer by PID; run script marks .dead, eval exits, claim is released.
TAG=$1; P=$(pgrep -f "[t]rain_(gen27|w7).py --preset [a-z0-9_]+ --out /workspace/runs/$TAG ")
[ -n "$P" ] && kill $P && echo "$(date -u +%T) EARLY-STOP $TAG pid=$P reason=${2:-}" >> /workspace/logs/gf_queue.log && echo killed $P
sleep 30; rm -rf /workspace/runs/$TAG/ck_*/model.safetensors
