#!/usr/bin/env bash
# Releases GPU claims of runs whose training and eval are finished (old run scripts hang in `wait` on the tee process substitution).
while :; do
  for c in /root/gf_claim_*; do
    [ -f "$c" ] || continue; g=${c##*_}
    tag=$(grep -l "^V2RUN .* gpu=$g " /workspace/logs/*.log 2>/dev/null | xargs -r ls -t | head -1 | xargs -r basename | sed 's/\.log$//')
    [ -n "$tag" ] || continue
    if grep -q "V2_TRAIN_END" /workspace/logs/$tag.log && { grep -q EVAL_DONE /workspace/logs/evalpipe_$tag.log 2>/dev/null || grep -q "stop: run died" /workspace/logs/evalpipe_$tag.log 2>/dev/null; }; then
      rm -f $c; echo "$(date -u +%T) reaper released gpu $g (finished $tag)" >> /workspace/logs/gf_full_daemon.log
    fi
  done
  sleep 60
done
