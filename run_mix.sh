#!/usr/bin/env bash
# Learned routing over specialized DFlash drafters. NOT queued yet: start it only after the other experiments are done.
# Waits for the shared GPU, smoke-tests every step, then 7 LoRA trainings (3 specialists, generic control, 3 random
# splits), router data on the router split, router fitting, eval. About 3.5 h of GPU. No push here.
cd "$(dirname "$0")"
P=./.venv/Scripts/python
V="math code chat generic rand0 rand1 rand2"
echo "=== mix queued $(date +%H:%M), waiting for publish marker"
until grep -q "=== publish done" logs/publish.log 2>/dev/null; do sleep 120; done
# process names are not readable under WDDM, so wait (up to 30 min) for GPU memory to drop to desktop level
for i in $(seq 30); do
  m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  [ -n "$m" ] && [ "$m" -lt 4000 ] && break
  sleep 60
done
echo "=== GPU free $(date +%H:%M)"
step() {  # name, log, command...
  local name=$1 log=$2; shift 2
  "$@" > "$log" 2>&1 || { echo "$name FAILED"; tail -8 "$log"; exit 1; }
}
for v in $V; do step "SMOKE TRAIN $v" logs/mix_smoke_$v.log $P mix_drafters.py train --variant $v --smoke; done
step "SMOKE ROUTER DATA" logs/mix_smoke_rdata.log $P mix_drafters.py router_data --smoke
step "SMOKE ROUTER TRAIN" logs/mix_smoke_rtrain.log $P mix_drafters.py router_train --smoke
step "SMOKE EVAL" logs/mix_smoke_eval.log $P mix_drafters.py eval --smoke
grep -E "^math|^gates" logs/mix_smoke_eval.log
for v in $V; do
  echo "=== train $v $(date +%H:%M)"
  step "TRAIN $v" logs/mix_train_$v.log $P mix_drafters.py train --variant $v
  grep -E "^step" logs/mix_train_$v.log | tail -1
done
echo "=== router data $(date +%H:%M)"
step "ROUTER DATA" logs/mix_rdata.log $P mix_drafters.py router_data
step "ROUTER TRAIN" logs/mix_rtrain.log $P mix_drafters.py router_train
grep -E "^spec|^rand" logs/mix_rtrain.log
echo "=== eval $(date +%H:%M)"
step "EVAL" logs/mix_eval.log $P mix_drafters.py eval
grep -E "^math|^code|^chat|^gates" logs/mix_eval.log
echo "=== mix done $(date +%H:%M)"
