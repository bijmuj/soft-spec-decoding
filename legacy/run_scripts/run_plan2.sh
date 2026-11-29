#!/bin/bash
# Longer plans: 256 and 512 tokens (32 and 64 blocks of 8). Starts when the 64-token run in run_plan.log ends.
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
until grep -q "plan G8c4s0.5 done" logs/run_plan.log 2>/dev/null; do sleep 30; done
for a in "--G 32 --c 4" "--G 64 --c 4" "--c 0" "--G 32 --c 16" "--G 32 --c 1" "--G 32 --c 4 --e_pred 1"; do
  echo "=== start $a $(date +%H:%M)"
  $PY plan_gist.py $a || { echo "=== retry $a at B 64"; $PY plan_gist.py $a --B 64; }
done
echo "=== plan queue 2 done $(date +%H:%M)"
