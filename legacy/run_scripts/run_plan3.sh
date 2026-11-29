#!/bin/bash
# Plan length at a fixed per-block budget (16 numbers, channel noise 0.25, unit-power plan): 256, 512, 64 tokens,
# then the no-plan control and a high-capacity 256-token plan. 10k steps + 2k predictor/flow tail each.
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
for a in "--G 32 --c 16 --sigma 0.25" "--G 64 --c 16 --sigma 0.25" "--G 8 --c 16 --sigma 0.25" "--c 0" "--G 32 --c 64 --sigma 0.05"; do
  echo "=== start $a $(date +%H:%M)"
  $PY plan_gist.py $a || { echo "=== retry $a at B 64"; $PY plan_gist.py $a --B 64; }
done
echo "=== plan queue 3 done $(date +%H:%M)"
