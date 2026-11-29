#!/bin/bash
# Paragraph plan sweep: information budget of a 64-token plan (8 blocks x c numbers, channel sigma 0.5),
# a no-plan control, and a plan pulled towards what the predictor can predict.
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
for a in "--c 4" "--c 0" "--c 16" "--c 1" "--c 4 --e_pred 1" "--c 2" "--c 8"; do
  echo "=== start $a $(date +%H:%M)"
  $PY plan_gist.py $a
done
echo "=== plan queue done $(date +%H:%M)"
