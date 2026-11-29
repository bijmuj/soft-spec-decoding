#!/bin/bash
# After queue 4: progressive drafting (offsets uniform over the plan's blocks) and gist-to-next-gist prediction
# (predictor and flow also read the plan of the previous 256 verified tokens), separately and together.
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
until grep -q "queue 4 done" logs/run_plan4.log 2>/dev/null; do sleep 60; done
B="--G 32 --c 16 --sigma 0.25"
for a in "$B --oblock" "$B --phist" "$B --oblock --phist"; do
  echo "=== start $a $(date +%H:%M)"
  $PY plan_gist.py $a
done
echo "=== queue 5 done $(date +%H:%M)"
