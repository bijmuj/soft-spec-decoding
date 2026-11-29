#!/bin/bash
# After run_queue_28nov.sh: probe whether the 1.01B stage-2 network (d2048 x 20) trains on 12 GB, then run it on 6M positions.
cd "$(dirname "$0")"
P=.venv/Scripts/python.exe
L=logs
until grep -q "queue done" $L/queue_28nov.log 2>/dev/null; do sleep 300; done
echo "1b queue start $(date)"
# plan length sweep with the large long-context predictor (256 tokens c16 already runs in the main queue)
for ck in plan_pw_G8c16s0.25 plan_pw_G64c16s0.25 plan_pw_G32c64s0.05; do
  $P plan_bigpred.py --ckpt $ck --loss mse > $L/bigpred_${ck}_mse.log 2>&1
done
S="--ae gist_hf_z2048 --raw --mode det --d 2048 --depth 20 --train_cache cache_pb,cache_pb2,cache_pb3 --steps 20000"
best=""
for cfg in "--opt adam8 --gc" "--opt adafactor --gc" "--opt adam8 --bf16w --gc"; do
  n=$(echo $cfg | tr -d ' -')
  $P stage2.py $S $cfg --max_steps_run 40 > $L/probe_1b_$n.log 2>&1
  grep "probe ok" $L/probe_1b_$n.log && [ -z "$best" ] && best="$cfg"
done
echo "chosen: $best"
[ -n "$best" ] && $P stage2.py $S $best > $L/s2_data6m_d2048.log 2>&1
echo "1b queue done $(date)"
