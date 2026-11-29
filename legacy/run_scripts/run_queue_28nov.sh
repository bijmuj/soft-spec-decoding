#!/bin/bash
# Local queue, 28 Nov. Waits for the 6M-data and token-loss stage-2 runs, then runs the rest in order.
cd "$(dirname "$0")"
P=.venv/Scripts/python.exe
L=logs
while true; do
  if grep -q "lat0_d1024x12_s20000 done" $L/s2_data6m_lat0.log 2>/dev/null; then break; fi
  if grep -q "Traceback" $L/s2_data6m.log $L/s2_data6m_lat0.log 2>/dev/null; then break; fi
  sleep 120
done
echo "queue start $(date)"

$P plan_bigpred.py --ckpt plan_pw_G32c16s0.25 --loss mse --smoke > $L/bigpred_smoke.log 2>&1
if grep -q "done" $L/bigpred_smoke.log; then
  $P plan_bigpred.py --ckpt plan_pw_G32c16s0.25 --loss mse > $L/bigpred_G32_mse.log 2>&1
  $P plan_bigpred.py --ckpt plan_pw_G32c16s0.25 --loss tok > $L/bigpred_G32_tok.log 2>&1
fi

S2="--ae gist_hf_z2048 --raw"
$P stage2.py $S2 --mode flow --ctx_pos 56 --train_cache cache_pb --d 1024 --depth 12 --steps 10000 --B 128 \
  --dec_w 0 --init stage2_gister_v2 --t_shift 3 --nfe 2 --bestk 4,8,16 > $L/s2_ctx56_b128.log 2>&1

$P stage2.py $S2 --mode det --d 1280 --depth 14 --steps 20000 --train_cache cache_pb,cache_pb2,cache_pb3 > $L/s2_data6m_d1280.log 2>&1

# second seed of v2: same tag as v2, so keep the originals and rename the new outputs
V=stage2_gist_hf_z2048_det_raw_cache_pb_d1024x12_s20000
cp results/$V.json results/$V.orig.json
[ -f ckpt/$V.pt ] && cp ckpt/$V.pt ckpt/$V.orig.pt
$P stage2.py $S2 --mode det --d 1024 --depth 12 --steps 20000 --train_cache cache_pb > $L/s2_v2_seed2.log 2>&1
mv results/$V.json results/${V}_seed2.json; mv results/$V.orig.json results/$V.json
[ -f ckpt/$V.orig.pt ] && { mv ckpt/$V.pt ckpt/${V}_seed2.pt; mv ckpt/$V.orig.pt ckpt/$V.pt; }

$P stage2.py $S2 --mode det --d 1536 --depth 16 --steps 20000 --train_cache cache_pb,cache_pb2,cache_pb3 > $L/s2_data6m_d1536.log 2>&1
echo "queue done $(date)"
