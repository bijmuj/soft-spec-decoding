#!/bin/bash
# Full-span gist queue (28 Nov). Every comparison is matched: same batch (128), steps, data and dev rounds.
# Phase 1: the whole pipeline at 256 tokens on 2M positions, against a no-gist control trained the same way.
# Phase 2: gist length and size at 10k steps. Phase 3: 3x data and 3x steps. Phase 4: stage-2 scaling.
cd "$(dirname "$0")"
P=".venv/Scripts/python.exe plan_full.py"
L=logs
until grep -q "lat0_d1024x12_s20000 done" $L/s2_data6m_lat0.log 2>/dev/null || grep -q "Traceback" $L/s2_data6m.log $L/s2_data6m_lat0.log 2>/dev/null; do sleep 120; done
echo "phase 1 $(date)"
$P --stage ae --G 32 --c 16 --sigma 0.25 > $L/pf_G32c16.log 2>&1
$P --stage ae --G 32 --c 0 > $L/pf_G32c0.log 2>&1
$P --stage flow --ae planfull_ae_G32c16s0.25 --pmode det > $L/pf_det_G32c16.log 2>&1
$P --stage ft --pred planfull_det_G32c16s0.25_C56_p1024x12 --dec_ctx --e2e --mix_oracle 0.25 > $L/pf_ft_G32c16.log 2>&1
$P --stage ft --ae planfull_ae_G32c0 --dec_ctx > $L/pf_ft_G32c0.log 2>&1
$P --stage tta --model planfull_ft_G32c16s0.25_detpred_e2e_mix0.25_dctx56 > $L/pf_tta_G32c16.log 2>&1
$P --stage tta --model planfull_ft_G32c0_nopred_dctx56 > $L/pf_tta_G32c0.log 2>&1
$P --stage flow --ae planfull_ae_G32c16s0.25 > $L/pf_flow_G32c16.log 2>&1
echo "phase 2 $(date)"
$P --stage ae --G 64 --c 16 --sigma 0.25 > $L/pf_G64c16.log 2>&1
$P --stage ae --G 64 --c 0 > $L/pf_G64c0.log 2>&1
$P --stage ae --G 32 --c 64 --sigma 0.05 > $L/pf_G32c64.log 2>&1
$P --stage ae --G 64 --c 64 --sigma 0.05 > $L/pf_G64c64.log 2>&1
echo "phase 3 $(date)"
D6="--train_cache cache_pb,cache_pb2,cache_pb3"
for g in 32 64; do
  $P --stage ae --G $g --c 64 --sigma 0.05 $D6 --steps 30000 > $L/pf_G${g}c64_6m.log 2>&1
  $P --stage ae --G $g --c 0 $D6 --steps 30000 > $L/pf_G${g}c0_6m.log 2>&1
  A=G${g}c64s0.05_cache_pb+cache_pb2+cache_pb3_st30000
  $P --stage flow --ae planfull_ae_$A --pmode det $D6 --steps 20000 > $L/pf_det_${A}.log 2>&1
  $P --stage ft --pred planfull_det_${A}_C56_p1024x12_cache_pb+cache_pb2+cache_pb3_st20000 --dec_ctx --e2e --mix_oracle 0.25 $D6 > $L/pf_ft_${A}.log 2>&1
  $P --stage ft --ae planfull_ae_G${g}c0_cache_pb+cache_pb2+cache_pb3_st30000 --dec_ctx $D6 > $L/pf_ft_G${g}c0_6m.log 2>&1
done
echo "phase 4 $(date)"
S2=".venv/Scripts/python.exe stage2.py --ae gist_hf_z2048 --raw"
$S2 --mode flow --ctx_pos 56 --train_cache cache_pb --d 1024 --depth 12 --steps 10000 --B 128 \
  --dec_w 0 --init stage2_gister_v2 --t_shift 3 --nfe 2 --bestk 4,8,16 > $L/s2_ctx56_b128.log 2>&1
$S2 --mode det --d 1280 --depth 14 --steps 20000 --train_cache cache_pb,cache_pb2,cache_pb3 > $L/s2_data6m_d1280.log 2>&1
echo "queue done $(date)"
