#!/bin/bash
# Per-case watchdogged driver. One torchrun per case so a hang cannot mask later cases.
cd /lustre/fsw/coreai_devtech_all/chenshuz/mixture-of-kittens/.baseline
for CASE in upstream_min_default upstream_min_mult1.5 diag_qwen_k1_mult1.5 diag_qwen_k1_default qwen_real_smallbatch qwen_real_default qwen_real_mult1.5; do
  echo "==================== CASE $CASE ===================="
  timeout --signal=KILL 180 python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
      mok_probe.py --case "$CASE" 2>&1 | grep -E "^\[|Error|error|Traceback|RESULT|assert" | head -20
  rc=${PIPESTATUS[0]}
  if [ $rc -eq 137 ]; then echo "[$CASE] RESULT TIMEOUT/HANG (killed after 180s)"; fi
  pkill -9 -f mok_probe.py 2>/dev/null
  sleep 5
done
echo "==================== DRIVER DONE ===================="
