#!/bin/bash
cd /lustre/fsw/coreai_devtech_all/chenshuz/mixture-of-kittens/.baseline
for P in bf16 mxfp8; do
  echo "==================== QWEN GATE $P ===================="
  timeout --signal=KILL 300 python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
      mok_qwen_gate.py --precision "$P" 2>&1 | grep -E "^\[|RESULT|Error|Traceback|assert|passed|failed" | head -30
  rc=${PIPESTATUS[0]}
  [ $rc -eq 137 ] && echo "[$P] RESULT TIMEOUT/HANG"
  pkill -9 -f mok_qwen_gate.py 2>/dev/null
  sleep 5
done
echo "==================== GATE DONE ===================="
