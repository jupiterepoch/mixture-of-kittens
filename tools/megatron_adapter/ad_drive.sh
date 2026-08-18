#!/bin/bash
cd /lustre/fsw/coreai_devtech_all/chenshuz/mixture-of-kittens/tools/megatron_adapter
export PYTHONPATH=/lustre/fsw/coreai_devtech_all/chenshuz/mixture-of-kittens:/lustre/fsw/coreai_devtech_all/chenshuz/pydeps:$PYTHONPATH
for P in bf16 mxfp8; do
  echo "=== ADAPTER $P ==="
  timeout --signal=KILL 300 python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
      adapter_test.py --precision $P 2>&1 | grep -E "^\s+d_|^\s+output|RESULT|Error|Traceback|line [0-9]+, in" | head -20
  [ ${PIPESTATUS[0]} -eq 137 ] && echo "[adapter/$P] TIMEOUT"
  pkill -9 -f adapter_test 2>/dev/null; sleep 4
done
echo "=== ADAPTER bf16 + RECOMPUTE ==="
timeout --signal=KILL 300 python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
    adapter_test.py --precision bf16 --recompute 2>&1 | grep -E "RESULT|Error|Traceback" | head -10
pkill -9 -f adapter_test 2>/dev/null
echo "=== ADAPTER DONE ==="
