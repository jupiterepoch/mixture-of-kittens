#!/bin/bash
ROOT=/lustre/fsw/coreai_devtech_all/chenshuz/mixture-of-kittens
cd $ROOT
cp tools/mok_baseline_gate/routed_gate_test.py ./routed_gate_test.py
echo "=== arch ==="; cuobjdump --list-elf mok/_C*.so | head -1
echo "=== A: full path regression (has_shared=True default must be unchanged) ==="
timeout --signal=KILL 300 python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
    tools/mok_baseline_gate/mok_qwen_gate.py --precision bf16 2>&1 | grep -E "^\[|RESULT|Error|Traceback" | head -8
[ ${PIPESTATUS[0]} -eq 137 ] && echo "A TIMEOUT"
pkill -9 -f mok_qwen_gate 2>/dev/null; sleep 4
for P in bf16 mxfp8; do
  echo "=== ROUTED-ONLY $P ==="
  timeout --signal=KILL 300 python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
      routed_gate_test.py --precision $P 2>&1 | grep -E "^\[|RESULT|Error|Traceback" | head -12
  [ ${PIPESTATUS[0]} -eq 137 ] && echo "[routed/$P] TIMEOUT/HANG"
  pkill -9 -f routed_gate_test 2>/dev/null; sleep 4
  echo "=== ROUTED-ONLY $P + RECOMPUTE ==="
  timeout --signal=KILL 300 python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
      routed_gate_test.py --precision $P --recompute 2>&1 | grep -E "^\[|RESULT|Error|Traceback" | head -12
  [ ${PIPESTATUS[0]} -eq 137 ] && echo "[routed/$P/recompute] TIMEOUT/HANG"
  pkill -9 -f routed_gate_test 2>/dev/null; sleep 4
done
rm -f $ROOT/routed_gate_test.py
echo "=== ROUTED GATE DONE ==="
