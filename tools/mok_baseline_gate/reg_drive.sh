#!/bin/bash
ROOT=/lustre/fsw/coreai_devtech_all/chenshuz/mixture-of-kittens
export PYTHONPATH=/lustre/fsw/coreai_devtech_all/chenshuz/pydeps:$PYTHONPATH
cd $ROOT
cp tools/mok_baseline_gate/mok_qwen_gate.py ./_reg.py
echo "=== A: FULL PATH REGRESSION (has_shared defaults to True) ==="
for P in bf16 mxfp8; do
  timeout --signal=KILL 300 python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
      _reg.py --precision $P 2>&1 | grep -E "RESULT|Error|Traceback" | head -6
  [ ${PIPESTATUS[0]} -eq 137 ] && echo "[$P] TIMEOUT"
  pkill -9 -f _reg.py 2>/dev/null; sleep 4
done
rm -f _reg.py
echo "=== B: UPSTREAM PYTEST e2e (bf16 + mxfp8 + recompute, all shapes/params) ==="
timeout --signal=KILL 2400 python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
    -m pytest -q -x tests/test_functional_e2e.py 2>&1 | tail -12
[ ${PIPESTATUS[0]} -eq 137 ] && echo "PYTEST e2e TIMEOUT"
pkill -9 -f pytest 2>/dev/null; sleep 4
echo "=== REG DONE ==="
