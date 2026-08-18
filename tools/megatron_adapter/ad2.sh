#!/bin/bash
ROOT=/lustre/fsw/coreai_devtech_all/chenshuz/mixture-of-kittens
cd $ROOT
cp tools/megatron_adapter/adapter_test.py ./_adapter_test.py
cp tools/megatron_adapter/mok_backend.py ./mok_backend.py
export PYTHONPATH=/lustre/fsw/coreai_devtech_all/chenshuz/pydeps:$PYTHONPATH
for ARGS in "--precision bf16" "--precision mxfp8" "--precision bf16 --recompute" "--precision mxfp8 --recompute"; do
  echo "=== ADAPTER $ARGS ==="
  timeout --signal=KILL 300 python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
      _adapter_test.py $ARGS 2>&1 | grep -E "^\s+[a-z_]|RESULT|Error|Traceback|line [0-9]+, in" | head -14
  [ ${PIPESTATUS[0]} -eq 137 ] && echo "TIMEOUT"
  pkill -9 -f _adapter_test 2>/dev/null; sleep 4
done
rm -f $ROOT/_adapter_test.py $ROOT/mok_backend.py
echo "=== ADAPTER DONE ==="
