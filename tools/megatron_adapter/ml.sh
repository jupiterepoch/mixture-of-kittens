#!/bin/bash
MCORE=/lustre/fsw/coreai_devtech_all/chenshuz/Megatron-Bridge/3rdparty/Megatron-LM
export PYTHONPATH=$MCORE:/lustre/fsw/coreai_devtech_all/chenshuz/mixture-of-kittens:/lustre/fsw/coreai_devtech_all/chenshuz/pydeps:$PYTHONPATH
cd /lustre/fsw/coreai_devtech_all/chenshuz/mixture-of-kittens/tools/megatron_adapter
echo "=== import + config smoke ==="
python3 -c "
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.moe import mok_backend
print('mok_backend imported; HAVE_MOK =', mok_backend.HAVE_MOK)
print('config field present:', 'moe_megakernel_backend' in TransformerConfig.__dataclass_fields__)
try:
    mok_backend.check_compatibility(type('C',(),{'tensor_model_parallel_size':2,'moe_ffn_hidden_size':512,'hidden_size':2048,'gated_linear_unit':True,'num_moe_experts':256})(), 32, 512)
except ValueError as e:
    print('guard works ->', str(e).splitlines()[0], '|', str(e).splitlines()[1].strip())
" 2>&1 | tail -6
echo "=== MoELayer A/B (mok vs alltoall) ==="
timeout --signal=KILL 600 python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
    moe_layer_test.py 2>&1 | grep -E "^\s+built|^\s+[a-z]|RESULT|Error|Traceback|line [0-9]+, in|^[A-Za-z]*Error" | head -30
[ ${PIPESTATUS[0]} -eq 137 ] && echo "TIMEOUT"
pkill -9 -f moe_layer_test 2>/dev/null
echo "=== MOE LAYER DONE ==="
