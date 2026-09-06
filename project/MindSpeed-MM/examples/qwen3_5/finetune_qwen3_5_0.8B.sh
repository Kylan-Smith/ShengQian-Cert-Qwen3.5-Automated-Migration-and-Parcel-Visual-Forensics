#!/usr/bin/env bash
set -euo pipefail

CANN_ENV=${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}
CONFIG_PATH=${1:-examples/qwen3_5/qwen3_5_0.8B_config.yaml}

if [[ ! -f "$CANN_ENV" ]]; then
    echo "CANN environment script not found: $CANN_ENV" >&2
    exit 2
fi

source "$CANN_ENV"
export NON_MEGATRON=true
export MULTI_STREAM_MEMORY_REUSE=2
export TASK_QUEUE_ENABLE=2
export ASCEND_LAUNCH_BLOCKING=0
export ACLNN_CACHE_LIMIT=100000
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

NPUS_PER_NODE=${NPUS_PER_NODE:-1}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-6000}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}

distributed_args=(
    --nproc_per_node "$NPUS_PER_NODE"
    --nnodes "$NNODES"
    --node_rank "$NODE_RANK"
    --master_addr "$MASTER_ADDR"
    --master_port "$MASTER_PORT"
)

log_path="logs/qwen3_5_0.8B_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs
torchrun "${distributed_args[@]}" mindspeed_mm/fsdp/train/trainer.py \
    "$CONFIG_PATH" \
    2>&1 | tee "$log_path"

python3 tools/migration_demo/log_parser.py "$log_path" \
    --json "${log_path%.log}_report.json" \
    --markdown "${log_path%.log}_report.md"
