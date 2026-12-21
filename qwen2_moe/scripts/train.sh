#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
optimizer="${1:?Use a train_*.sh entry point in qwen2_moe}"
shift
: "${MASTER_ADDR:?Set MASTER_ADDR to the address of node 0}"
: "${NODE_RANK:?Set NODE_RANK to a unique number from 0 to 7}"
: "${DATA_PREFIX:?Set DATA_PREFIX to the C4 shard prefix}"
: "${TOKENIZER_PATH:?Set TOKENIZER_PATH to the Qwen2 tokenizer directory}"
: "${RUN_ID:?Use the same RUN_ID on all eight nodes}"
if [[ ! "$NODE_RANK" =~ ^[0-7]$ ]]; then
    echo "NODE_RANK must be in 0..7" >&2
    exit 2
fi
if [[ ! -d "$TOKENIZER_PATH" ]]; then
    echo "Missing tokenizer directory: $TOKENIZER_PATH" >&2
    exit 2
fi

shards=()
for ((i=0; i<494; i++)); do
    printf -v shard '%s.%05d-of-01024_text_document' "$DATA_PREFIX" "$i"
    if [[ ! -r "$shard.idx" || ! -r "$shard.bin" ]]; then
        echo "Expected both $shard.idx and $shard.bin" >&2
        exit 2
    fi
    shards+=("$shard")
done

source "$ROOT/configs/qwen2_moe.sh"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-300}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-512}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NPU_ASD_ENABLE=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export PTCACHE_DISABLE=1
export ASCEND_GLOBAL_LOG_LEVEL="${ASCEND_GLOBAL_LOG_LEVEL:-3}"

ENV_DIR="${ENV_DIR:-/tmp/qwen2-moe-$UID/py310}"
if [[ ! -f "$ENV_DIR/.unpacked" ]]; then
    mkdir -p "$ENV_DIR"
    tar -xzf "$ROOT/py310.tar.gz" -C "$ENV_DIR"
    "$ENV_DIR/bin/python" "$ENV_DIR/bin/conda-unpack"
    touch "$ENV_DIR/.unpacked"
fi
export PATH="$ENV_DIR/bin:$PATH"
export PYTHONPATH="$ROOT/MindSpeed-LLM:$ROOT/MindSpeed${PYTHONPATH:+:$PYTHONPATH}"

run_dir="${OUTPUT_DIR:-$ROOT/runs}/$optimizer/$RUN_ID"
mkdir -p "$run_dir/checkpoints"
"$ENV_DIR/bin/python" -m torch.distributed.run \
    --nnodes 8 --nproc_per_node 8 --node_rank "$NODE_RANK" \
    --master_addr "$MASTER_ADDR" --master_port "${MASTER_PORT:-29503}" \
    "$ROOT/MindSpeed-LLM/pretrain_gpt.py" \
    "${MODEL_ARGS[@]}" "${PARALLEL_ARGS[@]}" "${TRAIN_ARGS[@]}" \
    --optimizer "$optimizer" "$@" --data-path "${shards[@]}" \
    --save "$run_dir/checkpoints" 2>&1 | tee "$run_dir/node$NODE_RANK.log"
