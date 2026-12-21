#!/bin/bash
set -euo pipefail

: "${NODE_RANK:?Need NODE_RANK (0..7)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
SHARE_ROOT="${SHARE_ROOT:-$(dirname "${WORKSPACE_ROOT}")}"
MINDSPEED_ROOT="${MINDSPEED_ROOT:-${SHARE_ROOT}/MindSpeed}"
PRETRAIN_PY="${WORKSPACE_ROOT}/pretrain_gpt.py"

LOG_DIR="${LOG_DIR:-${WORKSPACE_ROOT}/logs}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_qwen3_30b_a3b_rank${NODE_RANK}.log"
exec > >(tee "${LOG_FILE}") 2>&1

echo "[rank ${NODE_RANK}] Starting qwen3-30b-a3b multinode pretrain ..."

if [ ! -f "${PRETRAIN_PY}" ]; then
  echo "Error: pretrain entry not found at ${PRETRAIN_PY}" >&2
  exit 1
fi

# Reuse the packed py310 environment if it already exists on the node.
ENV_DIR="${ENV_DIR:-/tmp/py310}"
PY_BIN="${ENV_DIR}/bin/python"
ENV_TAR="${ENV_TAR:-/home/liuyx/Share/envs/py310.tar.gz}"

if [ ! -x "${PY_BIN}" ]; then
  if [ ! -f "${ENV_TAR}" ]; then
    echo "Error: missing python env at ${ENV_DIR} and conda-pack tar at ${ENV_TAR}" >&2
    exit 1
  fi

  echo "[rank ${NODE_RANK}] Unpacking env to ${ENV_DIR} ..."
  rm -rf "${ENV_DIR}"
  mkdir -p "${ENV_DIR}"
  tar -xzf "${ENV_TAR}" -C "${ENV_DIR}"
  "${ENV_DIR}/bin/conda-unpack"
fi

set +u
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
elif [ -f /usr/local/Ascend/cann/set_env.sh ]; then
  source /usr/local/Ascend/cann/set_env.sh
else
  echo "Error: cannot find CANN set_env.sh under /usr/local/Ascend" >&2
  exit 1
fi

if [ ! -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then
  echo "Error: cannot find NNAL ATB env script at /usr/local/Ascend/nnal/atb/set_env.sh" >&2
  exit 1
fi
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u

export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONPATH="${WORKSPACE_ROOT}:${MINDSPEED_ROOT}:${PYTHONPATH:-}"

export HCCL_CONNECT_TIMEOUT=1800
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export NPU_ASD_ENABLE=0

NPUS_PER_NODE=8
NNODES="${NNODES:-8}"
MASTER_ADDR="${MASTER_ADDR:-10.42.27.198}"
MASTER_PORT="${MASTER_PORT:-6000}"

TP=1
PP=4
EP=8
CP=1

MBS=8
GBS=4096
SEQ_LENGTH=4096
TRAIN_ITERS=5000
CP_TYPE='ulysses_cp_algo'
ROUTER_BALANCING_TYPE='aux_loss'

CKPT_LOAD_DIR="${CKPT_LOAD_DIR:-}"
CKPT_SAVE_DIR="${CKPT_SAVE_DIR:-${SHARE_ROOT}/sqk_output/checkpoints/qwen3_30b_a3b_tp${TP}_pp${PP}_ep${EP}_cp${CP}}"
DATA_PREFIX="${DATA_PREFIX:-${DATA_ROOT:-${SHARE_ROOT}/datasets/ma_data}/c4-train/c4-train}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${SHARE_ROOT}/model_weights/Qwen3-30B-A3B}"

mkdir -p "${CKPT_SAVE_DIR}"

if [ ! -d "${TOKENIZER_PATH}" ]; then
  echo "Error: tokenizer path not found at ${TOKENIZER_PATH}" >&2
  exit 1
fi

# DATA_PATH=$(printf "${DATA_PREFIX}.%05d-of-01024_text_document " $(seq 0 200))
DATA_PATHS=()
for i in $(seq 0 979); do
  prefix=$(printf "%s.%05d-of-01024_text_document" "${DATA_PREFIX}" "${i}")
  if [ ! -f "${prefix}.idx" ] || [ ! -f "${prefix}.bin" ]; then
    echo "Error: missing dataset shard: ${prefix}.idx or ${prefix}.bin" >&2
    exit 1
  fi
  DATA_PATHS+=("${prefix}")
done

echo "[rank ${NODE_RANK}] dataset shards: ${#DATA_PATHS[@]} (0..200)"

DISTRIBUTED_ARGS=(
  --nproc_per_node "${NPUS_PER_NODE}"
  --nnodes "${NNODES}"
  --node_rank "${NODE_RANK}"
  --master_addr "${MASTER_ADDR}"
  --master_port "${MASTER_PORT}"
)

MOE_ARGS=(
  --num-experts 128
  --moe-router-topk 8
  --moe-router-load-balancing-type "${ROUTER_BALANCING_TYPE}"
  --moe-ffn-hidden-size 768
  --moe-grouped-gemm
  --moe-permutation-async-comm
  --moe-token-dispatcher-type alltoall_seq
  --moe-aux-loss-coeff 0.001
  # --moe-alltoall-overlap-comm #MoE 通信优化
  # --moe-permute-fusion #减少 dispatch / combine 阶段的数据重排开销
)

OPTIMIZE_ARGS=(
  --use-flash-attn
  --use-fused-rotary-pos-emb
  --sequence-parallel
  --use-rotary-position-embeddings
  --use-fused-swiglu
  --use-fused-rmsnorm
  --no-masked-softmax-fusion
  --use-distributed-optimizer
  --gemm-gradient-accumulation-fusion
  --recompute-method uniform
  --recompute-granularity full
  --recompute-num-layers 1
  # --overlap-grad-reduce #打开distributed optimizer 的 overlap
  # --overlap-param-gather
  # --recompute-granularity selective
  # --reuse-fp32-param
)

TRAIN_ARGS=(
  --micro-batch-size "${MBS}"
  --global-batch-size "${GBS}"
  --lr 3e-4
  --lr-decay-style WSD
  --lr-wsd-decay-iters 1000
  --min-lr 1.25e-7
  --weight-decay 1e-1
  --lr-warmup-fraction 0.01
  --attention-dropout 0.0
  --init-method-std 0.01
  --hidden-dropout 0.0
  --clip-grad 1.0
  --adam-beta1 0.9
  --adam-beta2 0.95
  --initial-loss-scale 4096
  --seed 42
  --bf16
  --train-iters "${TRAIN_ITERS}"
  --seq-length "${SEQ_LENGTH}"
  --no-shared-storage
)

MODEL_PARALLEL_ARGS=(
  --tensor-model-parallel-size "${TP}"
  --pipeline-model-parallel-size "${PP}"
  --expert-model-parallel-size "${EP}"
  --context-parallel-size "${CP}"
  --context-parallel-algo "${CP_TYPE}"
)

GPT_ARGS=(
  --use-mcore-models
  --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec
  --kv-channels 128
  --qk-layernorm
  --norm-topk-prob
  --tokenizer-name-or-path "${TOKENIZER_PATH}"
  --max-position-embeddings "${SEQ_LENGTH}"
  --num-layers 48
  --hidden-size 2048
  --ffn-hidden-size 6144
  --num-attention-heads 32
  --tokenizer-type PretrainedFromHF
  --make-vocab-size-divisible-by 1
  --padded-vocab-size 151936
  --rotary-base 1000000
  --untie-embeddings-and-output-weights
  --disable-bias-linear
  --position-embedding-type rope
  --normalization RMSNorm
  --swiglu
  --attention-softmax-in-fp32
  --no-gradient-accumulation-fusion
  --group-query-attention
  --num-query-groups 4
)

# DATA_ARGS=(
#   --data-path "${DATA_PATH}"
#   --split 100,0,0
# )

DATA_ARGS=(
  --data-path
  "${DATA_PATHS[@]}"
  --split 100,0,0
)

OUTPUT_ARGS=(
  --log-interval 1
  --save-interval "${TRAIN_ITERS}"
  --eval-interval "${TRAIN_ITERS}"
  --eval-iters 0
  --no-load-optim
  --no-load-rng
  --distributed-backend nccl
  --save "${CKPT_SAVE_DIR}"
)

if [ -n "${CKPT_LOAD_DIR}" ]; then
  OUTPUT_ARGS+=( --load "${CKPT_LOAD_DIR}" )
fi

echo "[rank ${NODE_RANK}] MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${MASTER_PORT} NNODES=${NNODES}"
echo "[rank ${NODE_RANK}] Log file: ${LOG_FILE}"

torchrun "${DISTRIBUTED_ARGS[@]}" \
  "${PRETRAIN_PY}" \
  "${GPT_ARGS[@]}" \
  "${DATA_ARGS[@]}" \
  "${MOE_ARGS[@]}" \
  "${OUTPUT_ARGS[@]}" \
  "${OPTIMIZE_ARGS[@]}" \
  "${TRAIN_ARGS[@]}" \
  "${MODEL_PARALLEL_ARGS[@]}"
