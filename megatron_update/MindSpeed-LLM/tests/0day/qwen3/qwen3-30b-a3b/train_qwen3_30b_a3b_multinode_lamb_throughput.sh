#!/bin/bash
set -euo pipefail

: "${NODE_RANK:?Need NODE_RANK (0..7)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
SHARE_ROOT="${SHARE_ROOT:-$(dirname "${WORKSPACE_ROOT}")}"
MINDSPEED_ROOT="${MINDSPEED_ROOT:-${SHARE_ROOT}/MindSpeed}"
PRETRAIN_PY="${WORKSPACE_ROOT}/pretrain_gpt.py"

LOG_DIR="${LOG_DIR:-${WORKSPACE_ROOT}/logs/lamb_throughput}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_qwen3_30b_a3b_lamb_throughput_rank${NODE_RANK}.log"
exec > >(tee "${LOG_FILE}") 2>&1

echo "[rank ${NODE_RANK}] Starting qwen3-30b-a3b lamb throughput pretrain ..."

if [ ! -f "${PRETRAIN_PY}" ]; then
  echo "Error: pretrain entry not found at ${PRETRAIN_PY}" >&2
  exit 1
fi

ENV_DIR="${ENV_DIR:-/tmp/py310}"
PY_BIN="${ENV_DIR}/bin/python"
if [ -z "${ENV_TAR:-}" ]; then
  if [ -f "${SHARE_ROOT}/envs/py310.tar.gz" ]; then
    ENV_TAR="${SHARE_ROOT}/envs/py310.tar.gz"
  else
    ENV_TAR="/home/liuyx/Share/envs/py310.tar.gz"
  fi
fi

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

export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export HCCL_ALGO="${HCCL_ALGO:-alltoall=level0:NA;level1:pipeline}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-400}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"
export NPU_ASD_ENABLE="${NPU_ASD_ENABLE:-0}"

NPUS_PER_NODE=8
NNODES="${NNODES:-8}"
MASTER_ADDR="${MASTER_ADDR:-10.42.27.199}"
MASTER_PORT="${MASTER_PORT:-6044}"

TP="${TP:-1}"
PP="${PP:-4}"
EP="${EP:-8}"
CP="${CP:-1}"

MBS="${MBS:-8}"
GBS="${GBS:-4096}"
SEQ_LENGTH="${SEQ_LENGTH:-4096}"
TRAIN_ITERS="${TRAIN_ITERS:-5000}"
CP_TYPE="${CP_TYPE:-ulysses_cp_algo}"
ROUTER_BALANCING_TYPE="${ROUTER_BALANCING_TYPE:-aux_loss}"
VPP="${VPP:-}"

ENABLE_MOE_A2A_OVERLAP="${ENABLE_MOE_A2A_OVERLAP:-1}"
ENABLE_MOE_TP_EXTEND_EP="${ENABLE_MOE_TP_EXTEND_EP:-0}"
ENABLE_FUSED_MOE_PERMUTE="${ENABLE_FUSED_MOE_PERMUTE:-1}"
ENABLE_OVERLAP_GRAD_REDUCE="${ENABLE_OVERLAP_GRAD_REDUCE:-1}"
ENABLE_OVERLAP_PARAM_GATHER="${ENABLE_OVERLAP_PARAM_GATHER:-1}"
ENABLE_SEQUENCE_PARALLEL="${ENABLE_SEQUENCE_PARALLEL:-0}"
ENABLE_RESET_BUCKET_GROUP_ORDER="${ENABLE_RESET_BUCKET_GROUP_ORDER:-0}"
ENABLE_REUSE_FP32_PARAM="${ENABLE_REUSE_FP32_PARAM:-0}"
MOE_TOKEN_DISPATCHER_TYPE="${MOE_TOKEN_DISPATCHER_TYPE:-alltoall_seq}"
LR="${LR:-3e-3}"
MIN_LR="${MIN_LR:-1.25e-7}"
LAMB_CLAMP_VALUE="${LAMB_CLAMP_VALUE:-10.0}"
ENABLE_LAMB_ADAM="${ENABLE_LAMB_ADAM:-0}"
ENABLE_LAMB_DEBIAS="${ENABLE_LAMB_DEBIAS:-0}"

CKPT_LOAD_DIR="${CKPT_LOAD_DIR:-}"
CKPT_SAVE_DIR="${CKPT_SAVE_DIR:-${SHARE_ROOT}/sqk_output/checkpoints/qwen3_30b_a3b_lamb_tp${TP}_pp${PP}_ep${EP}_cp${CP}}"
DATA_PREFIX="${DATA_PREFIX:-${DATA_ROOT:-${SHARE_ROOT}/datasets/ma_data}/c4-train/c4-train}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${SHARE_ROOT}/model_weights/Qwen3-30B-A3B}"
DATA_SHARD_START="${DATA_SHARD_START:-0}"
DATA_SHARD_END="${DATA_SHARD_END:-979}"

mkdir -p "${CKPT_SAVE_DIR}"

if [ ! -d "${TOKENIZER_PATH}" ]; then
  echo "Error: tokenizer path not found at ${TOKENIZER_PATH}" >&2
  exit 1
fi

DATA_PATHS=()
for i in $(seq "${DATA_SHARD_START}" "${DATA_SHARD_END}"); do
  prefix=$(printf "%s.%05d-of-01024_text_document" "${DATA_PREFIX}" "${i}")
  if [ ! -f "${prefix}.idx" ] || [ ! -f "${prefix}.bin" ]; then
    echo "Error: missing dataset shard: ${prefix}.idx or ${prefix}.bin" >&2
    exit 1
  fi
  DATA_PATHS+=("${prefix}")
done

echo "[rank ${NODE_RANK}] dataset shards: ${#DATA_PATHS[@]} (${DATA_SHARD_START}..${DATA_SHARD_END})"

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
  --moe-token-dispatcher-type "${MOE_TOKEN_DISPATCHER_TYPE}"
  --moe-aux-loss-coeff 0.001
)

if [ "${ENABLE_MOE_A2A_OVERLAP}" = "1" ]; then
  MOE_ARGS+=( --moe-alltoall-overlap-comm )
fi

if [ "${ENABLE_MOE_TP_EXTEND_EP}" = "1" ]; then
  MOE_ARGS+=( --moe-tp-extend-ep )
fi

if [ "${ENABLE_FUSED_MOE_PERMUTE}" = "1" ]; then
  MOE_ARGS+=( --moe-permute-fusion )
fi

OPTIMIZE_ARGS=(
  --use-flash-attn
  --use-fused-rotary-pos-emb
  --use-rotary-position-embeddings
  --use-fused-swiglu
  --use-fused-rmsnorm
  --no-masked-softmax-fusion
  --use-distributed-optimizer
  --gemm-gradient-accumulation-fusion
  --recompute-method uniform
  --recompute-granularity full
  --recompute-num-layers 1
)

if [ "${ENABLE_OVERLAP_GRAD_REDUCE}" = "1" ]; then
  OPTIMIZE_ARGS+=( --overlap-grad-reduce )
fi

if [ "${ENABLE_OVERLAP_PARAM_GATHER}" = "1" ]; then
  OPTIMIZE_ARGS+=( --overlap-param-gather )
fi

if [ "${ENABLE_SEQUENCE_PARALLEL}" = "1" ]; then
  OPTIMIZE_ARGS+=( --sequence-parallel )
fi

if [ "${ENABLE_RESET_BUCKET_GROUP_ORDER}" = "1" ]; then
  OPTIMIZE_ARGS+=( --reset-bucket-group-order )
fi

if [ "${ENABLE_REUSE_FP32_PARAM}" = "1" ]; then
  OPTIMIZE_ARGS+=( --reuse-fp32-param )
fi

LAMB_ARGS=(
  --lamb-clamp-value "${LAMB_CLAMP_VALUE}"
)

if [ "${ENABLE_LAMB_ADAM}" = "1" ]; then
  LAMB_ARGS+=( --lamb-adam )
fi

if [ "${ENABLE_LAMB_DEBIAS}" = "1" ]; then
  LAMB_ARGS+=( --lamb-debias )
fi

TRAIN_ARGS=(
  --micro-batch-size "${MBS}"
  --global-batch-size "${GBS}"
  --optimizer lamb
  --lr "${LR}"
  --lr-decay-style WSD
  --lr-wsd-decay-iters 1000
  --min-lr "${MIN_LR}"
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

if [ -n "${VPP}" ]; then
  MODEL_PARALLEL_ARGS+=( --num-layers-per-virtual-pipeline-stage "${VPP}" )
fi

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

DATA_ARGS=(
  --data-path
  "${DATA_PATHS[@]}"
  --split 100,0,0
)

OUTPUT_ARGS=(
  --log-interval 1
  --log-throughput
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
echo "[rank ${NODE_RANK}] optimizer=lamb lr=${LR} min_lr=${MIN_LR} lamb_clamp_value=${LAMB_CLAMP_VALUE} lamb_adam=${ENABLE_LAMB_ADAM} lamb_debias=${ENABLE_LAMB_DEBIAS}"
echo "[rank ${NODE_RANK}] TP=${TP} PP=${PP} EP=${EP} CP=${CP} VPP=${VPP:-none} MBS=${MBS} GBS=${GBS} TRAIN_ITERS=${TRAIN_ITERS}"
echo "[rank ${NODE_RANK}] HCCL_ALGO=${HCCL_ALGO} HCCL_BUFFSIZE=${HCCL_BUFFSIZE} TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE} CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF}"
echo "[rank ${NODE_RANK}] Throughput flags: log_throughput=true moe_alltoall_overlap=${ENABLE_MOE_A2A_OVERLAP} moe_tp_extend_ep=${ENABLE_MOE_TP_EXTEND_EP} moe_permute_fusion=${ENABLE_FUSED_MOE_PERMUTE} overlap_grad_reduce=${ENABLE_OVERLAP_GRAD_REDUCE} overlap_param_gather=${ENABLE_OVERLAP_PARAM_GATHER} sequence_parallel=${ENABLE_SEQUENCE_PARALLEL} reset_bucket_group_order=${ENABLE_RESET_BUCKET_GROUP_ORDER} reuse_fp32_param=${ENABLE_REUSE_FP32_PARAM}"
echo "[rank ${NODE_RANK}] Log file: ${LOG_FILE}"

torchrun "${DISTRIBUTED_ARGS[@]}" \
  "${PRETRAIN_PY}" \
  "${GPT_ARGS[@]}" \
  "${DATA_ARGS[@]}" \
  "${MOE_ARGS[@]}" \
  "${OUTPUT_ARGS[@]}" \
  "${OPTIMIZE_ARGS[@]}" \
  "${LAMB_ARGS[@]}" \
  "${TRAIN_ARGS[@]}" \
  "${MODEL_PARALLEL_ARGS[@]}"
