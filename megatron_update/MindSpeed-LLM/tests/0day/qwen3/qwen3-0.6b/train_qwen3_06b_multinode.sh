#!/bin/bash
set -euo pipefail

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u

: "${NODE_RANK:?Need NODE_RANK (0..1)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
SHARE_ROOT="${SHARE_ROOT:-$(dirname "${WORKSPACE_ROOT}")}"
MINDSPEED_ROOT="${MINDSPEED_ROOT:-${SHARE_ROOT}/MindSpeed}"

# ========= 1) per-node local env from conda-pack =========
ENV_TAR="${ENV_TAR:-${SHARE_ROOT}/envs/py310.tar.gz}"
ENV_DIR="${ENV_DIR:-/tmp/py310}"
PY_BIN="${ENV_DIR}/bin/python"

if [ ! -x "${PY_BIN}" ]; then
  echo "[rank ${NODE_RANK}] Unpacking env to ${ENV_DIR} ..."
  rm -rf "${ENV_DIR}"
  mkdir -p "${ENV_DIR}"
  tar -xzf "${ENV_TAR}" -C "${ENV_DIR}"
  "${ENV_DIR}/bin/conda-unpack"
fi

export PATH="${ENV_DIR}/bin:${PATH}"
export PYTHONPATH="${WORKSPACE_ROOT}:${MINDSPEED_ROOT}:${PYTHONPATH:-}"


# ========= 2) runtime env =========
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export PTCACHE_DISABLE=1
export ASCEND_GLOBAL_LOG_LEVEL=3

export HCCL_BUFFSIZE=512
export HCCL_EXEC_TIMEOUT=300
export HCCL_CONNECT_TIMEOUT=300

export WANDB_MODE=online
export WANDB_LOG_DIR="${WANDB_LOG_DIR:-${SHARE_ROOT}}"

NPUS_PER_NODE=8
NNODES=8
MASTER_ADDR=10.42.27.198
MASTER_PORT=29500

TP=1
PP=1
WORLD_SIZE=$((NPUS_PER_NODE * NNODES))
DP_SIZE=$((WORLD_SIZE / (TP * PP)))
export DATA_PARALLEL_SIZE=$DP_SIZE

# ========= 3) shared paths =========
CKPT_LOAD_DIR=""
CKPT_SAVE_DIR="${CKPT_SAVE_DIR:-${SHARE_ROOT}/output/checkpoints/qwen3_06b_tp${TP}_pp${PP}_dp${DP_SIZE}}"
mkdir -p "$CKPT_SAVE_DIR"

DATA_PREFIX="${DATA_PREFIX:-${SHARE_ROOT}/dataset/c4-train}"
DATA_PATH=$(printf "${DATA_PREFIX}.%05d-of-01024_text_document " $(seq 0 493))

TOKENIZER_PATH="${TOKENIZER_PATH:-${SHARE_ROOT}/model_weights/qwen3-06B-base}"
test -f "$TOKENIZER_PATH/vocab.json"

LOG_DIR="${LOG_DIR:-${WORKSPACE_ROOT}/logs}"
mkdir -p "${LOG_DIR}"

# ========= 4) hparams =========
MBS=4
GBS=1024
SEQ_LENGTH=2048
TRAIN_ITERS=35000
OPTIMIZER=adam

DISTRIBUTED_ARGS="
  --nproc_per_node ${NPUS_PER_NODE} \
  --nnodes ${NNODES} \
  --node_rank ${NODE_RANK} \
  --master_addr ${MASTER_ADDR} \
  --master_port ${MASTER_PORT}
"

GPT_ARGS="
  --optimizer ${OPTIMIZER} \
  --use-mcore-models \
  --tensor-model-parallel-size ${TP} \
  --pipeline-model-parallel-size ${PP} \
  --sequence-parallel \
  --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
  --kv-channels 128 \
  --use-flash-attn \
  --qk-layernorm \
  --num-layers 28 \
  --hidden-size 1024 \
  --use-rotary-position-embeddings \
  --num-attention-heads 16 \
  --ffn-hidden-size 3072 \
  --max-position-embeddings 32768 \
  --seq-length ${SEQ_LENGTH} \
  --train-iters ${TRAIN_ITERS} \
  --make-vocab-size-divisible-by 1 \
  --padded-vocab-size 151936 \
  --rotary-base 1000000 \
  --micro-batch-size ${MBS} \
  --global-batch-size ${GBS} \
  --disable-bias-linear \
  --swiglu \
  --tokenizer-type PretrainedFromHF \
  --tokenizer-name-or-path ${TOKENIZER_PATH} \
  --normalization RMSNorm \
  --position-embedding-type rope \
  --norm-epsilon 1e-6 \
  --hidden-dropout 0 \
  --attention-dropout 0 \
  --attention-softmax-in-fp32 \
  --no-masked-softmax-fusion \
  --group-query-attention \
  --num-query-groups 8 \
  --min-lr 1.25e-6 \
  --lr 5e-5 \
  --weight-decay 1e-1 \
  --clip-grad 1.0 \
  --adam-beta1 0.9 \
  --adam-beta2 0.95 \
  --initial-loss-scale 4096 \
  --no-load-optim \
  --no-load-rng \
  --seed 42 \
  --bf16
"

DATA_ARGS="
  --data-path ${DATA_PATH} \
  --split 90,5,5 \
  --num-workers 16 \
"

OUTPUT_ARGS="
  --log-interval 1 \
  --save-interval 1000 \
  --eval-interval 1000 \
  --eval-iters 10 \
"

LOG_ARGS="
  --wandb-project yn3-qwen3-06b-mindspeed \
  --wandb-exp-name ${OPTIMIZER}_qwen3_06b_tp${TP}_pp${PP}_dp${DP_SIZE} \
  --wandb-save-dir ${SHARE_ROOT} \
  --tensorboard-log-interval 1 \
  --use-wandb \
"

# ========= 5) launch =========
torchrun ${DISTRIBUTED_ARGS} \
  "${WORKSPACE_ROOT}/pretrain_gpt.py" \
  ${GPT_ARGS} \
  ${DATA_ARGS} \
  ${OUTPUT_ARGS} \
  --distributed-backend nccl \
  --log-throughput \
  --load "${CKPT_LOAD_DIR}" \
  --save "${CKPT_SAVE_DIR}" \
  2>&1 | tee "${LOG_DIR}/train_qwen3_06b_rank${NODE_RANK}.log"
