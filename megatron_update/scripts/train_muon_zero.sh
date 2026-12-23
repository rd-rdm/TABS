#!/usr/bin/env bash
set -euo pipefail

: "${NODE_RANK:?NODE_RANK must be set}"
: "${MUON_ZERO_CASE:?MUON_ZERO_CASE must be muon_zero_v1, muon_zero_v2, or muon_zero_v3}"
: "${RUN_ID:?RUN_ID must be shared by all nodes}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEGATRON_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MINDSPEED_LLM_ROOT="${MINDSPEED_LLM_ROOT:-${MEGATRON_ROOT}/MindSpeed-LLM}"
MINDSPEED_ROOT="${MINDSPEED_ROOT:-${MEGATRON_ROOT}/MindSpeed}"
SHARE_ROOT="${SHARE_ROOT:-${MEGATRON_ROOT}}"
REPORT_ROOT="${REPORT_ROOT:-${MEGATRON_ROOT}/reports/muon_zero}"
RUN_DIR="${REPORT_ROOT}/muon_zero_validation/${RUN_ID}/${MUON_ZERO_CASE}"

ENV_TAR="${ENV_TAR:-${MEGATRON_ROOT}/py310.tar.gz}"
ENV_DIR="${ENV_DIR:-/tmp/py310}"
PYTHON_BIN="${ENV_DIR}/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  if [[ ! -r "${ENV_TAR}" ]]; then
    echo "Cannot read environment archive: ${ENV_TAR}" >&2
    exit 2
  fi
  mkdir -p "${ENV_DIR}"
  tar -xzf "${ENV_TAR}" -C "${ENV_DIR}"
  "${PYTHON_BIN}" "${ENV_DIR}/bin/conda-unpack"
fi
export PATH="${ENV_DIR}/bin:${PATH}"

export PYTHONPATH="${MINDSPEED_LLM_ROOT}:${MINDSPEED_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-600}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-512}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export NPU_ASD_ENABLE="${NPU_ASD_ENABLE:-0}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export PTCACHE_DISABLE="${PTCACHE_DISABLE:-1}"
export ASCEND_GLOBAL_LOG_LEVEL="${ASCEND_GLOBAL_LOG_LEVEL:-3}"

NPUS_PER_NODE="${NPUS_PER_NODE:-8}"
NNODES="${NNODES:-2}"
MASTER_ADDR="${MASTER_ADDR:?MASTER_ADDR must be the address reachable by all training nodes}"
MASTER_PORT="${MASTER_PORT:-29821}"
TP="${TP:-1}"
PP="${PP:-1}"
CP="${CP:-1}"
WORLD_SIZE=$((NPUS_PER_NODE * NNODES))
MODEL_PARALLEL_SIZE=$((TP * PP * CP))
if (( WORLD_SIZE % MODEL_PARALLEL_SIZE != 0 )); then
  echo "WORLD_SIZE=${WORLD_SIZE} is not divisible by TP*PP*CP=${MODEL_PARALLEL_SIZE}" >&2
  exit 2
fi
DP=$((WORLD_SIZE / MODEL_PARALLEL_SIZE))

case "${MUON_ZERO_CASE}" in
  muon_zero_v1) MUON_ZERO_FLAG="" ;;
  muon_zero_v2) MUON_ZERO_FLAG="--muon-owner-route" ;;
  muon_zero_v3) MUON_ZERO_FLAG="--use-layer-wise-distributed-optimizer" ;;
  *) echo "Invalid MUON_ZERO_CASE=${MUON_ZERO_CASE}" >&2; exit 2 ;;
esac

MBS="${MBS:-1}"
GBS="${GBS:-${DP}}"
SEQ_LENGTH="${SEQ_LENGTH:-512}"
TRAIN_ITERS="${TRAIN_ITERS:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-1e-3}"
MIN_LR="${MIN_LR:-1e-4}"
SEED="${SEED:-42}"
TP_MODE="${TP_MODE:-blockwise}"
ENABLE_OVERLAP="${ENABLE_OVERLAP:-1}"
OVERLAP_GRAD="${OVERLAP_GRAD:-${ENABLE_OVERLAP}}"
OVERLAP_PARAM="${OVERLAP_PARAM:-${ENABLE_OVERLAP}}"
if [[ "${OVERLAP_PARAM}" -eq 1 && "${OVERLAP_GRAD}" -ne 1 ]]; then
  echo "Megatron requires OVERLAP_GRAD=1 when OVERLAP_PARAM=1." >&2
  exit 2
fi
CHECKPOINT_MODE="${CHECKPOINT_MODE:-none}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${RUN_DIR}/checkpoints}"
SAVE_INTERVAL="${SAVE_INTERVAL:-2}"
if (( GBS % (MBS * DP) != 0 )); then
  echo "GBS=${GBS} must be divisible by MBS*DP=$((MBS * DP))" >&2
  exit 2
fi

DATA_PREFIX="${DATA_PREFIX:-${DATA_ROOT:-${SHARE_ROOT}/datasets/ma_data}/c4-train/c4-train}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_ROOT:-${SHARE_ROOT}/model_from_hf}/qwen3-06B-base}"
DATA_PATH=()
for idx_path in "${DATA_PREFIX}".[0-9][0-9][0-9][0-9][0-9]-of-01024_text_document.idx; do
  base="${idx_path%.idx}"
  if [[ -f "${idx_path}" && -f "${base}.bin" ]]; then
    DATA_PATH+=("${base}")
  fi
done
if [[ "${#DATA_PATH[@]}" -eq 0 ]]; then
  echo "No complete indexed dataset shards found under ${DATA_PREFIX}" >&2
  exit 2
fi
if [[ ! -f "${TOKENIZER_PATH}/tokenizer.json" ]]; then
  echo "Tokenizer not found at ${TOKENIZER_PATH}" >&2
  exit 2
fi

mkdir -p "${RUN_DIR}"
TRAIN_LOG="${RUN_DIR}/train_node${NODE_RANK}.log"

DISTRIBUTED_ARGS=(
  --nproc_per_node "${NPUS_PER_NODE}"
  --nnodes "${NNODES}"
  --node_rank "${NODE_RANK}"
  --master_addr "${MASTER_ADDR}"
  --master_port "${MASTER_PORT}"
)

MODEL_ARGS=(
  --use-mcore-models
  --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec
  --qk-layernorm
  --kv-channels 128
  --num-layers 28
  --hidden-size 1024
  --ffn-hidden-size 3072
  --num-attention-heads 16
  --num-query-groups 8
  --group-query-attention
  --max-position-embeddings 32768
  --make-vocab-size-divisible-by 1
  --padded-vocab-size 151936
  --rotary-base 1000000
  --disable-bias-linear
  --swiglu
  --normalization RMSNorm
  --norm-epsilon 1e-6
  --position-embedding-type rope
  --attention-softmax-in-fp32
  --no-gradient-accumulation-fusion
  --tokenizer-type PretrainedFromHF
  --tokenizer-name-or-path "${TOKENIZER_PATH}"
  --tensor-model-parallel-size "${TP}"
  --pipeline-model-parallel-size "${PP}"
  --context-parallel-size "${CP}"
  --context-parallel-algo ulysses_cp_algo
)

OPTIMIZER_ARGS=(
  --optimizer muon
  --use-distributed-optimizer
  --lr "${LR}"
  --min-lr "${MIN_LR}"
  --lr-decay-style cosine
  --lr-warmup-fraction 0.01
  --weight-decay 0.1
  --clip-grad 1.0
  --adam-beta1 0.9
  --adam-beta2 0.95
  --adam-eps 1e-8
  --muon-momentum 0.95
  --muon-ns-steps 5
  --muon-zeropower-mode ns
  --muon-ns-compute-dtype bf16
  --no-muon-ns-fused-qkv
  --muon-tp-mode "${TP_MODE}"
  --muon-log-shape-stats
)
if [[ -n "${MUON_ZERO_FLAG}" ]]; then
  OPTIMIZER_ARGS+=("${MUON_ZERO_FLAG}")
fi
if [[ "${OVERLAP_GRAD}" -eq 1 ]]; then
  OPTIMIZER_ARGS+=(--overlap-grad-reduce)
fi
if [[ "${OVERLAP_PARAM}" -eq 1 ]]; then
  OPTIMIZER_ARGS+=(--overlap-param-gather)
fi

TRAIN_ARGS=(
  --micro-batch-size "${MBS}"
  --global-batch-size "${GBS}"
  --seq-length "${SEQ_LENGTH}"
  --train-iters "${TRAIN_ITERS}"
  --seed "${SEED}"
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --init-method-std 0.01
  --data-path "${DATA_PATH[@]}"
  --split 100,0,0
  --num-workers "${NUM_WORKERS}"
  --log-interval 1
  --timing-log-level 1
  --timing-log-option minmax
  --no-barrier-with-level-1-timing
  --log-throughput
  --eval-interval 1000000
  --eval-iters 0
  --no-shared-storage
  --distributed-backend nccl
  --bf16
  --grad-reduce-in-bf16
  --use-flash-attn
  --use-fused-rotary-pos-emb
  --use-rotary-position-embeddings
  --use-fused-swiglu
  --use-fused-rmsnorm
  --no-masked-softmax-fusion
)
case "${CHECKPOINT_MODE}" in
  none)
    TRAIN_ARGS+=(--no-load-optim --no-load-rng --no-save-optim)
    ;;
  save)
    mkdir -p "${CHECKPOINT_DIR}"
    TRAIN_ARGS+=(
      --no-load-optim --no-load-rng
      --save "${CHECKPOINT_DIR}"
      --save-interval "${SAVE_INTERVAL}"
      --ckpt-format torch_dist
    )
    ;;
  load)
    TRAIN_ARGS+=(
      --load "${CHECKPOINT_DIR}"
      --ckpt-format torch_dist
      --override-opt_param-scheduler
    )
    ;;
  *)
    echo "Invalid CHECKPOINT_MODE=${CHECKPOINT_MODE}" >&2
    exit 2
    ;;
esac

{
  echo "[muon-zero] case=${MUON_ZERO_CASE} TP=${TP} PP=${PP} CP=${CP} DP=${DP} world=${WORLD_SIZE} tp_mode=${TP_MODE} overlap_grad=${OVERLAP_GRAD} overlap_param=${OVERLAP_PARAM}"
  echo "[muon-zero] checkout=${MINDSPEED_LLM_ROOT} run_dir=${RUN_DIR}"
  echo "[muon-zero] split_qkv=1 ns_steps=5 train_iters=${TRAIN_ITERS} seq=${SEQ_LENGTH} mbs=${MBS} gbs=${GBS} seed=${SEED} checkpoint_mode=${CHECKPOINT_MODE}"
  "${PYTHON_BIN}" -c '
import sys
from pathlib import Path

checkout = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(checkout))
from megatron.core.optimizer import distrib_optimizer

optimizer = Path(distrib_optimizer.__file__).resolve()
if not optimizer.is_relative_to(checkout / "megatron"):
    raise SystemExit(f"Expected MindSpeed-LLM Megatron from {checkout}, got {optimizer}")
print("[muon-zero] python=" + sys.executable)
print("[muon-zero] imported_distrib_optimizer=" + str(optimizer))
' "${MINDSPEED_LLM_ROOT}"
  "${PYTHON_BIN}" -m torch.distributed.run "${DISTRIBUTED_ARGS[@]}" \
    "${MINDSPEED_LLM_ROOT}/pretrain_gpt.py" \
    "${MODEL_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${TRAIN_ARGS[@]}"
} 2>&1 | tee "${TRAIN_LOG}"
