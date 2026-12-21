#!/usr/bin/env bash
set -euo pipefail

STAGE="${1:?usage: $0 <language|vision|stage1|projector|joint> <run-id> [load-path]}"
RUN_ID="${2:?usage: $0 <language|vision|stage1|projector|joint> <run-id> [load-path]}"
LOAD_PATH="${3:-}"
LOAD_MODE="${VLM_LOAD_MODE:-finetune}"
[[ "$STAGE" == "language" || "$STAGE" == "vision" || "$STAGE" == "stage1" || "$STAGE" == "projector" || "$STAGE" == "joint" ]] || { echo "invalid stage: $STAGE" >&2; exit 2; }
[[ "$LOAD_MODE" == "finetune" || "$LOAD_MODE" == "resume" ]] || { echo "invalid VLM_LOAD_MODE: $LOAD_MODE" >&2; exit 2; }
[[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "invalid run id: $RUN_ID" >&2; exit 2; }

ROOT="${ROOT:-/storage/home/liuyx/vlm_c4_fsdp3}"
SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE=/mnt/liuyx_data/vlm_optimizer_bench
FORMAL_ROOT="$BASE/formal_pretrain_v1"
REPO="$BASE/repos/MindSpeed-MM-1.0.0"
DATASET_ROOT="$BASE/datasets/mindspeed_qwen2vl_formal_v1"
IMAGENET_ROOT="${IMAGENET_ROOT:-/mnt/liuyx_data/ImageNet_imagefolder}"
TOOL_JSON="$REPO/mindspeed_mm/tools/tools.json"
TOKENIZER="$BASE/models/Qwen2-VL-2B"
C4_DATA_ROOT="${C4_DATA_ROOT:-$ROOT/data}"
C4_TRAIN_PREFIX="${C4_TRAIN_PREFIX:-$C4_DATA_ROOT/merged/train/c4-train_text_document}"
C4_VALID_PREFIX="${C4_VALID_PREFIX:-$C4_DATA_ROOT/merged/validation/c4-validation_text_document}"
C4_PER_SPLIT_DATA_ARGS_PATH="${C4_PER_SPLIT_DATA_ARGS_PATH:-}"
RUN_ROOT="$ROOT/runs/$RUN_ID"
PYTHON=/mnt/liuyx_data/miniconda/envs/cosmos3/bin/python
MASTER_ADDR="${MASTER_ADDR:-10.1.0.154}"
MASTER_PORT="${MASTER_PORT:-6092}"
TRAIN_ITERS="${TRAIN_ITERS:-3}"
GBS="${GBS:-8}"
MBS="${MBS:-1}"
OPTIMIZER_IMPL="${OPTIMIZER_IMPL:-adamw}"
[[ "$OPTIMIZER_IMPL" == "adamw" || "$OPTIMIZER_IMPL" == "muon" || "$OPTIMIZER_IMPL" == "signsgd" || "$OPTIMIZER_IMPL" == "lamb" ]] || { echo "invalid OPTIMIZER_IMPL: $OPTIMIZER_IMPL" >&2; exit 2; }
USE_CUSTOM_FSDP="${VLM_USE_CUSTOM_FSDP:-1}"
[[ "$USE_CUSTOM_FSDP" == "0" || "$USE_CUSTOM_FSDP" == "1" ]] || { echo "invalid VLM_USE_CUSTOM_FSDP: $USE_CUSTOM_FSDP" >&2; exit 2; }
SAVE_OPTIM="${SAVE_OPTIM:-}"
if [[ -z "$SAVE_OPTIM" ]]; then
  [[ "$OPTIMIZER_IMPL" == "adamw" ]] && SAVE_OPTIM=1 || SAVE_OPTIM=0
fi
[[ "$SAVE_OPTIM" == "0" || "$SAVE_OPTIM" == "1" ]] || { echo "invalid SAVE_OPTIM: $SAVE_OPTIM" >&2; exit 2; }
MODEL_SCALE="${VLM_MODEL_SCALE:-mini}"
[[ "$MODEL_SCALE" == "mini" || "$MODEL_SCALE" == "qwen2vl2b" ]] || { echo "invalid VLM_MODEL_SCALE: $MODEL_SCALE" >&2; exit 2; }
if [[ "$MODEL_SCALE" == "mini" ]]; then
  NUM_LAYERS=8
  HIDDEN_SIZE=512
  FFN_HIDDEN_SIZE=2048
  NUM_HEADS=8
  MAX_POSITION_EMBEDDINGS=4096
  SEQ_LEN="${SEQ_LEN:-256}"
else
  NUM_LAYERS=28
  HIDDEN_SIZE=1536
  FFN_HIDDEN_SIZE=8960
  NUM_HEADS=12
  MAX_POSITION_EMBEDDINGS=32768
  SEQ_LEN="${SEQ_LEN:-2048}"
fi
OVERFIT_SAMPLES="${VLM_OVERFIT_SAMPLES:-64}"
SAVE_INTERVAL="${SAVE_INTERVAL:-$TRAIN_ITERS}"
EVAL_INTERVAL="${EVAL_INTERVAL:-$SAVE_INTERVAL}"
EVAL_ITERS="${EVAL_ITERS:-1}"
TRAIN_MANIFESTS="${VLM_TRAIN_MANIFESTS:-32}"
VALIDATION_MANIFESTS="${VLM_VALIDATION_MANIFESTS:-8}"
IMAGE_RESOLUTION="${VLM_IMAGE_RESOLUTION:-224}"
IMAGENET_DATA_MODE="${IMAGENET_DATA_MODE:-balanced_smoke}"
[[ "$IMAGENET_DATA_MODE" == "balanced_smoke" || "$IMAGENET_DATA_MODE" == "full" ]] || { echo "invalid IMAGENET_DATA_MODE: $IMAGENET_DATA_MODE" >&2; exit 2; }

[[ "$(hostname -I)" == *"$MASTER_ADDR"* ]] || { echo "refusing to run outside $MASTER_ADDR" >&2; exit 10; }
for mount_path in /mnt/liuyx_data /storage; do
  mountpoint -q "$mount_path" || { echo "required mount is unavailable: $mount_path" >&2; exit 11; }
done
[[ -d "$IMAGENET_ROOT/train" && -d "$IMAGENET_ROOT/val" ]] || { echo "ImageNet-1K is unavailable: $IMAGENET_ROOT" >&2; exit 12; }
[[ ! -e "$RUN_ROOT" ]] || { echo "refusing to overwrite $RUN_ROOT" >&2; exit 13; }
if [[ "$STAGE" == "stage1" || "$STAGE" == "projector" || "$STAGE" == "joint" ]]; then
  [[ -r "$LOAD_PATH/latest_checkpointed_iteration.txt" ]] || { echo "stage $STAGE requires a readable load path" >&2; exit 14; }
fi
if [[ -n "$C4_PER_SPLIT_DATA_ARGS_PATH" ]]; then
  [[ -r "$C4_PER_SPLIT_DATA_ARGS_PATH" ]] || { echo "C4 data args file is unreadable: $C4_PER_SPLIT_DATA_ARGS_PATH" >&2; exit 15; }
fi

NPU_PROCESSES=$(npu-smi info | grep -c '|.*python' || true)
HEALTHY_CARDS=$(npu-smi info | grep -c 'OK' || true)
(( NPU_PROCESSES == 0 )) || { echo "refusing to launch: found $NPU_PROCESSES existing NPU processes" >&2; exit 20; }
(( HEALTHY_CARDS == 8 )) || { echo "refusing to launch: expected 8 healthy cards, found $HEALTHY_CARDS" >&2; exit 21; }
(( GBS % 8 == 0 )) || { echo "GBS must be divisible by 8" >&2; exit 22; }
[[ "$MBS" =~ ^[1-9][0-9]*$ ]] || { echo "invalid MBS" >&2; exit 22; }
(( GBS % (8 * MBS) == 0 )) || { echo "GBS must be divisible by 8*MBS" >&2; exit 22; }
(( OVERFIT_SAMPLES >= 8 && OVERFIT_SAMPLES % 8 == 0 )) || { echo "VLM_OVERFIT_SAMPLES must be at least 8 and divisible by 8" >&2; exit 23; }

"$PYTHON" "$SCRIPT_ROOT/prepare_vlm_fsdp3_stage.py" \
  --run-root "$RUN_ROOT" \
  --formal-root "$FORMAL_ROOT" \
  --dataset-root "$DATASET_ROOT" \
  --global-batch-size "$GBS" \
  --sequence-length "$SEQ_LEN" \
  --image-resolution "$IMAGE_RESOLUTION" \
  --overfit-samples "$OVERFIT_SAMPLES" \
  --train-manifests "$TRAIN_MANIFESTS" \
  --validation-manifests "$VALIDATION_MANIFESTS" \
  --model-scale "$MODEL_SCALE" \
  --use-custom-fsdp "$USE_CUSTOM_FSDP"

set +u
source /storage/Ascend/cann/set_env.sh
set -u
export PYTHONPATH="$SCRIPT_ROOT:$FORMAL_ROOT/assets:$REPO:/mnt/liuyx_data/code/Share/Megatron-LM:/mnt/liuyx_data/code/Share/MindSpeed:${PYTHONPATH:-}"
export VLM_TRAIN_STAGE="$STAGE" IMAGENET_ROOT IMAGENET_DATA_MODE
export OPTIMIZER_IMPL VLM_GRAD_AUDIT=0 VLM_ZERO_IMAGE_EVAL=1
export MUON_LR_MULT="${MUON_LR_MULT:-20}"
export MUON_MOMENTUM="${MUON_MOMENTUM:-0.95}"
export MUON_NS_STEPS="${MUON_NS_STEPS:-5}"
export MUON_NESTEROV="${MUON_NESTEROV:-1}"
export MUON_WEIGHT_DECAY="${MUON_WEIGHT_DECAY:-${WEIGHT_DECAY:-0.01}}"
export MUON_ADAM_BETA1="${MUON_ADAM_BETA1:-0.9}"
export MUON_ADAM_BETA2="${MUON_ADAM_BETA2:-0.999}"
export MUON_ADAM_EPS="${MUON_ADAM_EPS:-1e-8}"
export SIGN_MOMENTUM="${SIGN_MOMENTUM:-0}"
export CUDA_DEVICE_MAX_CONNECTIONS=8 ASCEND_SLOG_PRINT_TO_STDOUT=0
export ASCEND_GLOBAL_LOG_LEVEL=3 TASK_QUEUE_ENABLE=1 COMBINED_ENABLE=1
export HCCL_CONNECT_TIMEOUT=1200 NPU_ASD_ENABLE=0 OMP_NUM_THREADS=8
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"

case "$OPTIMIZER_IMPL" in
  adamw)
    OPTIMIZER_ARGS=(
      --optimizer adam
      --adam-beta1 "${ADAM_BETA1:-0.9}"
      --adam-beta2 "${ADAM_BETA2:-0.95}"
    )
    ;;
  muon)
    OPTIMIZER_ARGS=(
      --optimizer sgd
      --sgd-momentum "$MUON_MOMENTUM"
    )
    ;;
  lamb)
    OPTIMIZER_ARGS=(--optimizer sgd --sgd-momentum 0)
    ;;
  signsgd)
    OPTIMIZER_ARGS=(
      --optimizer sgd
      --sgd-momentum "$SIGN_MOMENTUM"
    )
    ;;
esac
SHARDING_ARGS=()
if [[ "$USE_CUSTOM_FSDP" == "1" ]]; then
  SHARDING_ARGS+=(
    --use-distributed-optimizer
    --use-custom-fsdp
    --data-parallel-sharding-strategy optim_grads_params
  )
fi
export VLM_USE_CUSTOM_FSDP="$USE_CUSTOM_FSDP"

ARGS=(
  --use-mcore-models
  "${OPTIMIZER_ARGS[@]}"
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --num-layers "$NUM_LAYERS"
  --hidden-size "$HIDDEN_SIZE"
  --ffn-hidden-size "$FFN_HIDDEN_SIZE"
  --num-attention-heads "$NUM_HEADS"
  --group-query-attention
  --num-query-groups 2
  --seq-length "$SEQ_LEN"
  --max-position-embeddings "$MAX_POSITION_EMBEDDINGS"
  --micro-batch-size "$MBS"
  --global-batch-size "$GBS"
  --train-iters "$TRAIN_ITERS"
  --lr "${LR:-3.0e-4}"
  --min-lr "${MIN_LR:-3.0e-5}"
  --lr-decay-style cosine
  --lr-decay-iters "$TRAIN_ITERS"
  --lr-warmup-iters "${LR_WARMUP_ITERS:-1}"
  --weight-decay "${WEIGHT_DECAY:-0.01}"
  --clip-grad 1.0
  --bf16
  --initial-loss-scale 4096
  --seed "${TRAIN_SEED:-42}"
  --position-embedding-type rope
  --rotary-base 1000000
  --normalization RMSNorm
  --norm-epsilon 1e-6
  --swiglu
  --disable-bias-linear
  --add-qkv-bias
  --use-rotary-position-embeddings
  --attention-softmax-in-fp32
  --no-masked-softmax-fusion
  --no-gradient-accumulation-fusion
  --recompute-granularity full
  --recompute-method block
  --recompute-num-layers "$NUM_LAYERS"
  "${SHARDING_ARGS[@]}"
  --ckpt-format torch_dist
  --save "$RUN_ROOT/checkpoints"
  --save-interval "$SAVE_INTERVAL"
  --eval-interval "$EVAL_INTERVAL"
  --eval-iters "$EVAL_ITERS"
  --log-interval 1
  --distributed-backend nccl
)

(( SAVE_OPTIM == 1 )) || ARGS+=(--no-save-optim)

if [[ "$STAGE" == "language" ]]; then
  ARGS+=(
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model "$TOKENIZER"
    --make-vocab-size-divisible-by 1
    --data-cache-path "$RUN_ROOT/cache"
  )
  if [[ -n "$C4_PER_SPLIT_DATA_ARGS_PATH" ]]; then
    ARGS+=(--per-split-data-args-path "$C4_PER_SPLIT_DATA_ARGS_PATH")
  else
    ARGS+=(
      --train-data-path "$C4_TRAIN_PREFIX"
      --valid-data-path "$C4_VALID_PREFIX"
      --test-data-path "$C4_VALID_PREFIX"
    )
  fi
else
  ARGS+=(
    --tokenizer-type NullTokenizer
    --vocab-size 151936
    --make-vocab-size-divisible-by 1
  )
fi

if [[ -n "$LOAD_PATH" ]]; then
  if [[ "$LOAD_MODE" == "resume" ]]; then
    ARGS+=(--load "$LOAD_PATH" --override-opt_param-scheduler)
  else
    ARGS+=(--load "$LOAD_PATH" --finetune --no-load-optim --no-load-rng)
  fi
fi

cat >"$RUN_ROOT/launch.env" <<EOF
run_id=$RUN_ID
stage=$STAGE
node=$MASTER_ADDR
world_size=8
fsdp_strategy=$([[ "$USE_CUSTOM_FSDP" == "1" ]] && echo optim_grads_params || echo replicated)
model_scale=$MODEL_SCALE
train_iters=$TRAIN_ITERS
save_interval=$SAVE_INTERVAL
eval_interval=$EVAL_INTERVAL
eval_iters=$EVAL_ITERS
train_seed=${TRAIN_SEED:-42}
lr=${LR:-3.0e-4}
min_lr=${MIN_LR:-3.0e-5}
lr_warmup_iters=${LR_WARMUP_ITERS:-1}
weight_decay=${WEIGHT_DECAY:-0.01}
formal_suite=${VLM_FORMAL_SUITE:-none}
global_batch_size=$GBS
micro_batch_size=$MBS
gradient_accumulation_steps=$((GBS / (8 * MBS)))
overfit_samples=$OVERFIT_SAMPLES
image_resolution=$IMAGE_RESOLUTION
untie_embeddings_and_output_weights=$([[ "$USE_CUSTOM_FSDP" == "1" ]] && echo true || echo false)
fsdp_frozen_parameters=projector_layernorm,input_embedding
data_source=$([[ "$STAGE" == "language" ]] && echo c4 || echo "$([[ "$STAGE" == "vision" ]] && echo imagenet1k || echo existing_multimodal)")
training_objective=$([[ "$STAGE" == "stage1" ]] && echo text_token_next_token_prediction_vit_update_only || echo stage_default)
optimizer_impl=$OPTIMIZER_IMPL
lamb_beta1=${LAMB_BETA1:-0.9}
lamb_beta2=${LAMB_BETA2:-0.999}
lamb_eps=${LAMB_EPS:-1e-6}
lamb_trust_clip=${LAMB_TRUST_CLIP:-10}
lamb_bias_correction=${LAMB_BIAS_CORRECTION:-1}
save_optimizer=$SAVE_OPTIM
adam_beta1=${ADAM_BETA1:-0.9}
adam_beta2=${ADAM_BETA2:-0.95}
muon_lr_mult=$MUON_LR_MULT
muon_momentum=$MUON_MOMENTUM
muon_ns_steps=$MUON_NS_STEPS
muon_nesterov=$MUON_NESTEROV
muon_weight_decay=$MUON_WEIGHT_DECAY
muon_adam_beta1=$MUON_ADAM_BETA1
muon_adam_beta2=$MUON_ADAM_BETA2
muon_adam_eps=$MUON_ADAM_EPS
sign_momentum=$SIGN_MOMENTUM
c4_data_root=$C4_DATA_ROOT
c4_train_prefix=$C4_TRAIN_PREFIX
c4_valid_prefix=$C4_VALID_PREFIX
c4_per_split_data_args_path=${C4_PER_SPLIT_DATA_ARGS_PATH:-none}
imagenet_data_mode=$IMAGENET_DATA_MODE
train_manifests=$TRAIN_MANIFESTS
validation_manifests=$VALIDATION_MANIFESTS
load_path=${LOAD_PATH:-random_init}
load_mode=$([[ -n "$LOAD_PATH" ]] && echo "$LOAD_MODE" || echo none)
handoff=$([[ -n "$LOAD_PATH" ]] && [[ "$LOAD_MODE" == "finetune" ]] && echo model_only_finetune || echo none)
EOF

COMMAND=(
  "$PYTHON" -m torch.distributed.run
  --nproc_per_node 8
  --nnodes 1
  --node_rank 0
  --master_addr "$MASTER_ADDR"
  --master_port "$MASTER_PORT"
  "$SCRIPT_ROOT/pretrain_qwen2vl_fsdp3_stage.py"
  "${ARGS[@]}"
  --mm-data "$RUN_ROOT/config/data_qwen2vl2b_formal.json"
  --mm-model "$RUN_ROOT/config/model_qwen2vl2b_full.json"
  --mm-tool "$TOOL_JSON"
)

{
  echo "phase=running"
  echo "stage=$STAGE"
  echo "started_at=$(date '+%F %T %z')"
  echo "pid=$$"
} >"$RUN_ROOT/latest.status"

set +e
"${COMMAND[@]}" >"$RUN_ROOT/logs/node0.log" 2>&1
rc=$?
set -e
if (( rc == 0 )); then phase=complete; else phase=failed; fi
{
  echo "phase=$phase"
  echo "stage=$STAGE"
  echo "finished_at=$(date '+%F %T %z')"
  echo "exit_code=$rc"
} >"$RUN_ROOT/latest.status"
exit "$rc"
