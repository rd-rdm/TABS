# #!/bin/bash
# export CUDA_DEVICE_MAX_CONNECTIONS=1
# export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# NPUS_PER_NODE=8
# MASTER_ADDR=localhost
# MASTER_PORT=6011
# NNODES=1
# NODE_RANK=0
# WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))

# # please fill these path configurations
# CKPT_LOAD_DIR="your model ckpt path"
# CKPT_SAVE_DIR="your model save ckpt path"
# DATA_PATH="your data path"
# TOKENIZER_PATH="your tokenizer path"

# TP=1
# PP=1
# MBS=1
# GBS=16
# SEQ_LENGTH=4096
# TRAIN_ITERS=2000

# DISTRIBUTED_ARGS="
#     --nproc_per_node $NPUS_PER_NODE \
#     --nnodes $NNODES \
#     --node_rank $NODE_RANK \
#     --master_addr $MASTER_ADDR \
#     --master_port $MASTER_PORT
# "

# GPT_ARGS="
#     --use-mcore-models \
#     --tensor-model-parallel-size ${TP} \
#     --pipeline-model-parallel-size ${PP} \
#     --sequence-parallel \
#     --use-distributed-optimizer \
#     --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
#     --kv-channels 128 \
#     --use-flash-attn \
#     --qk-layernorm \
#     --num-layers 28 \
#     --hidden-size 1024 \
#     --use-rotary-position-embeddings \
#     --num-attention-heads 16 \
#     --ffn-hidden-size 3072 \
#     --max-position-embeddings 32768 \
#     --seq-length ${SEQ_LENGTH} \
#     --train-iters ${TRAIN_ITERS} \
#     --make-vocab-size-divisible-by 1 \
#     --padded-vocab-size 151936 \
#     --rotary-base 1000000 \
#     --micro-batch-size ${MBS} \
#     --global-batch-size ${GBS} \
#     --disable-bias-linear \
#     --swiglu \
#     --tokenizer-type PretrainedFromHF \
#     --tokenizer-name-or-path ${TOKENIZER_PATH} \
#     --normalization RMSNorm \
#     --position-embedding-type rope \
#     --norm-epsilon 1e-6 \
#     --hidden-dropout 0 \
#     --attention-dropout 0 \
#     --no-gradient-accumulation-fusion \
#     --attention-softmax-in-fp32 \
#     --exit-on-missing-checkpoint \
#     --no-masked-softmax-fusion \
#     --group-query-attention \
#     --num-query-groups 8 \
#     --min-lr 1.25e-7 \
#     --lr 1.25e-6 \
#     --weight-decay 1e-1 \
#     --clip-grad 1.0 \
#     --adam-beta1 0.9 \
#     --adam-beta2 0.95 \
#     --initial-loss-scale 4096 \
#     --no-gradient-accumulation-fusion \
#     --no-load-optim \
#     --no-load-rng \
#     --seed 42 \
#     --bf16
# "

# DATA_ARGS="
#     --data-path $DATA_PATH \
#     --split 100,0,0
# "

# OUTPUT_ARGS="
#     --log-interval 1 \
#     --save-interval 1000 \
#     --eval-interval 1000 \
#     --eval-iters 0 \
# "

# torchrun $DISTRIBUTED_ARGS pretrain_gpt.py \
#     $GPT_ARGS \
#     $DATA_ARGS \
#     $OUTPUT_ARGS \
#     --distributed-backend nccl \
#     --log-throughput \
#     --load ${CKPT_LOAD_DIR} \
#     --save ${CKPT_SAVE_DIR} \
#     | tee logs/train_mcore_qwen3_0point6b.log

#############################################################################################

#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
SHARE_ROOT="${SHARE_ROOT:-$(dirname "${WORKSPACE_ROOT}")}"

export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export PTCACHE_DISABLE=1
export ASCEND_GLOBAL_LOG_LEVEL=3

export HCCL_BUFFSIZE=512
export HCCL_EXEC_TIMEOUT=300
export HCCL_CONNECT_TIMEOUT=300
export DATA_PARALLEL_SIZE=8

export WANDB_MODE=online
export WANDB_LOG_DIR="${WANDB_LOG_DIR:-${SHARE_ROOT}}"

# export SWANLAB_MODE=cloud
# export SWANLAB_LOG_DIR="${SHARE_ROOT}"

NPUS_PER_NODE=8
MASTER_ADDR=localhost
# MASTER_ADDR=10.42.27.198
MASTER_PORT=29500
NNODES=1
NODE_RANK=0
WORLD_SIZE=$(($NPUS_PER_NODE * $NNODES))

# 路径配置
CKPT_LOAD_DIR=""  # 随机初始化
CKPT_SAVE_DIR="${CKPT_SAVE_DIR:-${SHARE_ROOT}/sqk_output/checkpoints}"
# DATA_PATH="/home/shiqk/sqk_file/MindSpeed-LLM/dataset/c4-train.00000-of-01024_text_document"
DATA_PREFIX="${DATA_PREFIX:-${SHARE_ROOT}/dataset/c4-train}"
DATA_PATH=$(printf "${DATA_PREFIX}.%05d-of-01024_text_document " $(seq 0 50))
TOKENIZER_PATH="${TOKENIZER_PATH:-${SHARE_ROOT}/model_weights/qwen3-06B-base}"

# 验证路径
if [ ! -d "$CKPT_SAVE_DIR" ]; then
    echo "CKPT_SAVE_DIR ($CKPT_SAVE_DIR) 不存在，正在创建..."
    mkdir -p "$CKPT_SAVE_DIR"
fi
if [ ! -f "$TOKENIZER_PATH/vocab.json" ]; then
    echo "Error: TOKENIZER_PATH ($TOKENIZER_PATH) 下不存在 vocab.json."
    exit 1
fi

# # 检查数据文件
# SAMPLE_BIN="${DATA_PATH}.00000-of-01024_text_document.bin"
# SAMPLE_IDX="${DATA_PATH}.00000-of-01024_text_document.idx"
# if [ ! -f "$SAMPLE_BIN" ] || [ ! -f "$SAMPLE_IDX" ]; then
#     echo "Error: DATA_PATH ($DATA_PATH) 不正确，找不到 $SAMPLE_BIN 或 $SAMPLE_IDX"
#     exit 1
# else
#     echo "数据检查成功，找到 $SAMPLE_BIN 和 $SAMPLE_IDX"
# fi


TP=1
PP=1
MBS=4
GBS=1024
SEQ_LENGTH=2048
TRAIN_ITERS=7000
OPTIMIZER=signsgd
DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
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
    --no-gradient-accumulation-fusion \
    --attention-softmax-in-fp32 \
    --no-masked-softmax-fusion \
    --group-query-attention \
    --num-query-groups 8 \
    --min-lr 1.25e-6 \
    --lr 5e-4 \
    --weight-decay 1e-1 \
    --clip-grad 1.0 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --initial-loss-scale 4096 \
    --no-gradient-accumulation-fusion \
    --no-load-optim \
    --no-load-rng \
    --seed 42 \
    --bf16 \
    --log-memory-to-tensorboard \
    --tensorboard-dir ${WORKSPACE_ROOT}/logs/tensorboard
"

    # --use-distributed-optimizer \

DATA_ARGS="
    --data-path ${DATA_PATH} \
    --split 90,5,5
    --num-workers 16
"

OUTPUT_ARGS="
    --log-interval 1 \
    --save-interval 1000 \
    --eval-interval 1000 \
    --eval-iters 10
"
LOG_ARS="
    --wandb-project yn3-qwen3-06b-mindspeed \
    --wandb-exp-name ${OPTIMIZER}_qwen3_06b_test \
    --wandb-save-dir ${SHARE_ROOT} \
    --tensorboard-log-interval 1 \
    --use-wandb
    "

#     $LOG_ARS \
torchrun $DISTRIBUTED_ARGS "${WORKSPACE_ROOT}/pretrain_gpt.py" \
    $GPT_ARGS \
    $DATA_ARGS \
    $OUTPUT_ARGS \
    --distributed-backend nccl \
    --log-throughput \
    --load "$CKPT_LOAD_DIR" \
    --save "$CKPT_SAVE_DIR" \
    2>&1 | tee "${WORKSPACE_ROOT}/logs/train_mcore_qwen3_0point6b_${OPTIMIZER}.log"
