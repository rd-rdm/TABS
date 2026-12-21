# Qwen2 MoE 7B A1.5B, 8 nodes x 8 NPUs.
MODEL_ARGS=(
    --use-mcore-models
    --num-layers 28 --hidden-size 2048 --ffn-hidden-size 11008
    --num-attention-heads 16 --group-query-attention --num-query-groups 4
    --max-position-embeddings 4096 --seq-length 4096
    --position-embedding-type rope --rotary-base 1000000
    --normalization RMSNorm --swiglu --attention-softmax-in-fp32
    --untie-embeddings-and-output-weights --disable-bias-linear --add-qkv-bias
    --make-vocab-size-divisible-by 1 --padded-vocab-size 151936
    --tokenizer-type PretrainedFromHF --tokenizer-name-or-path "$TOKENIZER_PATH"
    --num-experts 56 --moe-router-topk 1 --moe-intermediate-size 1152
    --n-shared-experts 2 --shared-expert-gate
    --moe-router-load-balancing-type softmax_topk --moe-aux-loss-coeff 0.001
    --moe-token-dispatcher-type alltoall --moe-grouped-gemm
    --moe-permutation-async-comm --use-fused-moe-token-permute-and-unpermute
)

PARALLEL_ARGS=(
    --tensor-model-parallel-size 2 --pipeline-model-parallel-size 1
    --expert-model-parallel-size 4 --context-parallel-size 1
    --context-parallel-algo ulysses_cp_algo --sequence-parallel
    --use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather
    --disable-gloo-group --distributed-backend nccl --no-shared-storage
    --no-gradient-accumulation-fusion --no-masked-softmax-fusion
    --use-flash-attn --use-fused-rotary-pos-emb --use-rotary-position-embeddings
    --use-fused-swiglu --use-fused-rmsnorm
)

TRAIN_ARGS=(
    --micro-batch-size 4 --global-batch-size 512 --train-iters 4769
    --lr-decay-style cosine --lr-warmup-fraction 0.01
    --weight-decay 0.1 --clip-grad 1.0 --seed 42 --bf16
    --split 90,10,0 --num-workers 16
    --eval-iters 10 --save-interval 4769 --no-load-optim --no-load-rng
    --log-interval 1 --log-throughput
)
