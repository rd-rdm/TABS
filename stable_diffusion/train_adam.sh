#!/bin/bash

# Unified training script for Stable Diffusion NPU/GPU training
# Supports: direct run, SLURM sbatch, SLURM srun, container modes

# set -e
set -euo pipefail

# Default configuration
: "${NUM_NODES:=1}"
: "${GPUS_PER_NODE:=8}"
: "${WALLTIME:=04:00:00}"
: "${CONFIG:=/configs/train_512_latents.yaml}"
: "${CHECKPOINT:=/checkpoint/512-base-ema.ckpt}"
: "${RESULTS_DIR:=/results}"
: "${JOB_NAME:=mlperf_sd}"
: "${DEVICE:=auto}"
: "${PRECISION:=32}"
: "${MAX_EPOCHS:=100}"
: "${NPU_DEVICES:=0,1,2,3,4,5,6,7}"

# SLURM specific defaults
: "${ACCOUNT:=account}"
: "${PARTITION:=partition}"
: "${CONTAINER_IMAGE:=}"

# Dataset paths
: "${LAION_400M:=/sd_data/laion-400m}"
: "${COCO:=/sd_data/coco2014}"
: "${CKPT_DIR:=./checkpoints}"
: "${HF_HOME_DIR:=/huggingface}"
: "${MASTER_ADDR:=localhost}"
: "${MASTER_PORT:=2025}"
: "${FID_THRESHOLD:=}"
: "${CLIP_THRESHOLD:=}"

# Runtime mode
MODE="direct"  # direct, sbatch, srun, container

show_help() {
    cat << EOF
Unified Stable Diffusion Training Script

Usage: $0 [OPTIONS] [MODE]

MODES:
    direct      Run training directly (default)
    sbatch      Submit SLURM batch job
    srun        Run with SLURM srun
    container   Run in container mode

TRAINING OPTIONS:
    -n, --num-nodes NUM         Number of nodes (default: $NUM_NODES)
    -g, --gpus-per-node NUM     GPUs per node (default: $GPUS_PER_NODE)
    -c, --config FILE           Training config file (default: $CONFIG)
    -k, --checkpoint FILE       Model checkpoint (default: $CHECKPOINT)
    -r, --results-dir DIR       Results directory (default: $RESULTS_DIR)
    -d, --device DEVICE         Device type: auto/cpu/cuda/npu (default: $DEVICE)
    -p, --precision PREC        Precision: 16/32/bf16 (default: $PRECISION)
    -e, --max-epochs NUM        Maximum epochs (default: $MAX_EPOCHS)
    --fid-threshold NUM         FID threshold for early stopping
    --clip-threshold NUM        CLIP threshold for early stopping

SLURM OPTIONS:
    -a, --account ACCOUNT       SLURM account (default: $ACCOUNT)
    --partition PARTITION       SLURM partition (default: $PARTITION)
    -t, --walltime TIME         Wall time limit (default: $WALLTIME)
    -j, --job-name NAME         Job name (default: $JOB_NAME)

CONTAINER OPTIONS:
    --container IMAGE           Container image name
    --laion-path PATH           LAION 400M dataset path (default: $LAION_400M)
    --coco-path PATH            COCO dataset path (default: $COCO)
    --ckpt-path PATH            Checkpoint directory (default: $CKPT_DIR)
    --hf-home PATH              HuggingFace home (default: $HF_HOME_DIR)

EXAMPLES:
    # Direct run on single node
    $0 direct -n 1 -g 8 -c configs/train_01x08x08.yaml

    # Submit SLURM job
    $0 sbatch -n 32 -g 8 -a my_account -p gpu_partition

    # Run with SLURM srun
    $0 srun -n 4 -g 8

    # Container mode
    $0 container --container mlperf/stable_diffusion
EOF
}

# Logging (created per run)
LOG_FILE=""
init_logging() {
    local ts
    ts=$(date +%Y%m%d_%H%M%S)
    local log_dir="${RESULTS_DIR}/logs"
    mkdir -p "$log_dir"
    LOG_FILE="${log_dir}/${JOB_NAME}_${ts}.log"
    export PYTHONUNBUFFERED=1
    set -o pipefail
    exec > >(tee -a "$LOG_FILE") 2>&1
    ln -sf "$LOG_FILE" "${log_dir}/latest.log"

    echo "[log] Writing all output to: $LOG_FILE"
}


# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_help
            exit 0
            ;;
        --npu-devices)
            NPU_DEVICES="$2"
            shift 2
            ;;
        -n|--num-nodes)
            NUM_NODES="$2"
            shift 2
            ;;
        -g|--gpus-per-node)
            GPUS_PER_NODE="$2"
            shift 2
            ;;
        -c|--config)
            CONFIG="$2"
            shift 2
            ;;
        -k|--checkpoint)
            CHECKPOINT="$2"
            shift 2
            ;;
        -r|--results-dir)
            RESULTS_DIR="$2"
            shift 2
            ;;
        -d|--device)
            DEVICE="$2"
            shift 2
            ;;
        -p|--precision)
            PRECISION="$2"
            shift 2
            ;;
        -e|--max-epochs)
            MAX_EPOCHS="$2"
            shift 2
            ;;
        --fid-threshold)
            FID_THRESHOLD="$2"
            shift 2
            ;;
        --clip-threshold)
            CLIP_THRESHOLD="$2"
            shift 2
            ;;
        -a|--account)
            ACCOUNT="$2"
            shift 2
            ;;
        --partition)
            PARTITION="$2"
            shift 2
            ;;
        -t|--walltime)
            WALLTIME="$2"
            shift 2
            ;;
        -j|--job-name)
            JOB_NAME="$2"
            shift 2
            ;;
        --container)
            CONTAINER_IMAGE="$2"
            shift 2
            ;;
        --laion-path)
            LAION_400M="$2"
            shift 2
            ;;
        --coco-path)
            COCO="$2"
            shift 2
            ;;
        --ckpt-path)
            CKPT_DIR="$2"
            shift 2
            ;;
        --hf-home)
            HF_HOME_DIR="$2"
            shift 2
            ;;
        direct|sbatch|srun|container)
            MODE="$1"
            shift
            ;;
        *)
            echo "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

# Prepare training command
prepare_training_cmd() {
    local cmd="python main_910.py"
    
    # Basic arguments
    cmd="$cmd --device $DEVICE"
    cmd="$cmd --precision $PRECISION"
    cmd="$cmd --max_epochs $MAX_EPOCHS"
    cmd="$cmd --num_gpus $GPUS_PER_NODE"
    cmd="$cmd --logdir $RESULTS_DIR"
    cmd="$cmd -b $CONFIG"
    cmd="$cmd --coco-path $COCO"
    cmd="$cmd --laion-path $LAION_400M"
    
    if [[ -n "$CHECKPOINT" ]]; then
        cmd="$cmd --ckpt $CHECKPOINT"
    fi
    
    if [[ -n "$FID_THRESHOLD" ]]; then
        cmd="$cmd --fid_threshold $FID_THRESHOLD"
    fi
    
    if [[ -n "$CLIP_THRESHOLD" ]]; then
        cmd="$cmd --clip_threshold $CLIP_THRESHOLD"
    fi
    
    # Distributed training setup
    if [[ $NUM_NODES -gt 1 ]] || [[ $GPUS_PER_NODE -gt 1 ]]; then
        local world_size=$((NUM_NODES * GPUS_PER_NODE))
        cmd="$cmd --distributed_backend nccl"
        
        # Set environment variables for distributed training
        export WORLD_SIZE=$world_size
        export MASTER_ADDR=${MASTER_ADDR:-$(hostname)}
        export MASTER_PORT=${MASTER_PORT:-29500}
    fi
    
    echo "$cmd"
}

# Set up environment
setup_environment() {
    export HF_DATASETS_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    export DIFFUSERS_OFFLINE=1
    export HF_HOME=${HF_HOME_DIR}
    export MASTER_ADDR=${MASTER_ADDR}
    export MASTER_PORT=${MASTER_PORT}
    export HF_ENDPOINT=https://hf-mirror.com
    export HF_HUB_CACHE=./huggingface

    
    # Create results directory
    mkdir -p "$RESULTS_DIR"
}

# Run training with timing
run_training() {
    init_logging   # <<< 新增：训练一开始就接管所有输出
    local start_time=$(date +%s)
    local start_fmt=$(date +%Y-%m-%d\ %r)
    
    echo "=========================================="
    echo "STARTING TRAINING AT $start_fmt"
    echo "Mode: $MODE"
    echo "Nodes: $NUM_NODES"
    echo "GPUs per node: $GPUS_PER_NODE"
    echo "Device: $DEVICE"
    echo "Config: $CONFIG"
    echo "Results: $RESULTS_DIR"
    echo "COCO Datadir: $COCO"
    echo "LAION_400M Datadir: $LAION_400M"

    echo "=========================================="
    
    setup_environment
    
    train_args=(main_910.py
        --device "$DEVICE"
        --precision "$PRECISION"
        --max_epochs "$MAX_EPOCHS"
        --num_gpus "$GPUS_PER_NODE"
        --logdir "$RESULTS_DIR"
        --validation_step_interval "1000"
        --train_log_interval "1"
        --accumulate_grad_batches "16"
        -b "$CONFIG"
        --distributed_backend nccl
    )
    [[ -n "$CHECKPOINT" ]] && train_args+=(--ckpt "$CHECKPOINT")
    # [[ -n "$FID_THRESHOLD" ]] && train_args+=(--fid_threshold "$FID_THRESHOLD")
    # [[ -n "$CLIP_THRESHOLD" ]] && train_args+=(--clip_threshold "$CLIP_THRESHOLD")
    [[ -n "${FID_THRESHOLD:-}" ]] && train_args+=(--fid_threshold "$FID_THRESHOLD")
    [[ -n "${CLIP_THRESHOLD:-}" ]] && train_args+=(--clip_threshold "$CLIP_THRESHOLD")

    echo "Executing: python ${train_args[*]}"

    export ASCEND_LAUNCH_BLOCKING=1
    export ASCEND_RT_VISIBLE_DEVICES=${NPU_DEVICES}
    export HCCL_CONNECT_TIMEOUT=7200
    export HCCL_EXEC_TIMEOUT=28800
    if [[ $NUM_NODES -gt 1 ]] || [[ $GPUS_PER_NODE -gt 1 ]]; then
        if command -v torchrun &> /dev/null; then
            echo "Using torchrun distributed launcher"
            torchrun \
                --nnodes=$NUM_NODES \
                --nproc_per_node=$GPUS_PER_NODE \
                --rdzv_id=100 \
                --rdzv_backend=c10d \
                --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
                "${train_args[@]}"
        else
            echo "Using python -m torch.distributed.launch (torchrun not found)"
            python -m torch.distributed.launch \
                --nnodes=$NUM_NODES \
                --nproc_per_node=$GPUS_PER_NODE \
                --master_addr=${MASTER_ADDR} \
                --master_port=${MASTER_PORT} \
                "${train_args[@]}"
        fi
    else
        python "${train_args[@]}"
    fi
    
    # End timing
    local end_time=$(date +%s)
    local end_fmt=$(date +%Y-%m-%d\ %r)
    local runtime=$((end_time - start_time))
    
    echo "=========================================="
    echo "TRAINING COMPLETED AT $end_fmt"
    echo "Runtime: ${runtime}s"
    echo "RESULT,stable_diffusion,$runtime,$USER,$start_fmt"
    echo "=========================================="
}

# Container mode
run_container() {
    if [[ -z "$CONTAINER_IMAGE" ]]; then
        echo "Error: Container image not specified"
        exit 1
    fi
    
    local mounts="${PWD}:/workdir"
    mounts="$mounts,${LAION_400M}:/laion-400m"
    mounts="$mounts,${COCO}:/coco2014"
    mounts="$mounts,${RESULTS_DIR}:/results"
    mounts="$mounts,${CKPT_DIR}:/checkpoints"
    mounts="$mounts,${HF_HOME_DIR}:/huggingface"
    
    local container_cmd
    if command -v singularity &> /dev/null; then
        container_cmd="singularity exec --nv --bind $mounts $CONTAINER_IMAGE"
    elif command -v docker &> /dev/null; then
        container_cmd="docker run --gpus all --rm -it -v ${mounts//,/ -v } $CONTAINER_IMAGE"
    else
        echo "Error: Neither singularity nor docker available"
        exit 1
    fi
    
    $container_cmd bash -lc "cd /workdir; \
        $(declare -f init_logging setup_environment prepare_training_cmd run_training); \
        run_training"

}

# SLURM sbatch mode
run_sbatch() {
    local suffix=$(date +%s)
    local config_name=$(basename "$CONFIG" .yaml)
    local job_name="${JOB_NAME}_${config_name}_${suffix}"
    local log_dir="./logs"
    
    mkdir -p "$log_dir"
    
    # Create temporary script
    local temp_script=$(mktemp)
    cat > "$temp_script" << EOF
#!/bin/bash
#SBATCH --account=${ACCOUNT}
#SBATCH --partition=${PARTITION}
#SBATCH --job-name=${job_name}
#SBATCH --nodes=${NUM_NODES}
#SBATCH --ntasks-per-node=${GPUS_PER_NODE}
#SBATCH --time=${WALLTIME}
#SBATCH --output=${log_dir}/%A_${job_name}.out
#SBATCH --error=${log_dir}/%A_${job_name}.err

mkdir -p "${RESULTS_DIR}/logs"

$(declare -p NUM_NODES GPUS_PER_NODE CONFIG CHECKPOINT RESULTS_DIR DEVICE PRECISION MAX_EPOCHS FID_THRESHOLD CLIP_THRESHOLD)

$(declare -f init_logging setup_environment prepare_training_cmd run_training)


run_training
EOF
    
    echo "Submitting SLURM job: $job_name"
    sbatch "$temp_script"
    rm "$temp_script"
}

# SLURM srun mode
run_srun() {
    if [[ -n "$CONTAINER_IMAGE" ]]; then
        srun \
            --container-image="$CONTAINER_IMAGE" \
            --container-mounts="${PWD}:/workdir,${RESULTS_DIR}:/results" \
            --container-workdir="/workdir" \
            --ntasks-per-node="$GPUS_PER_NODE" \
            --nodes="$NUM_NODES" \
            bash -c "$(declare -f init_logging setup_environment prepare_training_cmd run_training); run_training"
    else
        srun \
            --ntasks-per-node="$GPUS_PER_NODE" \
            --nodes="$NUM_NODES" \
            bash -c "$(declare -f init_logging setup_environment prepare_training_cmd run_training); run_training"

    fi
}

# Main execution
case "$MODE" in
    direct)
        run_training
        ;;
    sbatch)
        run_sbatch
        ;;
    srun)
        run_srun
        ;;
    container)
        run_container
        ;;
    *)
        echo "Unknown mode: $MODE"
        show_help
        exit 1
        ;;
esac