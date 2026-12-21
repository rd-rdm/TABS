#!/bin/bash
set -euo pipefail

NODES_STR="${NODES_STR:-199 200 201 202 203 204 205 207}"
read -r -a NODES <<< "${NODES_STR}"

if [ "${#NODES[@]}" -eq 0 ]; then
  echo "Error: NODES_STR is empty" >&2
  exit 1
fi

IP_PREFIX="${IP_PREFIX:-10.42.27}"
MASTER_PORT="${MASTER_PORT:-6044}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
SHARE_ROOT="${SHARE_ROOT:-$(dirname "${WORKSPACE_ROOT}")}"
MINDSPEED_ROOT="${MINDSPEED_ROOT:-${SHARE_ROOT}/MindSpeed}"
TRAIN_SH="${TRAIN_SH:-${WORKSPACE_ROOT}/tests/0day/qwen3/qwen3-30b-a3b/train_qwen3_30b_a3b_multinode_lamb_throughput.sh}"

if [ ! -f "${TRAIN_SH}" ]; then
  echo "Error: training script not found at ${TRAIN_SH}" >&2
  exit 1
fi

MASTER_ADDR="${MASTER_ADDR:-${IP_PREFIX}.${NODES[0]}}"
NNODES="${#NODES[@]}"

LOG_DIR="${LOG_DIR:-${WORKSPACE_ROOT}/logs/lamb_throughput}"
LAUNCHER_LOG_DIR="${LOG_DIR}/launchers/qwen3_30b_a3b_lamb_throughput"
mkdir -p "${LAUNCHER_LOG_DIR}"

for i in "${!NODES[@]}"; do
  n="${NODES[$i]}"
  ip="${IP_PREFIX}.${n}"
  launcher_log="${LAUNCHER_LOG_DIR}/launcher_node${n}.log"
  remote_env=(
    "NODE_RANK=${i}"
    "NNODES=${NNODES}"
    "MASTER_ADDR=${MASTER_ADDR}"
    "MASTER_PORT=${MASTER_PORT}"
    "WORKSPACE_ROOT=${WORKSPACE_ROOT}"
    "SHARE_ROOT=${SHARE_ROOT}"
    "MINDSPEED_ROOT=${MINDSPEED_ROOT}"
  )

  for optional_var in ENV_DIR ENV_TAR LOG_DIR CKPT_LOAD_DIR CKPT_SAVE_DIR DATA_PREFIX DATA_SHARD_START DATA_SHARD_END TOKENIZER_PATH TP PP EP CP MBS GBS SEQ_LENGTH TRAIN_ITERS VPP CP_TYPE ROUTER_BALANCING_TYPE LR MIN_LR LAMB_CLAMP_VALUE ENABLE_LAMB_ADAM ENABLE_LAMB_DEBIAS ENABLE_MOE_A2A_OVERLAP ENABLE_MOE_TP_EXTEND_EP ENABLE_FUSED_MOE_PERMUTE ENABLE_OVERLAP_GRAD_REDUCE ENABLE_OVERLAP_PARAM_GATHER ENABLE_SEQUENCE_PARALLEL ENABLE_RESET_BUCKET_GROUP_ORDER ENABLE_REUSE_FP32_PARAM MOE_TOKEN_DISPATCHER_TYPE HCCL_CONNECT_TIMEOUT CUDA_DEVICE_MAX_CONNECTIONS PYTORCH_NPU_ALLOC_CONF HCCL_ALGO HCCL_BUFFSIZE TASK_QUEUE_ENABLE CPU_AFFINITY_CONF NPU_ASD_ENABLE; do
    if [ -n "${!optional_var:-}" ]; then
      remote_env+=( "${optional_var}=${!optional_var}" )
    fi
  done

  printf -v remote_env_str '%q ' "${remote_env[@]}"

  echo "Launching lamb throughput node ${n} (rank ${i}) ..."
  ssh -o StrictHostKeyChecking=no "${ip}" \
    "env ${remote_env_str} nohup bash '${TRAIN_SH}' > /dev/null 2>&1 < /dev/null & echo PID=\$!" \
    > "${launcher_log}" 2>&1 &
done

wait
echo "Submitted ${NNODES} lamb throughput nodes."
echo "Launcher logs: ${LAUNCHER_LOG_DIR}"
echo "Training logs: ${LOG_DIR}/train_qwen3_30b_a3b_lamb_throughput_rank<rank>.log"
