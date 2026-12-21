#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/train_muon_zero.sh"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPORT_ROOT="${REPORT_ROOT:-${PROJECT_ROOT}/reports/muon_zero}"
ENV_TAR="${ENV_TAR:-${PROJECT_ROOT}/py310.tar.gz}"
ENV_DIR="${ENV_DIR:-/tmp/py310}"
read -r -a NODES <<< "${MUON_ZERO_NODES:?Set MUON_ZERO_NODES to two SSH hostnames or IP addresses}"
if [[ "${#NODES[@]}" -ne 2 ]]; then
  echo "MUON_ZERO_NODES must contain exactly two hosts." >&2
  exit 2
fi
MASTER_ADDR="${MASTER_ADDR:-${NODES[0]}}"
NPUS_PER_NODE="${NPUS_PER_NODE:-8}"
read -r -a CASES <<< "${MUON_ZERO_CASES:-muon_zero_v1 muon_zero_v2 muon_zero_v3}"
RUN_ID="${RUN_ID:-$(date +%Y%m%dT%H%M%S)}"
BASE_PORT="${BASE_PORT:-29821}"
RUN_ROOT="${REPORT_ROOT}/muon_zero_validation/${RUN_ID}"

mkdir -p "${RUN_ROOT}"
printf '%s\n' "${RUN_ID}" > "${REPORT_ROOT}/muon_zero_latest_run_id.txt"

forward_vars=(
  TRAIN_ITERS SEQ_LENGTH MBS GBS NUM_WORKERS LR MIN_LR SEED TP PP CP TP_MODE
  ENABLE_OVERLAP OVERLAP_GRAD OVERLAP_PARAM CHECKPOINT_MODE CHECKPOINT_DIR SAVE_INTERVAL
  DATA_PREFIX TOKENIZER_PATH DATA_ROOT MODEL_ROOT SHARE_ROOT REPORT_ROOT
  MINDSPEED_LLM_ROOT MINDSPEED_ROOT ENV_TAR ENV_DIR
  HCCL_CONNECT_TIMEOUT HCCL_EXEC_TIMEOUT HCCL_BUFFSIZE HCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME
  TASK_QUEUE_ENABLE PTCACHE_DISABLE ASCEND_GLOBAL_LOG_LEVEL
)

launch_case() {
  local case_name="$1"
  local port="$2"
  local case_dir="${RUN_ROOT}/${case_name}"
  local pids=()
  local node_ids=()
  mkdir -p "${case_dir}"
  echo "[muon-zero-launcher] starting ${case_name}, run=${RUN_ID}, port=${port}"

  for rank in "${!NODES[@]}"; do
    local node="${NODES[$rank]}"
    local host="${node}"
    local remote_env=(
      "NODE_RANK=${rank}"
      "NNODES=2"
      "NPUS_PER_NODE=${NPUS_PER_NODE}"
      "MASTER_ADDR=${MASTER_ADDR}"
      "MASTER_PORT=${port}"
      "MUON_ZERO_CASE=${case_name}"
      "RUN_ID=${RUN_ID}"
    )
    local var
    for var in "${forward_vars[@]}"; do
      if [[ -n "${!var+x}" ]]; then
        remote_env+=("${var}=${!var}")
      fi
    done
    local remote_command
    printf -v remote_command '%q ' env "${remote_env[@]}" bash "${TRAIN_SCRIPT}"
    ssh -o BatchMode=yes -o StrictHostKeyChecking=no "${host}" \
      "${remote_command}" \
      > "${case_dir}/launcher_node${rank}.log" 2>&1 &
    pids+=("$!")
    node_ids+=("${node}")
  done

  local failed=0
  for idx in "${!pids[@]}"; do
    if ! wait "${pids[$idx]}"; then
      echo "[muon-zero-launcher] ${case_name} failed on node ${node_ids[$idx]}" >&2
      failed=1
    fi
  done
  if [[ "${failed}" -ne 0 ]]; then
    return 1
  fi
  echo "[muon-zero-launcher] finished ${case_name}"
}

for idx in "${!CASES[@]}"; do
  launch_case "${CASES[$idx]}" "$((BASE_PORT + idx))"
done

echo "[muon-zero-launcher] all cases complete: ${RUN_ROOT}"
