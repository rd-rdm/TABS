#!/bin/bash
set -euo pipefail

# NODES=(130 131 132 133 134 135 136 137 138 139 140 141 142 143 144 145)
NODES=(198 199 200 201 202 203 204 205)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"

TRAIN_SH="${TRAIN_SH:-${WORKSPACE_ROOT}/tests/0day/qwen3/qwen3-0.6b/train_qwen3_06b_multinode.sh}"

LOG_DIR="${LOG_DIR:-${WORKSPACE_ROOT}/logs}"
mkdir -p "${LOG_DIR}"

for i in "${!NODES[@]}"; do
  n="${NODES[$i]}"
  ip="10.42.27.${n}"
  echo "Launching node ${n} (rank ${i}) ..."
  ssh -o StrictHostKeyChecking=no "${ip}" \
    "env NODE_RANK=${i} bash ${TRAIN_SH}" \
    > "${LOG_DIR}/launcher_node${n}.log" 2>&1 &
done

wait
echo "All nodes launched."
