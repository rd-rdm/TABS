#!/bin/bash
set -euo pipefail
NODE="${1:-142}"
IP="10.42.25.${NODE}"
PRETRAIN_SH="/home/liuyx/Share/MindSpeed-LLM/tests/0day/qwen3/qwen3-0.6b/pretrain_qwen3_0point6b_4K_ptd.sh"
LOG="/home/liuyx/Share/MindSpeed-LLM/logs/pretrain_node${NODE}.log"

ssh -o StrictHostKeyChecking=no "${IP}" "bash -lc '
  export PYTHONPATH=/home/liuyx/Share/MindSpeed-LLM:/home/liuyx/Share/MindSpeed:\$PYTHONPATH
  export PATH=/tmp/py310/bin:\$PATH
  nohup bash ${PRETRAIN_SH} > ${LOG} 2>&1 < /dev/null &
  echo PID=\$!
'"
echo "Started on ${NODE}. log=${LOG}"
