#!/usr/bin/env bash
set -euo pipefail
ROOT=/storage/home/maysh/vlm_c4_fsdp3
SUITE="$ROOT/comparisons/formal_s1_gbs64_100k_parallel_20260919_v2"
PYTHON=/mnt/liuyx_data/miniconda/envs/cosmos3/bin/python
optimizer=${1:?optimizer required}
case "$optimizer" in
  adamw) node=181 ;;
  muon) node=154 ;;
  signsgd) node=163 ;;
  lamb) node=132 ;;
  *) exit 10 ;;
esac
[[ " $(hostname -I) " == *" 10.1.0.$node "* ]] || exit 10
exec 9>"$ROOT/formal_comparison_${node}.lock"
flock -n 9 || exit 11
STATE="$SUITE/$optimizer.status"
export ROOT TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLM_FORMAL_SUITE="$SUITE"
export HCCL_OP_EXPANSION_MODE=HOST_TS
export GBS=64 MBS=8 MASTER_ADDR=10.1.0.$node MASTER_PORT=6110
export VLM_MODEL_SCALE=qwen2vl2b VLM_USE_CUSTOM_FSDP=1 VLM_LOAD_MODE=finetune SAVE_OPTIM=0
export TRAIN_ITERS=100000 LR=1e-5 MIN_LR=1e-6 LR_WARMUP_ITERS=100 WEIGHT_DECAY=0.01
export EVAL_ITERS=8 EVAL_INTERVAL=1000 SAVE_INTERVAL=5000
export VLM_TRAIN_MANIFESTS=32 VLM_VALIDATION_MANIFESTS=8 VLM_IMAGE_RESOLUTION=224
export ADAM_BETA1=0.9 ADAM_BETA2=0.95 ADAM_EPS=1e-8
export MUON_LR_MULT=20 MUON_MOMENTUM=0.95 MUON_NS_STEPS=5 MUON_NESTEROV=1
export MUON_WEIGHT_DECAY=0.01 MUON_ADAM_BETA1=0.9 MUON_ADAM_BETA2=0.95 MUON_ADAM_EPS=1e-8
export SIGN_MOMENTUM=0
export LAMB_BETA1=0.9 LAMB_BETA2=0.999 LAMB_EPS=1e-6 LAMB_TRUST_CLIP=10 LAMB_BIAS_CORRECTION=1
current=none
status() {
  printf 'phase=%s\npid=%s\nrun=%s\nnode=%s\nupdated_at=%s\n' "$1" "$$" "$current" "$MASTER_ADDR" "$(date -Is)" >"$STATE.tmp"
  mv "$STATE.tmp" "$STATE"
}
trap 'status failed' ERR
trap 'status interrupted; exit 130' INT TERM
wait_empty() {
  while true; do
    [[ ! -e "$SUITE/STOP" ]] || { status stopped; exit 0; }
    rc=0
    "$PYTHON" -c 'import re,subprocess,sys; s=subprocess.check_output(["npu-smi","info"],text=True,timeout=30); sys.exit(77 if re.search(r"\|\s*\d+\s+\d+\s*\|\s*\d+\s*\|",s) else 0)' || rc=$?
    case "$rc" in
      0) return ;;
      77) status waiting_nodes; sleep 120 ;;
      *) status failed; exit "$rc" ;;
    esac
  done
}
mapfile -t trials < <("$PYTHON" -c 'import json,os,sys; from pathlib import Path; p=json.loads((Path(os.environ["VLM_FORMAL_SUITE"])/"protocol.json").read_text()); [print(t["seed"],t["optimizer"],t["run_id"]) for t in p["runs"] if t["optimizer"] == sys.argv[1]]' "$optimizer")
[[ "${#trials[@]}" == 3 ]] || exit 12
for trial in "${trials[@]}"; do
  read -r TRAIN_SEED OPTIMIZER_IMPL current <<< "$trial"
  export TRAIN_SEED OPTIMIZER_IMPL
  wait_empty
  status preflight
  flock "$SUITE/preflight.lock" "$PYTHON" "$SUITE/code/formal_100k.py" preflight
  [[ ! -e "$SUITE/STOP" ]] || { status stopped; exit 0; }
  status running
  start=$(date +%s)
  bash "$SUITE/code/launch_vlm_fsdp3_stage.sh" stage1 "$current" "$SUITE/initial_checkpoint"
  printf '%s\n' "$(($(date +%s) - start))" >"$ROOT/runs/$current/wall_seconds.txt"
  status auditing
  (
    flock -x 8
    "$PYTHON" "$SUITE/code/formal_100k.py" audit "$current"
    "$PYTHON" "$SUITE/code/formal_100k.py" report
  ) 8>"$SUITE/report.lock"
  sleep 15
done
status complete
