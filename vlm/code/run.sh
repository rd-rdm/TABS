#!/usr/bin/env bash
set -euo pipefail
SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
optimizer=${1:?usage: bash run.sh <adamw|muon|lamb|signsgd> <42|43|44> <run-id>}
seed=${2:?seed required}
run_id=${3:?unique run-id required}
case "$optimizer" in adamw|muon|lamb|signsgd) ;; *) exit 2 ;; esac
case "$seed" in 42|43|44) ;; *) exit 2 ;; esac
[[ -f "$SCRIPT_ROOT/runtime.json" ]] || { echo "Run prepare_runtime.py first" >&2; exit 2; }
: "${MASTER_ADDR:?set the address of the selected eight-NPU node}"
export VLM_FORMAL_SUITE
VLM_FORMAL_SUITE=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["suite"])' "$SCRIPT_ROOT/runtime.json")
export ROOT
ROOT=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["root"])' "$SCRIPT_ROOT/runtime.json")
export OPTIMIZER_IMPL="$optimizer" TRAIN_SEED="$seed"
export GBS=64 MBS=8 TRAIN_ITERS=100000 LR=1e-5 MIN_LR=1e-6 LR_WARMUP_ITERS=100 WEIGHT_DECAY=0.01
export VLM_MODEL_SCALE=qwen2vl2b VLM_USE_CUSTOM_FSDP=1 VLM_LOAD_MODE=finetune SAVE_OPTIM=0
export EVAL_ITERS=8 EVAL_INTERVAL=1000 SAVE_INTERVAL=5000
export VLM_TRAIN_MANIFESTS=32 VLM_VALIDATION_MANIFESTS=8 VLM_IMAGE_RESOLUTION=224
export ADAM_BETA1=0.9 ADAM_BETA2=0.95 ADAM_EPS=1e-8
export MUON_LR_MULT=20 MUON_MOMENTUM=0.95 MUON_NS_STEPS=5 MUON_NESTEROV=1 MUON_WEIGHT_DECAY=0.01
export MUON_ADAM_BETA1=0.9 MUON_ADAM_BETA2=0.95 MUON_ADAM_EPS=1e-8 SIGN_MOMENTUM=0
export LAMB_BETA1=0.9 LAMB_BETA2=0.999 LAMB_EPS=1e-6 LAMB_TRUST_CLIP=10 LAMB_BIAS_CORRECTION=1
export HCCL_OP_EXPANSION_MODE=HOST_TS TORCH_DEVICE_BACKEND_AUTOLOAD=0
exec 9>"$ROOT/vlm_benchmark.lock"
flock -n 9 || { echo "Another benchmark is using this run root" >&2; exit 3; }
bash "$SCRIPT_ROOT/launch_vlm_fsdp3_stage.sh" stage1 "$run_id" "$VLM_FORMAL_SUITE/initial_checkpoint"
