#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ROOT/scripts/train.sh" muon \
    --lr 8e-4 --min-lr 1.25e-7 --eval-interval 100 \
    --adam-beta1 0.9 --adam-beta2 0.95 --muon-momentum 0.95 \
    --muon-zeropower-mode ns --muon-ns-steps 5 --muon-ns-compute-dtype bf16 \
    --no-muon-ns-fused-qkv --muon-tp-mode duplicated
