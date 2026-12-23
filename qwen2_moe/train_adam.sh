#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ROOT/scripts/train.sh" adam \
    --lr 8e-4 --min-lr 1.25e-7 --eval-interval 100 \
    --adam-beta1 0.9 --adam-beta2 0.95
