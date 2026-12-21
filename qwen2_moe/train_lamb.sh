#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ROOT/scripts/train.sh" lamb \
    --lr 4e-3 --min-lr 1e-6 --eval-interval 500 \
    --adam-beta1 0.9 --adam-beta2 0.95 --lamb-debias \
    --lamb-clamp-value 0 --lamb-1d-lr-multiplier 0.1
