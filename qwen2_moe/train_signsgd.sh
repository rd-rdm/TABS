#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ROOT/scripts/train.sh" signsgd \
    --lr 1e-4 --min-lr 2.5e-8 --eval-interval 100 \
    --sgd-momentum 0.9 --signsgd-momentum-type sign
