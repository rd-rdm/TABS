#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
base_port="${MASTER_PORT:-29503}"
if [[ ! "$base_port" =~ ^[1-9][0-9]{0,4}$ ]] || (( base_port > 65532 )); then
    echo "MASTER_PORT must be between 1 and 65532 for four consecutive ports." >&2
    exit 2
fi

failed=()
optimizers=(adam muon signsgd lamb)
for i in "${!optimizers[@]}"; do
    optimizer="${optimizers[i]}"
    # A late worker from an earlier stage must not join the next rendezvous.
    port=$((base_port + i))
    echo "[pipeline] Starting $optimizer on port $port"
    if MASTER_PORT="$port" bash "$ROOT/train_$optimizer.sh"; then
        echo "[pipeline] Finished $optimizer"
    else
        status=$?
        failed+=("$optimizer:$status")
        echo "[pipeline] $optimizer failed (exit $status), continuing." >&2
    fi
done

if (( ${#failed[@]} )); then
    echo "[pipeline] Failed stages: ${failed[*]}" >&2
    exit 1
fi
echo "[pipeline] All four stages completed."
