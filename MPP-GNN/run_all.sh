#!/bin/bash
set -e

# ===== GNNPlus One-Click Runner for Ascend NPU =====
# Usage: bash run_all.sh [NPU_IDS] [CONFIGS]
# Example: bash run_all.sh 0,1 adamW,ball,nadamW,nesterov
# Default: NPU 4,5, all 4 configs

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
DOCKER_ENV_DIR="$SCRIPT_DIR/docker-env"
IMAGE_NAME="zlg-gnnplus:v1"
IMAGE_TAR="$DOCKER_ENV_DIR/zlg-gnnplus-v1.tar.gz"
CONTAINER_NAME="zlg-gnnplus"

NPU_IDS=${1:-0,1}
IFS=',' read -ra NPU_ARR <<< "$NPU_IDS"
NPROC=${#NPU_ARR[@]}

CONFIGS_STR=${2:-adamW,ball,nadamW,nesterov}
IFS=',' read -ra CONFIGS <<< "$CONFIGS_STR"

echo "============================================"
echo "  GNNPlus One-Click Runner"
echo "  NPU devices: $NPU_IDS -- $NPROC cards"
echo "  Configs: ${CONFIGS[*]}"
echo "============================================"

# --- Step 1: Load or build Docker image ---
if ! docker images --format '{{.Repository}}:{{.Tag}}' | grep -q "^${IMAGE_NAME}$"; then
    if [ -f "$IMAGE_TAR" ]; then
        echo "[1/5] Loading Docker image from $IMAGE_TAR ..."
        docker load < "$IMAGE_TAR"
        echo "Image loaded."
    elif [ -f "$DOCKER_ENV_DIR/Dockerfile" ]; then
        echo "[1/5] Building Docker image from Dockerfile (no pre-built image found)..."
        docker build --network host \
            --build-arg http_proxy="${http_proxy:-}" \
            --build-arg https_proxy="${https_proxy:-}" \
            -t "$IMAGE_NAME" "$DOCKER_ENV_DIR"
        echo "Image built."
    else
        echo "ERROR: No image tar or Dockerfile found in $DOCKER_ENV_DIR"
        exit 1
    fi
else
    echo "[1/5] Docker image $IMAGE_NAME already exists, skipping."
fi

# --- Step 2: Start container ---
echo "[2/5] Starting container..."
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true

# System setup
sysctl -w net.ipv4.ip_forward=1 > /dev/null 2>&1 || true
if grep -q "AllowTcpForwarding no" /etc/ssh/sshd_config 2>/dev/null; then
    sed -i 's/^AllowTcpForwarding no/AllowTcpForwarding yes/' /etc/ssh/sshd_config
    sed -i 's/^GatewayPorts no/GatewayPorts yes/' /etc/ssh/sshd_config
    sed -i 's/^PermitTunnel no/PermitTunnel yes/' /etc/ssh/sshd_config
    systemctl restart sshd 2>/dev/null || true
fi

# Create CANN symlink on host if needed
if [ ! -e /usr/local/Ascend/cann-8.5.0 ]; then
    ln -sf /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann-8.5.0 2>/dev/null || true
fi

docker run -d --name "$CONTAINER_NAME" \
    --network host \
    --entrypoint '' \
    -e ASCEND_VISIBLE_DEVICES="$NPU_IDS" \
    -v /usr/local/Ascend:/usr/local/Ascend \
    -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
    -v "$SCRIPT_DIR":/workspace \
    -w /workspace \
    --shm-size=16g \
    "$IMAGE_NAME" \
    sleep infinity

# Create CANN symlink inside container
docker exec "$CONTAINER_NAME" bash -c \
    'ln -sf /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann-8.5.0 2>/dev/null || true'

echo "Container started."

# --- Step 3: Setup Python environment ---
# Check if pre-built venv exists inside the image (/opt/venv)
HAS_PREBUILT=$(docker exec "$CONTAINER_NAME" bash -c '[ -d /opt/venv ] && echo yes || echo no')

if [ "$HAS_PREBUILT" = "yes" ]; then
    echo "[3/5] Using pre-installed Python environment from image."
    VENV_PATH="/opt/venv"
    # Install project in editable mode (project code is on the mount)
    docker exec "$CONTAINER_NAME" bash -c \
        "export PATH=/root/.local/bin:\$PATH && source /opt/venv/bin/activate && pip install -e /workspace 2>&1 | tail -1"
elif [ -d "$SCRIPT_DIR/.venv" ]; then
    echo "[3/5] Python environment (.venv) already exists, skipping."
    VENV_PATH="/workspace/.venv"
    # Ensure uv is available
    docker exec "$CONTAINER_NAME" bash -c \
        'which /root/.local/bin/uv > /dev/null 2>&1 || (curl -LsSf https://astral.sh/uv/install.sh | sh 2>&1 | tail -1)'
else
    echo "[3/5] Setting up Python environment -- this may take 10-15 minutes on first run..."
    VENV_PATH="/workspace/.venv"

    # Install uv
    docker exec "$CONTAINER_NAME" bash -c 'curl -LsSf https://astral.sh/uv/install.sh | sh 2>&1 | tail -1'

    # Create venv
    docker exec "$CONTAINER_NAME" bash -c \
        'export PATH=/root/.local/bin:$PATH && uv venv /workspace/.venv --python 3.10 2>&1 | tail -1'

    run_in_container_setup() {
        docker exec "$CONTAINER_NAME" bash -c \
            "export PATH=/root/.local/bin:\$PATH && source /workspace/.venv/bin/activate && $1"
    }

    # Install core dependencies
    echo "  Installing PyTorch + torch_npu..."
    run_in_container_setup 'uv pip install torch==2.1.0 torchvision==0.16.0 torch_npu==2.1.0.post8 2>&1 | tail -3'

    echo "  Installing PyG + other deps..."
    run_in_container_setup 'uv pip install torch_geometric==2.3.1 "setuptools<70" wheel decorator 2>&1 | tail -3'
    run_in_container_setup 'uv pip install scikit-learn==1.4.0 fsspec rdkit pytorch-lightning yacs torchmetrics networkx tensorboardX ogb wandb matplotlib pandas 2>&1 | tail -3'

    echo "  Compiling PyG extensions from source -- this takes a few minutes..."
    run_in_container_setup 'uv pip install torch_scatter --no-binary torch_scatter --no-build-isolation 2>&1 | tail -3'
    run_in_container_setup 'uv pip install torch_sparse --no-binary torch_sparse --no-build-isolation 2>&1 | tail -3'
    run_in_container_setup 'uv pip install torch_cluster torch_spline_conv --no-binary torch_cluster --no-binary torch_spline_conv --no-build-isolation 2>&1 | tail -3'

    echo "  Installing project..."
    run_in_container_setup 'uv pip install -e /workspace 2>&1 | tail -1'

    echo "Python environment ready."
fi

# Helper: run command inside container with the detected venv
run_in_container() {
    docker exec "$CONTAINER_NAME" bash -c \
        "export PATH=/root/.local/bin:\$PATH && source ${VENV_PATH}/bin/activate && $1"
}

# --- Step 4: Download dataset if not present ---
if [ ! -d "$SCRIPT_DIR/datasets/ogbg_molpcba" ]; then
    echo "[4/5] Downloading ogbg-molpcba dataset..."
    run_in_container 'cd /workspace && python3 -c "
from ogb.graphproppred import PygGraphPropPredDataset
print(\"Downloading ogbg-molpcba...\")
dataset = PygGraphPropPredDataset(name=\"ogbg-molpcba\", root=\"./datasets\")
print(f\"Dataset size: {len(dataset)}\")
print(\"Download complete!\")
" 2>&1'
    echo "Dataset ready."
else
    echo "[4/5] Dataset already exists, skipping."
fi

# --- Step 5: Run experiments ---
echo "[5/5] Running experiments..."
INNER_NPUS=$(seq -s, 0 $((NPROC-1)))

for config in "${CONFIGS[@]}"; do
    echo ""
    echo "  >> Running config: $config -- $(date)"

    # Clean old results
    docker exec "$CONTAINER_NAME" bash -c \
        "rm -rf /workspace/results_${config} /workspace/results_${config}_rank*"

    run_in_container "cd /workspace && \
         export GNNPLUS_SYNC_BN=1 && \
         ASCEND_RT_VISIBLE_DEVICES=$INNER_NPUS \
         torchrun --nproc_per_node=$NPROC --master_port=29500 \
         main.py --cfg configs/gcn/${config}.yaml --repeat 1 2>&1" \
         | tee "$SCRIPT_DIR/log_${config}.txt"

    echo "  >> Config $config done -- $(date)"
done

# --- Generate plots ---
echo ""
echo "Generating plots..."
run_in_container "cd /workspace && python3 draw_test_ap.py 2>&1"

echo ""
echo "============================================"
echo "  All done!"
echo "  Results: $SCRIPT_DIR/results_*/"
echo "  Plot:    $SCRIPT_DIR/optimizer_train_ap_comparison.png"
echo "============================================"

# Stop container
docker stop "$CONTAINER_NAME" > /dev/null 2>&1
docker rm "$CONTAINER_NAME" > /dev/null 2>&1
echo "Container cleaned up."
