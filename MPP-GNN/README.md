# MPP-GNN: GCN Optimizer Benchmark on OGBG-molpcba (Ascend NPU)

[← Back to AI Training Algorithm Benchmark Home](../README.md)

## 1. Task Overview

This task evaluates a Graph Convolutional Network (GCN) on multi-label binary classification using the **OGBG-molpcba** dataset, comparing **AdamW**, **NAdamW**, **Nesterov**, and **Heavy Ball** in a multi-NPU distributed environment.

The [GCN config](configs/gcn/adamW.yaml) configures multi-label classification. The [loss function](GNNPlus/loss/multilabel_classification_loss.py) masks missing labels and computes binary cross-entropy via `BCEWithLogitsLoss`. Evaluation compares Average Precision (AP, higher is better) across epochs and at convergence.

## 2. Dataset

**ogbg-molpcba** is from the Open Graph Benchmark (OGB), sampled from PubChem BioAssay.

- Each graph represents a molecule (nodes = atoms, edges = chemical bonds).
- Node features: 9-dimensional (atomic number, chirality, formal charge, etc.).
- Edge features: 3-dimensional (bond type, stereochemistry, conjugation).
- Automatically downloaded on the first run (~2 GB).

![](./images/1.png)
![](./images/2.png)

## 3. Model Architecture

GCN message-passing equation:

$$h_v^l=\sigma\left(\sum_{u \in \mathcal{N}(v) \cup\{v\}} \frac{1}{\sqrt{\hat{d}_u \hat{d}_v}} h_u^{l-1} W^l\right)$$

- 10-layer GCN, hidden dimension 512, mean pooling.
- Batch size 512, 100 epochs, cosine warmup scheduler.
- Distributed training with HCCL backend and `SyncBatchNorm`.

## 4. Optimizer Hyperparameters

| Optimizer | weight_decay | lr | momentum | beta1 | beta2 |
| --- | --- | --- | --- | --- | --- |
| AdamW | 1e-5 | 0.0005 | N/A | 0.9 | 0.999 |
| NAdamW | 1e-5 | 0.001 | N/A | 0.9 | 0.999 |
| Nesterov | 1.29e-7 | 2.5 | 0.9449 | N/A | N/A |
| Heavy Ball (SGDM) | 1e-5 | 0.5 | 0.9 | N/A | N/A |

## 5. One-Click Run

### Requirements

- **Hardware**: Huawei Ascend 910 NPU (at least 2 cards).
- **Software**: Docker, host Ascend Driver + CANN, Ascend Docker Runtime.
- **Network**: Internet access is needed on the first run to download the dataset (and dependencies if building from Dockerfile).

### Quick Start

```bash
# Clone the repository
git clone https://anonymous.4open.science/r/TABS-anonymous.git TABS
cd TABS/MPP-GNN

# Run all 4 optimizers (defaults to NPU 4,5)
bash run_all.sh

# Customize NPU devices and optimizers
bash run_all.sh 0,1 adamW,ball,nadamW,nesterov
```

### Two Deployment Modes

#### Option A: Prebuilt Image (Recommended, Ready to Run)

Place the prebuilt Docker image archive `zlg-gnnplus-v1.tar.gz` into `docker-env/`:

```text
MPP-GNN/docker-env/zlg-gnnplus-v1.tar.gz
```

`run_all.sh` automatically detects and loads this image. All Python dependencies (PyTorch, `torch_npu`, PyG, and extensions) are preinstalled—**no compilation required**.

#### Option B: Build from Dockerfile (Requires Internet, ~15 min first time)

If no image archive is present in `docker-env/`, the script builds the base image from `Dockerfile`, installs all Python dependencies on first run, and compiles PyG extensions from source. Subsequent runs reuse the installed environment.

### Execution Pipeline

`run_all.sh` automates the following steps:

1. **Docker Image**: Loads the prebuilt image or builds from `Dockerfile`.
2. **Container Launch**: Mounts host Ascend drivers and CANN toolkit.
3. **Python Environment**: Checks for installed dependencies and installs them if missing.
4. **Dataset Download**: Automatically downloads `ogbg-molpcba` (~2–3 min first time).
5. **Training**: Runs all 4 optimizer configs sequentially and generates results and comparison plots.

### Outputs

- `results_adamW/`, `results_ball/`, `results_nadamW/`, `results_nesterov/` — training outputs
- `log_*.txt` — training logs
- `optimizer_train_ap_comparison.png` — AP comparison plot

## 6. Project Structure

```text
MPP-GNN/
├── run_all.sh              # One-click runner script
├── main.py                 # Training entry point
├── draw_test_ap.py         # Result visualization
├── setup.py                # Package installation config
├── docker-env/
│   ├── Dockerfile          # Docker image definition (Option B)
│   └── zlg-gnnplus-v1.tar.gz  # Prebuilt image (Option A, user-supplied)
├── configs/gcn/            # Optimizer config files
│   ├── adamW.yaml
│   ├── ball.yaml
│   ├── nadamW.yaml
│   └── nesterov.yaml
├── GNNPlus/                # Core model code
│   ├── encoder/            # Node/edge encoders
│   ├── layer/              # GCN layer implementations
│   ├── optimizer/          # Custom optimizers
│   ├── train/              # Training loop
│   └── ...
├── images/                 # Documentation images
└── unittests/              # Unit tests
```

## 7. Test Results

![AP comparison across four optimizers](./images/4.png)

- **AdamW**: Best overall, stabilizing at AP ~0.27 with smooth convergence.
- **Heavy Ball**: Higher early oscillation, stabilizing at AP ~0.26.
- **Nesterov**: Fast convergence, performance close to AdamW.
- **NAdamW**: Slowest improvement and lowest final AP.

## 8. Technical Details

- Built on [GraphGym](https://github.com/snap-stanford/GraphGym) (PyG integration).
- Distributed training via `torchrun` + HCCL backend.
- NPU adaptation via `torch_npu` + `transfer_to_npu`.
- PyG extensions (`torch_scatter`, `torch_sparse`, `torch_cluster`) compiled from source for `aarch64`.
- Only rank 0 writes outputs to avoid multi-NPU write conflicts.

### Dependency Versions

| Package | Version |
| --- | --- |
| torch | 2.1.0 |
| torchvision | 0.16.0 |
| torch_npu | 2.1.0.post8 |
| torch_geometric | 2.3.1 |
| scikit-learn | 1.4.0 |
| CANN | 8.x |
