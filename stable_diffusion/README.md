# Stable Diffusion v2 Text-to-Image Generation

[← Back to AI Training Algorithm Benchmark Home](../README.md)

## 1. Task Overview

This benchmark adapts the **Stable Diffusion v2** text-to-image generation task from the MLCommons/MLPerf Training suite (reference implementation in `mlcommons/training` under *retired_benchmarks/stable_diffusion*). Models are trained on a specified dataset and evaluated primarily by **time-to-target**—the training time required to reach the target image quality thresholds.

Following the MLPerf Stable Diffusion specification, convergence is reached when the validation set simultaneously achieves **FID ≤ 90** and **CLIP Score ≥ 0.15**, recording the corresponding training time and step count.

The end-to-end pipeline covers:
1. **Data Preparation & Download**: Fetching training and validation splits with format conversion and consistency checks.
2. **Model Training**: Running Stable Diffusion v2 training following the MLPerf architecture and hyperparameters.
3. **Quality Evaluation & Convergence Tracking**: Periodically computing FID and CLIP Score against the official thresholds.
4. **Performance Analysis**: Summarizing time-to-train, throughput, and resource efficiency.

![img](./img/framework.png)

**Figure 1: Overall task workflow**

## 2. Dataset

### 2.1 Training Set: LAION-400M-filtered

Built from the open-source **LAION-400M** image-text dataset (~400M pairs). To balance visual/semantic diversity with compute and storage cost, MLPerf selects a filtered subset (~6.5M pairs in the official spec) consisting of:
1. **RGB images**: Web-crawled with basic quality and license filtering.
2. **Text captions**: Natural-language semantic conditioning prompts for the diffusion model.

### 2.2 Validation Set: MS-COCO 2014 Validation Set

Periodic validation evaluates zero-shot text-to-image generation on ~30,000 image/caption pairs sampled from the MS-COCO 2014 validation set to compute FID and CLIP Score.

**Table 1: Dataset configuration and statistics**

| Dataset | Split | Samples | Type | Notes |
| --- | --- | --- | --- | --- |
| LAION-400M-filtered | Train | ~4M pairs | Image-text pairs | Per MLPerf specification |
| MS-COCO 2014 Val | Validation | ~30K pairs | Image-text pairs | Subset |

## 3. Model Architecture

![img](./img/overview.png)

**Figure 2: Stable Diffusion v2 overall architecture**

This benchmark uses the official MLPerf Stable Diffusion v2 **Latent Diffusion Model (LDM)** consisting of three components:
1. **Text Encoder**: Pretrained **OpenCLIP ViT-H/14** encoding text prompts into semantic embeddings.
2. **VAE**: Maps images between pixel space and a lower-dimensional latent space (8× downsampling factor) to reduce compute cost.
3. **U-Net Denoiser**: ~865M parameters operating in latent space—the primary trainable component.

Under the MLPerf configuration, the text encoder and VAE remain frozen (forward pass only), focusing optimization solely on the U-Net denoiser. During training, random noise is added to latent features at timestep *t* and the U-Net predicts noise using MSE loss. During inference/sampling, a sampler such as DDIM iteratively denoises latent vectors before decoding via the VAE.

![img](./img/train_inference_v4.png)

**Figure 3: Training and sampling pipeline**

## 4. Convergence Criteria

Per the official MLPerf Stable Diffusion standard, convergence requires simultaneously satisfying on the validation set:
1. **FID (Fréchet Inception Distance) ≤ 90**
2. **CLIP Score ≥ 0.15**

- **FID** measures statistical distance between generated and real image distributions using pretrained Inception features (lower is better).
- **CLIP Score** measures text-image semantic alignment via cosine similarity of pretrained CLIP embeddings (higher is better).

## 5. Test Environment

### 5.1 Hardware

**Table 2: Hardware configuration**

| NPU Model | NPU Count | Memory per NPU |
| --- | --- | --- |
| Ascend 910C | 8 | 64 GB |

### 5.2 Software

**Table 3: Software configuration**

| Operating System | NPU Driver Version | PyTorch Version | Torch NPU Version | Python Version |
| --- | --- | --- | --- | --- |
| Huawei Cloud EulerOS 2.0 (aarch64) | 24.1.rc3.3 | 2.1.0 | 2.1.0 | 3.9 |

Recreate the Conda environment with:

```shell
conda env create -f environment_910c.yaml
```

### 5.3 Training Configuration and Hyperparameters

**Table 4: Key hyperparameters**

| Global Batch Size | Single Device Batch Size | Max Learning Rate | Learning Rate Schedule |
| --- | --- | --- | --- |
| 512 | 4 | 6e-5 | Linear |

**Table 5: Evaluated optimizers and settings**

| Optimizer | Betas | Momentum |
| --- | --- | --- |
| AdamW | (0.9, 0.999) | - |
| SignSGD | - | - |
| Muon | (0.9, 0.999) | 0.95 |
| LAMB | (0.9, 0.999) | - |

## 6. Test Results

> **Note**: Exact numbers vary slightly across machines and random seeds; overall trends remain consistent and figures are provided for reference.

### 6.1 Reported Time-to-Target (Historical Record)

**Table 6: Time to reach joint quality thresholds**

> **CLIP Scaling Note**: The [CLIP encoder](ldm/models/clip_encoder.py) returns normalized dot products, the [validation code](ldm/models/diffusion/ddpm.py) averages them, and the [training entry point](main_910.py) defaults to threshold `0.15`. Table 6 preserves the values `15.97`, `15.46`, and `16.11` from the original report; because the scaling factor was not documented there, they cannot be compared directly against `0.15`.

| Optimizer | Training Time | FID | CLIP Score |
| --- | --- | --- | --- |
| AdamW | 1.251 h | 87.71 | 15.97 |
| SignSGD | 1.248 h | 89.43 | 15.46 |
| Muon | 1.117 h | 87.25 | 16.11 |
| LAMB | Did not converge | Did not converge | Did not converge |

### 6.2 Repository Log Audit

The [four training logs in `logs/`](logs/) record validation metrics every 1,000 steps. Filtering for `validation/fid ≤ 90` and `validation/clip ≥ 0.15` at the same step, AdamW first meets both thresholds at step 7,000, Muon and SignSGD at step 8,000, while LAMB has not met them by step 10,000. Because logged FID/CLIP values do not align one-to-one with Table 6, Table 6 timings cannot be paired directly with logged step numbers.

### 6.3 Analysis from Original Report

Muon achieves stronger FID and CLIP Score overall than AdamW—reaching the MLPerf thresholds in comparable or fewer steps with higher sample efficiency and smoother trajectories. SignSGD tracks AdamW closely across most of training, finishing slightly behind Muon.

![img](./img/fig2_metrics_vs_steps.png)

(a) FID and CLIP Score vs. training steps

![img](./img/fig1_throughput_smooth_sampled.png)

(b) Throughput vs. parallel scale

![img](./img/fig4_train_loss_wallclock.png)

(c) Training loss vs. wall-clock time

**Figure 4: Training metrics across steps and wall-clock time**

With 8-NPU DDP and fixed global batch size 512, throughput differences reflect per-step compute cost. AdamW and SignSGD achieve higher throughput than Muon due to Muon's extra step overhead; however, Muon's superior sample efficiency offsets its lower throughput so total time-to-target does not grow proportionally.

Across training-loss wall-clock curves, Muon descends faster and more smoothly, reaching noticeably lower mid-to-late loss than AdamW and SignSGD. SignSGD drops slightly faster early on before converging to a level similar to AdamW.

## 7. How to Run

Run all commands below inside `stable_diffusion/` after verifying storage paths for datasets, checkpoints, and logs.

### Download LAION-400M Subset

1. Download metadata: `bash scripts/datasets/laion400m-download-metadata.sh --output-dir /datasets/laion-400m/metadata`
2. Filter metadata by license: `bash scripts/datasets/laion400m-filter-metadata.sh --input-metadata-dir /datasets/laion-400m/metadata --output-metadata-dir /datasets/laion-400m/metadata-filtered`
3. Download filtered subset: `bash scripts/datasets/laion400m-download-dataset.sh --metadata-dir /datasets/laion-400m/metadata-filtered --output-dir /datasets/laion-400m/webdataset-filtered`
4. Convert images to latent moments: `bash scripts/datasets/laion400m-convert-images-to-moments.sh --input-folder /datasets/laion-400m/webdataset-filtered --output-dir /datasets/laion-400m/webdataset-moments-filtered`

### COCO 2014 Validation Subset

This benchmark uses a fixed random subset of 30,000 image/caption pairs (seed 2023) for FID calculation. Exact validation prompts and FID statistics are also documented in the [MLCommons reference](https://github.com/mlcommons/training/tree/master/retired_benchmarks/stable_diffusion#coco-2014).

1. Download COCO 2014 validation set: `bash scripts/datasets/coco-2014-validation-download.sh --output-dir /datasets/coco2014`
2. Build the 30k validation subset resized to 512×512: `bash scripts/datasets/coco-2014-validation-split-resize.sh --input-images-path /datasets/coco2014/val2014 --input-coco-captions /datasets/coco2014/annotations/captions_val2014.json --output-images-path /datasets/coco2014/val2014_512x512_30k --output-tsv-file /datasets/coco2014/val2014_30k.tsv`
3. Generate FID statistics: `bash scripts/datasets/generate-fid-statistics.sh --dataset-dir /datasets/coco2014/val2014_512x512_30k --output-file /datasets/coco2014/val2014_30k_stats.npz`

### Download Checkpoints

Use the MLCommons R2 Downloader to fetch and verify required checkpoints:

1. **Stable Diffusion** (StabilityAI `512-base-ema.ckpt`; UNet weights are discarded upon loading while VAE and OpenCLIP text embedder weights are retained):

```shell
bash <(curl -s https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh) -d checkpoints/sd https://training.mlcommons-storage.org/metadata/stable-diffusion-sd-checkpoint.uri
```

2. **Inception** (for validation FID computation):

```shell
bash <(curl -s https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh) -d checkpoints/inception https://training.mlcommons-storage.org/metadata/stable-diffusion-inception-checkpoint.uri
```

3. **OpenCLIP ViT-H/14** (for CLIP Score computation):

```shell
bash <(curl -s https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh) -d checkpoints/clip https://training.mlcommons-storage.org/metadata/stable-diffusion-clip-checkpoint.uri
```

### Single-Node Training

```shell
bash ./train_adam.sh direct \
    -n 1 \
    -g 8 \
    -d npu \
    -c configs/train_01x08x08.yaml \
    -k checkpoints/sd/512-base-ema.ckpt
```

Equivalent scripts exist for the other optimizers. Before launching, update dataset paths, checkpoint paths, and `MASTER_ADDR` in `configs/train_01x08x08.yaml` and `train_adam.sh`.
