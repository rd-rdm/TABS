# ResNet-50 Image Classification on ImageNet-1K

[← Back to AI Training Algorithm Benchmark Home](../README.md)

This task evaluates **ResNet-50** on the **ImageNet-1K** dataset using **PyTorch**. The goal is to train the model and measure **Top-1 Accuracy** and **Top-5 Accuracy** to assess performance and convergence behavior on large-scale image classification.

## 1. Dataset

### 1.1 Training Set: ImageNet-1K Train
- **Number of images**: 1,281,167
- **Number of classes**: 1,000
- **Images per class**: ~1,000 images per class
- **Description**: RGB natural images of varying resolutions with basic quality filtering, covering objects, animals, scenes, and other categories for supervised image classification.

### 1.2 Validation Set: ImageNet-1K Val
- **Number of images**: 50,000
- **Number of classes**: 1,000
- **Images per class**: 50 images per class
- **Description**: Used for periodic evaluation during training to compute **Top-1** and **Top-5 Accuracy**.

## 2. Model Architecture

This benchmark uses **ResNet-50**, a member of the **Residual Network (ResNet)** family designed to alleviate vanishing gradients in deep neural networks. Its core architecture consists of an initial convolution layer, four stages of residual blocks, and a final classification layer.

During the forward pass, the model extracts visual features and is optimized with cross-entropy loss. During inference, it processes inputs through stacked residual blocks to compute class probabilities.

## 3. Hardware Configuration

| Hardware | Specification |
| --- | --- |
| **Server Model** | BMS-001 (based on Huawei Atlas series servers) |
| **NPU Model** | Ascend 910, 64 GB memory per NPU |
| **CPU Model** | ARM-based processor (aarch64) |
| **CPU Architecture** | Arm (aarch64) |

## 4. Software Configuration

| Software | Specification |
| --- | --- |
| **Operating System** | Huawei Cloud EulerOS 2.0 (aarch64) |
| **NPU Driver Version** | 24.1.rc3.3 |
| **PyTorch Version** | 2.1.0 |
| **Torch NPU Version** | 2.1.0 |
| **Python Version** | 3.9 |

## 5. Training Configuration and Hyperparameters

| Hyperparameter | Historical Experiment Config | Dual-NPU Script Args (NAdamW Branch) |
| --- | ---: | ---: |
| Batch size | 256 | 1028 |
| Data loader workers | 16 | 16 |
| Weight decay | 1.0e-05 | 1.0e-04 |
| Learning rate warmup epochs | 4 | 8 |
| Label smoothing | 0.1 | 0.1 |

## 6. How to Run

On a node configured with Ascend, PyTorch, and Apex, launch [single-NPU SGD training](pytorch_resnet50_apex.py) from the repository root. Replace `/data/imagenet` with the directory containing `train/` and `val/`, and select the appropriate device index. The example below uses the batch size and learning rate from the [single-NPU script](test/train_full_1p.sh) and writes checkpoints to a separate directory.

```bash
cd resnet
run_dir=$(mktemp -d ./resnet-run-XXXXXX)
python3 pytorch_resnet50_apex.py --data /data/imagenet --npu 0 \
    --workers 16 --batch-size 512 --optimizer-batch-size 512 \
    --lr 0.2 --warmup 5 --label-smoothing 0.1 --epochs 90 \
    --save_ckpt_path "$run_dir"
```

**Dual-NPU script compatibility**: The [dual-NPU script](test/train_full_2p.sh) defaults to devices 6 and 5 and passes batch size 1028 in the NAdamW branch (overridable via `--batch_size`). The current [distributed training entry point](DistributedResnet50/main_apex_d76_npu.py) does not register `--optimizer-type`, `--betas`, `--eps`, or `--amsgrad` passed by that script, so running it directly fails argument parsing. Reproducing that experiment requires a training entry point matching the script. Both original 1p and 2p scripts recreate `test/output/6/`, so back up historical logs first.

## 7. Test Results

[Top-1 Accuracy](results/acc1_vs_time.png) · [Top-5 Accuracy](results/acc5_vs_time.png) · [Loss vs. Time](results/lossvstime.png) · [All Curves](results/)

### 7.1 Convergence Assessment

- Looking at the late-stage curves across all optimizers: for SGD and Nesterov, the slope of the Top-1 accuracy curve flattens significantly around epochs 70–80, with minimal further gains and a stabilized loss curve, indicating near-convergence.
- For AdamW and NAdamW, both accuracy and loss curves similarly plateau after epochs 70–80, showing that they also reach or approach their performance plateau under the current configuration. Overall, all four optimizers exhibit clear signs of convergence within the maximum training budget (90 epochs).

### 7.2 Overall Performance Summary

Summarizing the convergence performance of the four optimization algorithms:

- **SGD**: Best overall performance, achieving the fastest convergence and highest final accuracy.
- **Nesterov**: Close to SGD, slightly trailing in both convergence speed and final accuracy.
- **AdamW**: Slightly weaker; converges quickly but reaches a somewhat lower final accuracy than SGD and Nesterov.
- **NAdamW**: Weakest overall, with relatively slower convergence and lower final accuracy.
