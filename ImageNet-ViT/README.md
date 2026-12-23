# ViT-B/32 Image Classification on ImageNet-1K

[← Back to AI Training Algorithm Benchmark Home](../README.md)

## Task Overview

This benchmark task builds a high-performance image classification model based on a PyTorch implementation of Vision Transformer (ViT), covering the complete pipeline of data preprocessing, model construction, training optimization, and evaluation on ImageNet-1K. Convergence is assessed on the validation set when the Top-1 accuracy curve stabilizes and reaches the expected performance level, recording the corresponding epochs and compute time.

As a landmark vision architecture, ViT's training dynamics and final performance are strongly sensitive to optimizer choice. Its extensive use of Self-Attention and LayerNorm layers poses optimization challenges distinct from traditional convolutional networks. To systematically evaluate optimization algorithms for ViT training, this benchmark compares **AdamW**, **NAdamW**, **SGD with Momentum (sgdM)**, and **SGD with Nesterov acceleration (Nesterov)** on ImageNet-1K in terms of convergence speed, stability, and final accuracy.

![Figure 1](p1.png)

## Dataset

This benchmark uses the **ImageNet-1K** dataset.

- **Background**: Created by Prof. Fei-Fei Li's group at Stanford University to provide large-scale, high-quality labeled data for computer vision research. ImageNet and the ImageNet Large Scale Visual Recognition Challenge (ILSVRC) were major catalysts behind deep learning breakthroughs over the past decade.
- **Content & Diversity**: As shown in Figure 1, ImageNet images capture real-world diversity across objects, scenes, animals, and plants, with variations in viewpoint, complex cluttered backgrounds, and diverse lighting and shadow conditions.

![Figure 2](p2.png)

- This benchmark follows the standard ILSVRC-2012 setup summarized below. Since official test labels are private, the 50,000-image validation set is used to evaluate model performance. Strong data augmentation is applied during training—including random horizontal flipping, random cropping, CutMix, and random erasing—to mitigate overfitting and improve generalization.

| Split | Classes | Images |
| --- | --- | --- |
| Training | 1,000 | ~1.28M |
| Validation | 1,000 | 50,000 |

## Model Architecture

This benchmark uses **Vision Transformer (ViT)**, framing image recognition as a sequence modeling problem. Without relying on convolutional inductive bias, ViT leverages pure Transformer self-attention to achieve strong results on large-scale vision benchmarks. As illustrated in Figure 2, the pipeline for 224×224 ImageNet inputs proceeds as follows:

- **Patchify & Embedding**: Split each 224×224 input image into non-overlapping fixed-size patches (32×32 pixels in this benchmark), then flatten and linearly project each patch into a high-dimensional embedding vector.
- **Sequence Construction & Positional Encoding**: Prepend a learnable class token (`[CLS]`) to the patch embedding sequence and add positional embeddings to retain spatial structure.
- **Feature Extraction**: Pass the sequence through *L* Transformer encoder layers, each consisting of multi-head self-attention, a feed-forward network, layer normalization, and residual connections to capture global context.
- **Classification**: Extract the final representation of the class token and project it through a lightweight MLP classification head onto the 1,000 ImageNet classes.

![Figure 3](p3.png)

## Convergence Criteria

This benchmark tracks **Top-1 Accuracy** and **Test Loss** curves to evaluate the convergence of AdamW, NAdamW, sgdM (SGD with Momentum), and Nesterov (SGD with Nesterov acceleration) along two key dimensions:

- **Convergence Speed**: Measured by the number of epochs or compute time required to reach a target performance level, reflecting early-stage optimization efficiency.
- **Stability & Final Quality**: Whether late-stage performance plateaus smoothly and the ultimate accuracy achieved.

## Test Environment

- **Hardware**: 8× Huawei Ascend 910 NPUs, 64 GB memory per NPU.
- **Software**: Huawei Cloud EulerOS 2.0 (aarch64), PyTorch 2.1.0, `torch_npu` 2.1.0.post8, HCCL for distributed communication, and Apex for mixed-precision training.

## How to Run

The original platform had 8 NPUs; verify both available devices and the device selection flags when reproducing. The example below runs a short single-NPU training check from the repository root on a node configured with Apex and Ascend, assuming the dataset directory contains `train/` and `val/`:

```bash
cd ImageNet-ViT
python3 vit_train.py --data_dir ./ImageNet/ --device npu --device_list 0 \
    --gpu 0 --world-size 1 --batch-size 32 --epochs 1 --opt AdamW --amp
```

- The [single-NPU script](test/train_performance_1p.sh) contains inline comments inside a multi-line command, causing Bash to terminate the command early. The example above invokes [vit_train.py](vit_train.py) directly for sanity checking.
- Although the [multi-NPU script](test/train_performance_8p.sh) filename contains `8p`, it currently sets `RANK_SIZE=4` and defaults to `--device_list 4,5,6,7`. The actual number of launched processes is determined by the device list. The script's `--data_path` flag only checks directory existence, whereas the training program reads `--data_dir` (default `./ImageNet/`).

### Common Training Arguments

```text
--amp                               // Enable mixed precision
--addr                              // Host address
--seed                              // Random seed
--workers                           // Number of data loading workers
--learning-rate                     // Initial learning rate
--momentum                          // Momentum
--weight-decay                      // Weight decay
--print-freq                        // Logging interval
--device                            // Device type (npu or gpu)
--dist-backend                      // Distributed communication backend
--epochs                            // Number of training epochs
--batch-size                        // Training batch size
--gpu                               // Process index within device list
--rank                              // Node rank for distributed training
--dist-url                          // URL for initializing distributed training
--multiprocessing-distributed       // Enable multi-NPU training
--world-size                        // Number of distributed nodes
```

After training completes, checkpoints are saved in the current directory and accuracy/performance metrics are printed.

## Test Results

Under the environment described above, each optimizer was tuned for its best hyperparameters and repeated across multiple random seeds, reporting the median results. See Figures 4 and 5.

- **Convergence Status**: For sgdM and Nesterov (trained for 500 epochs), the accuracy slope flattens sharply between epochs 400–500 with minimal gain and flat test loss, indicating convergence. For AdamW and NAdamW (trained for 300 epochs), accuracy and loss similarly plateau around epochs 250–300. All four optimizers exhibit clear convergence within their respective training budgets.
- **Overall Performance Summary**:
  - **AdamW**: Best overall performance, with the fastest convergence and highest final Top-1 accuracy (~74.2%).
  - **NAdamW**: Runner-up; convergence speed matches AdamW, with slightly lower final accuracy—still far ahead of the momentum SGD baselines.
  - **sgdM**: Stable but inefficient; converges slowly to lower final accuracy without sharp oscillations.
  - **Nesterov**: Weakest under this setup, lagging behind the other three in both convergence speed and final accuracy.
- **Analysis**: Both sgdM and Nesterov lag significantly behind AdamW and NAdamW. ViT's Self-Attention and LayerNorm layers produce highly heterogeneous gradient distributions across layers and parameter groups (large gradient variance). SGD-family methods use a single global learning rate, making it difficult to balance large-gradient parameters (prone to oscillation) and small-gradient parameters (slow to learn). Adaptive optimizers (AdamW, NAdamW) dynamically rescale step sizes per parameter—amplifying gentle gradients and constraining steep ones—improving stability, convergence speed, and final accuracy on ViT's loss landscape.

![Figure 4](p4.png)
![Figure 5](p5.png)
