# AI Training Algorithm Benchmark (TABS)

[Overview](#1-overview) · [Tasks](#2-benchmark-tasks) · [Directory Structure](#3-directory-structure) · [Environment](#4-environment) · [Quick Start](#5-quick-start) · [Reference Algorithms](#6-reference-optimization-algorithms) · [Evaluation](#7-evaluation-methodology-and-metrics) · [Scoring](#8-scoring-rules) · [Results](#9-experimental-results-and-reports) · [References](#10-references)

## 1. Overview

When training deep neural networks, the choice of optimization algorithm affects both convergence speed and final model quality. This project compares optimization algorithms on Huawei Ascend NPU platforms, evaluating the time required to reach the same quality target as well as the model performance achieved under a fixed training budget.

- **Task Coverage**: 11 benchmark tasks across two tracks, spanning computer vision, natural language processing, speech recognition, scientific computing, and multimodal learning.
- **Algorithm Comparison**: 7 reference optimization algorithms evaluated across diverse model architectures and datasets in terms of convergence speed, training stability, and resource overhead.
- **Reproducibility**: Each task provides standalone training entry points and experiment configurations. Curves, logs, and reports are available via the [Results Index](#9-experimental-results-and-reports), and the vision-language alignment results can be [verified offline](#53-verify-experimental-results) on a standard machine.

## 2. Benchmark Tasks

In the tables below, ↑ indicates higher is better and ↓ indicates lower is better. Model quality is evaluated using each task's core metric, while training time, throughput, and memory overhead are tracked separately.

### 2.1 General Cross-Disciplinary Multi-Task Track

| Task | Dataset | Model | Loss Function | Core Metric | Entry Point |
| --- | --- | --- | --- | --- | --- |
| Image Classification | ImageNet-1K | ResNet-50 | Cross Entropy | Top-1 Accuracy ↑ | [ResNet](resnet/README.md) |
| Image Classification | ImageNet-1K | ViT-B/32 | Cross Entropy | Top-1 Accuracy ↑ | [ViT](ImageNet-ViT/README.md) |
| Machine Translation | WMT 2018 (En-to-Zh) | Transformer | Cross Entropy | BLEU ↑ | [Translation](Translation/README.md) |
| Speech Recognition | LibriSpeech 960 h (filtered) | Conformer | CTC | WER ↓ | [Speech](speech/README.md) |
| Molecular Property Prediction | OGBG-molpcba | GCN | BCE | AP ↑ | [MPP-GNN](MPP-GNN/README.md) |
| Material Property Prediction | Matbench (8 subtasks) | CrystalGraphRegressor | MSE | MAE ↓ | [Material Simulation](material_simulation/README.md) |

### 2.2 Foundation Model Track

| Task | Dataset | Model | Loss Function | Core Metric | Entry Point |
| --- | --- | --- | --- | --- | --- |
| Dense LLM Pretraining | C4 | Qwen3-0.6B | Cross Entropy | LM Loss ↓ | [Qwen3](qwen3_dense/README.md) |
| MoE LLM Pretraining | C4 | Qwen2 MoE 7B A1.5B | Cross Entropy | LM Loss ↓ | [Qwen2 MoE](qwen2_moe/README.md) |
| Code LLM Pretraining | CodeParrot Clean | CodeParrot-small (111M) | Cross Entropy | LM Loss ↓ | [CodeParrot](codeparrot/README.md) |
| Text-to-Image Generation | LAION-400M-filtered / MS-COCO 2014 val subset | Stable Diffusion v2 | MSE | FID ↓, CLIP Score ↑ | [Stable Diffusion](stable_diffusion/README.md) |
| Vision-Language Alignment | Open-Qwen2VL-Data subset | Qwen2-VL-2B | Cross Entropy | CE Loss ↓ | [VLM](vlm/README.md) |

## 3. Directory Structure

```text
TABS/
├── resnet/                 # ResNet-50 image classification
├── ImageNet-ViT/           # ViT-B/32 image classification
├── Translation/            # Transformer English-to-Chinese translation
├── speech/                 # Conformer speech recognition
├── MPP-GNN/                # GCN molecular property prediction
├── material_simulation/    # Matbench crystal property regression
├── qwen3_dense/            # Qwen3 dense LLM pretraining
├── qwen2_moe/              # Qwen2 MoE LLM pretraining
├── codeparrot/             # Python code LLM pretraining
├── stable_diffusion/       # Stable Diffusion text-to-image generation
└── vlm/                    # Qwen2-VL vision-language alignment
```

## 4. Environment

### 4.1 Hardware

| Item | Environment |
| --- | --- |
| AI Accelerator | Huawei Ascend 910 series NPU |
| CPU Architecture | Primarily ARM64 (aarch64) |
| Training Scale | Single-node single-NPU, single-node multi-NPU, and multi-node multi-NPU |
| Example Scales | Qwen2-VL alignment uses 1 node × 8 NPUs; Qwen2 MoE pretraining uses 8 nodes × 64 NPUs |

### 4.2 Software

| Component | Purpose |
| --- | --- |
| Linux, Python | Runtime environment for training and evaluation |
| CANN | Ascend compute runtime and operator library |
| PyTorch, `torch_npu` | Model training and Ascend device adaptation |
| HCCL | Collective communication across devices |
| Megatron-LM, MindSpeed, MindSpeed-LLM | Distributed parallel training and optimization for LLMs |
| MindSpeed-MM | Multimodal model training |

Each task uses the required subset of components above. For specific driver, CANN, PyTorch, and `torch_npu` version combinations and installation steps, see the [task READMEs](#2-benchmark-tasks).

## 5. Quick Start

### 5.1 Clone the Repository

```bash
git clone --depth 1 --branch main https://github.com/rd-rdm/TABS.git
cd TABS
```

Both examples below are executed independently from the repository root.

### 5.2 Run a Benchmark Task

Using molecular property prediction in [MPP-GNN](MPP-GNN/README.md) as an example: on a Linux node with two available Ascend NPUs, install CANN, PyTorch, `torch_npu`, PyTorch Geometric, and OGB as described in the subproject README. Before the first run, place the OGB `ogbg-molpcba` dataset under `MPP-GNN/datasets/ogbg_molpcba/`.

The command below uses devices 0 and 1 and trains for 100 epochs with the [AdamW configuration](MPP-GNN/configs/gcn/adamW.yaml).

```bash
(
  cd MPP-GNN || exit 1
  ASCEND_RT_VISIBLE_DEVICES=0,1 \
    torchrun --standalone --nproc_per_node=2 main.py \
    --cfg configs/gcn/adamW.yaml --repeat 1
)
```

After training finishes, the main process prints the output directory in the log. `ogbg-molpcba_result.txt` in that directory records the test AP at the selected epoch. Parameters for other optimizers are in the [GCN config directory](MPP-GNN/configs/gcn/).

### 5.3 Verify Experimental Results

Existing Qwen2-VL experiment records can be verified with Python 3.8 or later—no NPU, PyTorch, or raw training data is required.

```bash
python vlm/code/verify_results.py
```

The verifier checks step counts, validation curves, final metrics, data ordering across paired seeds, and source file hashes. On success, the JSON output includes the following fields:

```json
{
  "ok": true,
  "trials": 12,
  "steps_per_trial": 100000,
  "source_files": 19,
  "paired_seeds": [42, 43, 44]
}
```

## 6. Reference Optimization Algorithms

The table below lists the reference optimization algorithms for each track. See individual task configurations for the exact learning rates, weight decay, momentum, and scheduling settings used.

| Optimizer | Category | General Cross-Disciplinary Multi-Task Track | Foundation Model Track |
| --- | --- | :---: | :---: |
| AdamW | Adaptive gradient method | ✓ | ✓ |
| NAdamW | Adaptive gradient method with Nesterov momentum | ✓ | — |
| Nesterov (NAG) | Accelerated gradient method | ✓ | — |
| Heavy Ball (SGDM) | Momentum gradient method | ✓ | — |
| SignSGD | Sign-based gradient method | — | ✓ |
| LAMB | Layer-wise adaptive method | — | ✓ |
| Muon | Matrix orthogonalization-based method | — | ✓ |

## 7. Evaluation Methodology and Metrics

### 7.1 Evaluation Modes

| Evaluation Mode | Comparison Protocol | Example Tasks |
| --- | --- | --- |
| Time-to-Target | Under identical evaluation sets and intervals, compare cumulative training time to first reach the target quality | Stable Diffusion requires FID ≤ 90 and CLIP Score ≥ 0.15 in the same evaluation |
| Fixed-Budget Evaluation | Fix training steps, global batch size, and sequence length (or total effective tokens processed), and compare final quality at the end of the budget | Qwen2 MoE trains for 4,769 steps and CodeParrot for 27,436 steps, comparing final validation loss |

In the machine translation timing table, the logged target is validation BLEU ≥ 25, while the task design target is BLEU ≥ 26. Some speech recognition continuation runs stop when validation WER reaches a plateau and report stopping time and final WER separately.

### 7.2 Evaluation Metrics

| Dimension | Metrics | Purpose |
| --- | --- | --- |
| Model Quality | Core metrics in [Benchmark Tasks](#2-benchmark-tasks) | Evaluate classification, prediction, or generation quality |
| Convergence Efficiency | Time-to-target, training steps, epochs | Measure the training cost required to reach target quality |
| Compute Efficiency | Training throughput, step time | Measure samples/tokens processed per unit time and per-step latency |
| Resource Overhead | Peak NPU memory usage | Measure device memory requirements during training |
| Training Stability | Loss curves, variance across repeats, divergence count | Track training stability and repeatability |

For language models, LM Loss is computed on the data split specified by each task. Qwen3 targets test LM Loss ≤ 3.0, while Qwen2 MoE and CodeParrot report validation LM Loss. Results are directly comparable only when they share the same corpus, tokenizer, and evaluation protocol. During Qwen2-VL vision-language alignment, only the vision encoder is updated, and the model is evaluated by cross-entropy loss (CE Loss) on a fixed validation set.

### 7.3 Experimental Protocol and Statistics

The following principles guide controlled comparisons. Specific settings for each published result are documented in the [experiment records](#9-experimental-results-and-reports).

- **Controlled Conditions**: Within each task, fix data splits, model initialization, device configuration, and numerical precision, and record each optimizer's hyperparameters and tuning budget.
- **Timing Scope**: Distinguish pure training time from end-to-end wall-clock time, noting whether warmup, evaluation, checkpoint saving, and resumption are included.
- **Repeated Runs**: Report random seeds, repeat counts, and aggregation methods according to each task protocol. Qwen2-VL reports mean and sample standard deviation over 3 paired seeds. Material property prediction evaluates 5 folds × 10 seeds per fold and reports MAE in each property's original unit.
- **Checkpoint Selection**: Distinguish final-budget checkpoints from best-validation checkpoints. Material simulation selects checkpoints by validation MAE, whereas CodeParrot compares optimizers using full validation results at the end of the training budget.

## 8. Scoring Rules

### 8.1 Per-Task Score

On task *i*, the per-task score is the ratio of the fastest reference algorithm's time-to-target to the target algorithm's time-to-target.

> **Rᵢ = min { T(a, i) | a ∈ Aᵢ } / T(TAG, i)**

where Aᵢ is the set of reference algorithms for task *i*, T(a, i) is the time-to-target of algorithm *a* on task *i*, and TAG denotes the Target Algorithm being evaluated.

A score of 1 indicates equal speed, and a score greater than 1 indicates the target algorithm is faster. For example, if the fastest reference algorithm takes 100 minutes and the target algorithm takes 80 minutes, the score is **100 / 80 = 1.25**.

### 8.2 Aggregate Multi-Task Score

Across a predefined set of *n* comparable tasks, the aggregate score is the arithmetic mean of the per-task scores.

> **R = (R₁ + R₂ + … + Rₙ) / n**

### 8.3 Applicability

Relative time-to-target scoring applies to tasks with consistent quality targets, timing scopes, and repeat-statistics rules. Fixed-budget final quality, plateau-stopped times, and multi-fold errors are reported separately.

When a target is not reached, record the last evaluation result, elapsed time, and stopping reason—distinguishing budget exhaustion, timeout, divergence, and manual termination. If valid time-to-target values are missing and no failure-handling rule is defined for the task, retain individual results and failure logs without computing an aggregate score.

## 9. Experimental Results and Reports

| Model | Configuration & Entry | Results & Analysis | Documentation & Report |
| --- | --- | --- | --- |
| ResNet-50 | [Single-NPU Training](resnet/pytorch_resnet50_apex.py) | [Top-1 Curve](resnet/results/acc1_vs_time.png) · [All Curves](resnet/results/) | [README](resnet/README.md) |
| ViT-B/32 | [Training Entry](ImageNet-ViT/vit_train.py) | [By Epoch](ImageNet-ViT/p4.png) · [By Cumulative Time](ImageNet-ViT/p5.png) | [README](ImageNet-ViT/README.md) |
| Transformer | [Training Config](Translation/config.py) | [Time to BLEU](Translation/README.md#test-results) · [Experiment Logs](Translation/experiment/) | [README](Translation/README.md) |
| Conformer | [Optimizer Configs](speech/configs/optimizers/) | [WER Comparison](speech/results/20260922/comparisons/seed42_updated_adamw/seed42_comparison.png) · [Summary JSON](speech/results/20260922/results.json) | [Results Index](speech/results/20260922/README.md) |
| GCN | [Optimizer Configs](MPP-GNN/configs/gcn/) | [AP Comparison](MPP-GNN/images/4.png) | [README](MPP-GNN/README.md) |
| CrystalGraphRegressor | [Experiment Spec](material_simulation/experiment/campaign_spec.py) | [Plot Script](material_simulation/report_results.py) | [README](material_simulation/README.md) |
| Qwen3-0.6B | [Pretraining Example](qwen3_dense/code/examples/mcore/qwen3/pretrain_qwen3_0point6b_4K_ptd.sh) | [Training Logs](qwen3_dense/result/) | [Evaluation Report](qwen3_dense/code/README.md) |
| Qwen2 MoE 7B A1.5B | [Model Config](qwen2_moe/configs/qwen2_moe.sh) | [Validation Metrics](qwen2_moe/img/validation.png) · [Throughput](qwen2_moe/img/throughput.png) | [Online Report](qwen2_moe/README.md) · [Word Report](megatron_update/reports/测试报告-qwen2-moe-7b-a1.5b.docx) |
| CodeParrot-small | [Training Configs](codeparrot/configs/) | [Convergence Curves](codeparrot/docs/images/optimizer_convergence.png) | [README](codeparrot/README.md) |
| Stable Diffusion v2 | [Training Config](stable_diffusion/configs/train_01x08x08.yaml) | [Quality Curves](stable_diffusion/img/fig2_metrics_vs_steps.png) · [Validation Logs](stable_diffusion/logs/) | [README & Log Audit](stable_diffusion/README.md) |
| Qwen2-VL-2B | [Protocol](vlm/results/protocol.json) | [Per-Run Results](vlm/results/results.csv) · [Summary Stats](vlm/results/results.json) | [README](vlm/README.md) |

The Stable Diffusion report does not state the scaling convention for CLIP scores. When verifying the joint target step, use the raw `validation/fid` and `validation/clip` entries logged at the same step.

## 10. References

- **Datasets**: [ImageNet](https://www.image-net.org/), [WMT 2018](https://www.statmt.org/wmt18/translation-task.html), [LibriSpeech](https://www.openslr.org/12/), [OGB](https://ogb.stanford.edu/docs/graphprop/), [Matbench](https://github.com/materialsproject/matbench), [C4](https://huggingface.co/datasets/allenai/c4), [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean).
- **Models & Implementations**: [PyTorch Image Models](https://github.com/huggingface/pytorch-image-models), [ChineseNMT](https://github.com/hemingkx/ChineseNMT), [Conformer Paper](https://arxiv.org/abs/2005.08100), [Qwen3](https://github.com/QwenLM/Qwen3), [Open-Qwen2VL](https://github.com/Victorwz/Open-Qwen2VL).
- **Related Benchmarks**: [MLPerf Stable Diffusion](https://github.com/mlcommons/training/tree/master/retired_benchmarks/stable_diffusion), [AlgoPerf](https://github.com/mlcommons/algorithmic-efficiency).
- **Historical Version**: [Original task table and reference timings (raw Markdown, a41b5a38)](https://openi.pcl.ac.cn/TABS/algorithm_benchmark/raw/commit/a41b5a38651df55f4c1367d4bf2c4aaf3b1629d3/README.md).
