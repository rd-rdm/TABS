# LibriSpeech Conformer Speech Recognition Benchmark

[← Back to AI Training Algorithm Benchmark Home](../README.md)

This page documents the completed speech recognition experiments across six sections: Task Overview, Dataset, Model Architecture, Convergence Criteria, Test Environment, and Test Results. Documentation updated on 2026-09-23; experiment records current through 2026-09-22.

**Latest figure: [Four-Algorithm Seed 42 Comparison](results/20260922/comparisons/seed42_updated_adamw/seed42_comparison.png)**. Shown directly in Section 6, where AdamW uses the continuation branch resumed from step 498,703 holding its original non-zero learning rate.

1. [Task Overview](#1-task-overview)
2. [Dataset](#2-dataset)
3. [Model Architecture](#3-model-architecture)
4. [Convergence Criteria](#4-convergence-criteria)
5. [Test Environment](#5-test-environment)
6. [Test Results](#6-test-results)

## 1. Task Overview

This task performs English automatic speech recognition (ASR): mapping audio waveforms to text transcriptions. On Ascend NPU, we evaluate four optimization algorithms—**AdamW**, **NadamW**, **Nesterov**, and **Heavy Ball (SGDM)**—recording training loss, test and validation WER, evaluation CTC loss, and pure training time.

| Item | Task Configuration |
| --- | --- |
| Dataset | Historical filtered version of LibriSpeech 960 h |
| Model | Conformer encoder + CTC output head |
| Training Loss | Connectionist Temporal Classification (CTC) |
| Quality Metric | Word Error Rate (WER), lower is better |
| Decoding | Greedy CTC decoding, no external language model |
| Scope Shown Here | Executed seed 42 branches across the four algorithms |

The architecture follows the [Conformer paper](https://arxiv.org/abs/2005.08100), and the implementation builds on [historical AlgoPerf code](https://github.com/mlcommons/algorithmic-efficiency/tree/27774a6e5cb4c0f9a879bf7216306306da3e2ebc/algorithmic_efficiency/workloads/librispeech_conformer) with Ascend compatibility adaptations and HCCL distributed training. See [provenance/README.md](provenance/README.md) for sources and modifications.

This project uses Conformer + CTC rather than a full reproduction of the original Conformer-Transducer (RNN-T) paper, and does not treat these single-seed exploratory runs as a formal 4-algorithm × 5-seed benchmark.

## 2. Dataset

Audio comes from [OpenSLR LibriSpeech](https://www.openslr.org/12/) (16 kHz read English speech). Training uses `train-clean-100`, `train-clean-360`, and `train-other-500`; validation uses `dev-clean` and `dev-other`; testing uses `test-clean`.

| Split | Original Utterances | Filtered Utterances |
| --- | ---: | ---: |
| Training | 281,241 | 263,838 |
| Validation | 5,567 | 5,348 |
| Test | 2,620 | 2,472 |

Following the historical filter: audio length ≤ 320,000 samples (20 s), transcription length ≤ 256 characters, plus tokenized length checks (no truncation). A SentencePiece unigram tokenizer (vocab size 1,024) trained on `train-clean-100` transcripts is used. Inside the model, 80-dimensional log-Mel features are extracted with SpecAugment during training.

**Below, "full evaluation" refers to all filtered utterances.** The test split excludes `test-other` and is not identical to the unfiltered `test-clean` in the original paper. Exact rules are in [configs/workload.yaml](configs/workload.yaml); the preparation script is [scripts/prepare_librispeech.py](scripts/prepare_librispeech.py). Audio, transcripts, tokenizer artifacts, and large checkpoints are not committed to this repository.

## 3. Model Architecture

Data flow: 16 kHz audio → log-Mel features → convolutional subsampling → 4 Conformer blocks → linear vocabulary projection → CTC loss / greedy decoding.

| Parameter | Value |
| --- | ---: |
| Encoder layers | 4 |
| Hidden dimension | 512 |
| Attention heads | 8 |
| Feed-forward expansion | 4 |
| Convolution kernel size | 5 |
| Vocabulary size | 1,024 |
| Total parameters | 32,321,792 |

Each Conformer block contains feed-forward modules, multi-head self-attention, a convolution module, and layer normalization. All four optimizers train the exact same 4-layer architecture inherited from the historical AlgoPerf workload (not reduced for NPU adaptation).

**Actual learning rate schedules used in the main figure (Section 6)** (note: this differs from the repository's default launch configs):

| Algorithm | Original Peak LR | Actual Training Branch in Main Figure |
| --- | ---: | --- |
| NadamW | 0.001308209823469072 | 9,999 warmup steps, 500,000-step cosine decay; resumed at step 443,091, decaying along the original cosine to a 1% floor (`1.3082098234690721e-05`) and holding |
| AdamW | 0.002106913873888147 | 1,999 warmup steps, 500,000-step cosine decay; resumed at step 498,703 prior to zeroing, holding checkpoint LR `3.5261731702440425e-08` with no re-warmup |
| Nesterov | 0.022941 | Linear decay to non-zero floor; `row11` configuration with gradient clipping norm 1.0 |
| Heavy Ball | 0.130821 | Linear decay to non-zero floor; continuation of the prior SGDM run |

Actual configs: [NadamW](results/20260922/nadamw_500k_resume_floor1pct/configuration.json), [AdamW](results/20260922/adamw_hold498703/configuration.json), [Nesterov](results/20260922/nesterov_linear_clip1/configuration.json), [Heavy Ball](results/20260922/heavy_ball_linear_continuation/configuration.json). Fields absent from legacy logs are not guessed; default optimizer YAMLs and provenance are under [configs/optimizers/](configs/optimizers/).

Because dropout, regularization, and stopping histories differ across algorithms, these curves cannot be interpreted as strictly controlled experiments isolating only the optimizer update rule. The repository's default NadamW/AdamW configs remain the 99,999-step cosine-to-1% version and do not automatically replay arbitrary historical resumptions. Other executed schedules are archived in [configs/history/](configs/history/).

## 4. Convergence Criteria

WER is computed as `(substitutions + deletions + insertions) / total reference words`. Full evaluation aggregates word counts across the entire split before dividing, rather than averaging per-batch WERs.

The NadamW and AdamW continuation runs use validation-WER plateau stopping:

1. Upon entering the counting phase, the first full validation WER sets the baseline (`count = 0`). NadamW entered counting after step 500,000; AdamW (non-zero hold branch) entered counting from step 498,704.
2. If a subsequent full validation WER drops by at least 0.0005 (0.05 percentage points) below the active baseline, update the baseline and reset `count = 0`; otherwise increment `count` by 1.
3. Stop after 6 consecutive full validations without effective improvement. Evaluations occur roughly every 40 minutes of pure training (~4 hours without meaningful improvement).
4. No hard cap on total time, total steps, or Test WER is enforced. The checkpoint with the lowest validation WER (earliest on ties) is saved separately.

This is an engineering plateau criterion rather than a mathematical convergence proof. NaN, OOM, and communication errors are treated as failures, not convergence. The best-validation checkpoint and the final step may differ and are reported separately in Section 6.

**Historical runs record their true stopping reasons: Nesterov hit a legacy time limit and Heavy Ball was manually stopped—neither is retroactively labeled plateau convergence.** The `0.046973` value in the original task table is a WER reference (4.6973%), not a CTC loss or the stopping threshold for these continuations.

Full test/validation evaluations are logged every 2,400 seconds of cumulative pure training time (WER, CTC loss, error words, reference words, step count). Batch loss and learning rate are logged for the first 10 steps and every 100 steps thereafter. Missing evaluation points are not interpolated, and training batch loss never substitutes for full-split CTC loss.

## 5. Test Environment

| Item | Measured Environment |
| --- | --- |
| Accelerator | Ascend A3 (`Ascend910_9392`) |
| Parallel Scale | 2 nodes × 8 logical NPUs/node = 16 training processes |
| Physical Topology | 4 dual-die cards per node (not 16 discrete physical cards) |
| CPU Architecture | aarch64 |
| Python | 3.12.13 |
| PyTorch / `torch_npu` | `2.10.0+cpu` / `2.10.0.post2` |
| CANN / Driver | 9.0.1 / 25.2.3 |
| Precision / Backend | FP32 / HCCL |
| Global Batch Size | 256 |

Base container: `quay.io/ascend/vllm-ascend:v0.23.0rc1-a3-openeuler` (used strictly for the runtime environment; speech training does not invoke vLLM). Full image identity, provenance, and legacy install / dual-node launch commands remain in the [archived README](README_history_20260923.md#5-测试环境).

Training entry point: [scripts/train_one.py](scripts/train_one.py), alongside data preparation and distributed check scripts. Reproducing requires preparing the real audio dataset and a compatible NPU software stack. Credentials, internal host addresses, and SSH materials are excluded.

## 6. Test Results

Real seed 42 results for the branches specified in Section 3. **This is the latest four-algorithm comparison figure, with AdamW replaced by the non-zero LR hold continuation branch while the other three remain unchanged.**

![Latest four-algorithm seed 42 comparison](results/20260922/comparisons/seed42_updated_adamw/seed42_comparison.png)

[Open PNG](results/20260922/comparisons/seed42_updated_adamw/seed42_comparison.png) · [SVG](results/20260922/comparisons/seed42_updated_adamw/seed42_comparison.svg) · [Plot Data & Branch Notes](results/20260922/comparisons/seed42_updated_adamw/README.md)

The x-axis shows cumulative pure training hours (including parent segments, excluding downtime). The y-axis shows WER in percent (lower is better). Vertical dashed lines mark resumption boundaries. AdamW inherits its parent run only up to step 498,703 before appending this continuation, without mixing in the other branch after that point.

**Final Full Evaluation**

| Algorithm | Cumulative Pure Training (s) | Test WER | Val WER | Test CTC Loss | Val CTC Loss | Actual Stop Reason |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| NadamW | 115200.019 | 4.5361% | 8.0199% | 0.150840 | 0.303289 | Validation plateau |
| AdamW | 115200.136 | 4.7348% | 8.3117% | 0.148761 | 0.286733 | Validation plateau |
| Nesterov | 101780.073 | 7.9297% | 13.0162% | 0.233682 | 0.416964 | Legacy time limit |
| Heavy Ball | 86400.168 | 8.5168% | 13.7689% | 0.250116 | 0.436497 | Stopped by user (last full eval shown) |

**Checkpoint Selected by Lowest Validation WER**

| Algorithm | Step | Lowest Val WER | Test WER at Same Eval |
| --- | ---: | ---: | ---: |
| NadamW | 514605 | 7.7981% | 4.4593% |
| AdamW | 547775 | 8.2956% | 4.7167% |
| Nesterov | 507433 | 12.9850% | 7.9072% |
| Heavy Ball | 441634 | 13.7689% | 8.5168% |

Best checkpoints are selected by validation WER, never by lowest Test WER. The AdamW continuation added ~4 h 40 m of pure training, shifting Test WER from 4.7167% at resumption to 4.7348% at termination—minimal change overall. The [AdamW continuation zoom plot](results/20260922/adamw_hold498703/continuation_zoom.png) shows every real evaluation point.

All schedule trials, continuation branches, interruptions, and failures are indexed in [results/20260922/README.md](results/20260922/README.md) and [results.json](results/20260922/results.json). Each branch includes its actual config, training/evaluation CSVs, public numeric logs, and plots; raw private logs stay local. Older plots, results, and prior AlgoPerf comparisons remain in the [archived README](README_history_20260923.md).

These are descriptive single-seed results rather than five-seed medians. Because configurations and cluster contention varied historically, these curves do not establish universal optimizer rankings and are not directly equivalent to the original Conformer paper's WER figures.
