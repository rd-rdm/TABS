# Qwen2 MoE 7B A1.5B Pretraining Benchmark Report

[← Back to AI Training Algorithm Benchmark Home](../README.md)

## 1. Task Overview

This benchmark evaluates autoregressive language model pretraining for **Qwen2 MoE 7B A1.5B** across 64 Huawei Ascend NPUs, comparing **AdamW**, **SignSGD**, **Muon**, and **LAMB** in terms of training quality and execution efficiency. Each run completes 4,769 steps, assessing model quality via final validation Loss and perplexity (PPL), and compute efficiency via step time and throughput.

Under matched learning rates between AdamW and Muon, Muon achieves the lowest final validation Loss while AdamW achieves shorter step time. Results below analyze both fixed-step quality and cumulative iteration time.

![Figure 1: Overall benchmark workflow](./img/framework.png)

**Figure 1: Overall benchmark workflow**

## 2. Dataset

### 2.1 Training and Validation Data

Preprocessed C4 corpus stored in `text_document` index/binary format (shards `00000`–`00493`, 494 shards total), split 90% / 10% / 0% for training, validation, and test. Validation data comes from the held-out split within the same dataset configuration.

**Table 1: Dataset configuration**

| Source | Shard Range | Train / Val Split | Sequence Length |
| --- | --- | --- | --- |
| Preprocessed C4 corpus | 494 shards | 90% / 10% | 4,096 tokens |

### 2.2 Sample Construction and Scale

Tokenized text is packed into fixed-length sequences for next-token prediction. With a global batch size of 512 sequences over 4,769 steps, each run processes 2,441,728 sequences—approximately **10.001 billion tokens** (at 4,096 tokens/sequence).

## 3. Model Architecture

Decoder-only Transformer with sparse Mixture-of-Experts (MoE). Self-attention models contextual dependencies while the MoE router dispatches each token to routed experts alongside a shared expert branch. Training uses causal masking and cross-entropy language modeling loss.

![Figure 2: Model architecture diagram](./img/architecture.png)

**Figure 2: Model architecture diagram**

**Table 2: Model architecture parameters**

| Parameter | Value | Parameter | Value |
| --- | --- | --- | --- |
| Transformer layers | 28 | Hidden size | 2,048 |
| Attention heads | 16 | KV groups | 4 |
| Routed experts | 56 | Routing per token | Top-1 |
| MoE intermediate size | 1,152 | Shared expert intermediate size | 2,304 |
| Normalization | RMSNorm | FFN activation | SwiGLU |
| Position encoding | RoPE | Padded vocab size | 151,936 |

All completed runs share the exact same model architecture and tokenizer (`PretrainedFromHF`).

## 4. Convergence Criteria and Metrics

Quality is evaluated under a **fixed training budget** of 4,769 steps via final validation **LM Loss** (token-level cross-entropy, lower is better) and **perplexity (PPL)** (lower is better). Training loss curves report a 100-step moving average to smooth step-to-step variance.

## 5. Test Environment

### 5.1 Hardware and Parallelism

**Table 3: Hardware scale and parallel configuration**

| Device | Nodes | NPUs / Node | Total Processes |
| --- | --- | --- | --- |
| Ascend NPU | 8 | 8 | 64 |

Parallelism settings: `TP=2`, `PP=1`, `EP=4`, `DP=32`, `CP=1`, with sequence parallelism and distributed optimizer enabled. Expert-parallel groups lie within data-parallel groups (expert tensor parallel size 2) and use All-to-All token dispatch.

### 5.2 Software Stack

**Table 4: Software stack**

| Component | Configuration |
| --- | --- |
| Runtime | Python 3.10 |
| Framework & Device Extension | PyTorch, `torch_npu` |
| Distributed Frameworks | MindSpeed-LLM, Megatron, MindSpeed |
| Precision | BF16 compute, FP32 master weights & gradients |

### 5.3 Shared Training and Optimizer Configs

**Table 5: Common training hyperparameters**

| Parameter | Value | Parameter | Value |
| --- | --- | --- | --- |
| Global batch size | 512 | Micro-batch size / NPU | 4 |
| Training steps | 4,769 | Sequence length | 4,096 |
| Random seed | 42 | Weight decay | 0.1 |
| Gradient clipping | 1.0 | LR schedule | Cosine |
| Warmup ratio | 1% | Validation iterations | 10 |

**Table 6: Optimizer hyperparameters**

| Optimizer | Max LR | Min LR | Key Settings |
| --- | --- | --- | --- |
| AdamW | 8e-4 | 1.25e-7 | β=(0.9, 0.95) |
| Muon | 8e-4 | 1.25e-7 | momentum 0.95, 5 NS steps |
| SignSGD | 1e-4 | 2.5e-8 | momentum 0.9, sign mode |
| LAMB | 4e-3 | 1e-6 | β=(0.9, 0.95), debias |

Muon uses the distributed, split-QKV, duplicated-TP implementation. LAMB sets `clamp_value=0.0` and `exclude_1d=True`, using 0.1× peak LR for 1D parameters. AdamW, Muon, and SignSGD validate every 100 steps; LAMB validates every 500 steps; all four perform final validation at step 4,769.

## 6. Test Results

### 6.1 Final Training Quality

Table 7 summarizes final training loss (last 100-step mean), final validation Loss, and final validation PPL after 4,769 steps across identical token budgets.

**Table 7: Final training quality results**

| Optimizer | Train Loss (Last 100-Step Avg) | Final Val Loss | Final Val PPL | Steps |
| --- | --- | --- | --- | --- |
| AdamW | 2.826596 | 2.801097 | 16.4627 | 4,769 |
| Muon | 2.778462 | 2.748448 | 15.6184 | 4,769 |
| SignSGD | 3.142144 | 3.102854 | 22.2614 | 4,769 |
| LAMB | 2.897825 | 2.872576 | 17.6825 | 4,769 |

![Figure 3: Muon achieves lowest final validation Loss (top) and PPL (bottom, log scale)](./img/validation.png)

**Figure 3: Muon achieves the lowest final validation metrics (top: Loss; bottom: PPL, log scale)**

Muon achieves the lowest final validation Loss (`2.748448`) and PPL (`15.6184`). Compared with AdamW under the same batch size and learning rate, validation Loss is lower by `0.052649` (~1.88%).

SignSGD (`3.102854`) and LAMB (`2.872576`) both yield higher validation Loss than AdamW in these runs. Note that AdamW and Muon form a matched-LR/batch pair, while SignSGD and LAMB come from separate test batches with their own LR configurations (one run per config).

### 6.2 Training Throughput and Latency

Step-time statistics average `elapsed time per iteration` over steps 101–4,769 (4,669 steps). Global throughput is estimated as `512 × 4096 / mean_step_seconds`. Figure 4 aggregates 20-step windows (final window: 9 steps). Cumulative iteration time sums logged step times for steps 1–4,769.

**Table 8: Training performance results**

| Optimizer | Mean Step Time (s) | Global Throughput (k tokens/s) | Cumulative Iteration Time (h) |
| --- | --- | --- | --- |
| AdamW | 4.242 | 494.4 | 5.624 |
| Muon | 5.485 | 382.4 | 7.276 |
| SignSGD | 4.208 | 498.4 | 5.619 |
| LAMB | 4.887 | 429.2 | 6.477 |

![Figure 4: AdamW and SignSGD achieve higher throughput (20-step windows)](./img/throughput.png)

**Figure 4: AdamW and SignSGD achieve higher throughput (20-step windows)**

![Figure 5: Training loss vs. cumulative iteration time (last 100-step mean)](./img/loss_time.png)

**Figure 5: Training loss vs. cumulative iteration time (last 100-step mean)**

Times in Table 8 and Figure 5 reflect pure training iterations only (excluding startup, dataset building, explicit validation, and checkpointing) and differ from end-to-end job wall-clock time.

### 6.3 Training Trajectory Analysis

![Figure 6: Training loss vs. steps (last 100-step mean)](./img/loss_steps.png)

**Figure 6: Training loss vs. steps (last 100-step mean)**

Final 100-step training loss ordering matches validation loss: Muon (`2.778462`) < AdamW (`2.826596`) < LAMB (`2.897825`) < SignSGD (`3.142144`).

In cumulative iteration time, AdamW and SignSGD take ~5.62 h, LAMB takes 6.48 h, and Muon takes 7.28 h. Muon's lower loss comes with a **29.30%** increase in mean step time—lower fixed-step loss does not automatically imply faster wall-clock time to reach a given target.

### 6.4 Conclusions

Under the 64-NPU, 4,769-step setup, Muon delivers the lowest final validation Loss, while AdamW balances high throughput with strong validation quality. SignSGD matches AdamW's step speed but finishes with higher loss; LAMB falls in the middle (`2.872576`).

Evaluating optimizers requires jointly considering validation quality, per-step cost, and training budget. Conclusions apply strictly to the model, data, learning rate, and parallelism settings reported here.

### 6.5 Log Provenance

**Table 9: Archived log locations**

| Optimizer | Training Date | Final Validation Log & Line |
| --- | --- | --- |
| AdamW | 2026-05-19 | `launcher_node145.log`, line 5262 |
| Muon | 2026-05-18 to 19 | `launcher_node145.log`, line 5270 |
| SignSGD | 2026-07-08 | `launcher_node85.log`, line 5266 |
| LAMB | 2026-07-12 | `launcher_node119.log`, line 5078 |

Archive batches inside `qwen2-moe-7b-a1.5b`: AdamW & Muon (`20260518T220232579`), SignSGD (`20260708T083540804`), LAMB (`20260711T204403`).

Trimmed step-by-step metric logs included here: [AdamW](./logs/adam.log), [Muon](./logs/muon.log), [SignSGD](./logs/signsgd.log), [LAMB](./logs/lamb.log). Line numbers in Table 9 refer to the original archived logs.

## 7. Usage

### 7.1 Prepare Data and Environment

On 8 Linux AArch64 servers, load CANN and NNAL/ATB matching the NPU driver, verify inter-node HCCL connectivity, and ensure `bash`, `tar`, `make`, and a C++ compiler are installed. All nodes must have read access to the project, tokenizer, and dataset, and write access to the shared output directory.

The `py310.tar.gz` environment archive (not bundled in this GitHub repository due to file size limits; obtain separately) contains Python 3.10, PyTorch 2.1.0, `torch_npu` 2.1.0.post17, and Transformers 4.51.0. Each node extracts it on first launch and runs `conda-unpack` (override local path via `ENV_DIR`). Training invokes [MindSpeed-LLM](./MindSpeed-LLM/pretrain_gpt.py) and its [built-in optimizers](./MindSpeed-LLM/megatron/core/optimizer/).

Prepare the `Qwen2-57B-A14B` tokenizer directory and preprocessed C4 shard pairs (training starts from random initialization, so only tokenizer files are needed). Set `DATA_PREFIX` up to the second `c4-train` without shard numbers or extensions:

```text
/data/c4-train/c4-train.00000-of-01024_text_document.bin
/data/c4-train/c4-train.00000-of-01024_text_document.idx
...
/data/c4-train/c4-train.00493-of-01024_text_document.bin
/data/c4-train/c4-train.00493-of-01024_text_document.idx
```

### 7.2 Launch 8-Node Training

Run the commands below inside `qwen2_moe/` on every node. Set `MASTER_ADDR` to an address reachable from all nodes and set `NODE_RANK` from `0` to `7`. All 8 nodes must share the same port, `RUN_ID`, and optimizer script.

```bash
export MASTER_ADDR=node0
export MASTER_PORT=29503
export NODE_RANK=0
export DATA_PREFIX=/data/c4-train/c4-train
export TOKENIZER_PATH=/data/tokenizers/qwen2-57b-a14b
export OUTPUT_DIR=/shared/qwen2_moe/runs
export RUN_ID=run01

bash train_adam.sh
```

Replace the last line to launch another optimizer (each script starts 8 processes per node; use a fresh `RUN_ID` when repeating an optimizer):

| Optimizer | Command per Node |
| --- | --- |
| AdamW | `bash train_adam.sh` |
| Muon | `bash train_muon.sh` |
| SignSGD | `bash train_signsgd.sh` |
| LAMB | `bash train_lamb.sh` |

### 7.3 Run All Four Sequentially

After exporting the variables above on all 8 nodes with a fresh matching `RUN_ID`, run on each node:

```bash
bash train_pipeline.sh
```

The pipeline runs AdamW → Muon → SignSGD → LAMB sequentially on four consecutive ports starting at `MASTER_PORT` (default `29503`–`29506`), writing separate logs and checkpoints per stage. If a stage fails, its exit code is logged and subsequent stages continue; the pipeline returns a non-zero exit code at the end if any stage failed.

### 7.4 Check Results

Logs are written to `$OUTPUT_DIR/<optimizer>/$RUN_ID/node<rank>.log`, and final checkpoints to `checkpoints/` inside the same directory (default base: `runs/`). Example command to check AdamW's final validation loss at step 4,769:

```bash
grep 'validation loss at iteration 4769 on validation set' "$OUTPUT_DIR/adam/$RUN_ID"/node*.log
```
