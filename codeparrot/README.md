# CodeParrot: Code Language Model Pretraining on Ascend NPU

[← Back to AI Training Algorithm Benchmark Home](../README.md)

## Task Overview

This project trains an ~111M-parameter Python code language model from random initialization using PyTorch on Huawei Ascend NPUs, covering data cleaning, offline pre-tokenization, distributed training, checkpoint resumption, and model export. It reuses the GPT-2 architecture and tokenizer from Hugging Face `codeparrot/codeparrot-small` without loading pretrained weights.

Under matched initialization, data ordering, and training budgets, we compare **AdamW**, **LAMB**, **Muon**, and **SignSGD**, tracking training loss, validation loss, perplexity (PPL), active runtime, and peak HBM. Muon updates internal Transformer matrix parameters while an auxiliary AdamW updates the remaining parameters; SignSGD takes the sign of DDP-averaged gradients without momentum or gradient compression.

This repository provides the core training code, four optimizer configs, and final result figures. Datasets, tokenizer artifacts, checkpoints, and run state must be prepared at runtime; external code-generation or repo evaluation suites are not included.

## Dataset

Data comes from [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) pinned at revision `35a59fb025bc0a102f7d96eac09d145b896d487b` (54 compressed JSONL shards). Pipeline:

1. Stream Python source files, normalize CRLF, strip NUL bytes, and filter invalid content and high-confidence secrets.
2. Compute SHA-256 over normalized text and perform exact cross-shard deduplication using SQLite.
3. Split train/validation by repository-name hash (50 of 10,000 buckets assigned to validation; each repo stays strictly on one side).
4. Tokenize with the fixed tokenizer, append one EOS token per document, and emit contiguous `uint16` token arrays plus `uint64` document offset indices (no truncation or padding).

Historical full-dataset statistics:

| Item | Count |
| --- | ---: |
| Raw records | 5,361,373 |
| Retained documents | 5,328,190 |
| Exact duplicates / secrets removed | 31,309 / 1,874 |
| Train / val documents | 5,304,461 / 23,729 |
| Train tokens (incl. EOS) | 14,384,488,697 |
| Val tokens (incl. EOS) | 68,263,105 |
| Full val contexts / target tokens | 66,637 / 68,236,288 |

Training slices 1,025-token windows with stride 1,024 per shard (first 1,024 as inputs, last 1,024 as targets). Cross-entropy is computed explicitly without double-shifting targets. Windows may cross document boundaries within a shard, never shard or train/val boundaries; trailing partial tokens are logged separately.

![Full dataset cleaning and pre-tokenization scale](docs/images/data_tokenization.png)

## Model Architecture

Decoder-only GPT-2 with causal self-attention for next-token prediction.

| Parameter | Value |
| --- | ---: |
| Exact parameter count | 111,008,256 |
| Transformer layers / attention heads | 12 / 12 |
| Hidden size | 768 |
| Vocabulary size | 32,768 |
| Context length | 1,024 |
| BOS / EOS token ID | 0 / 0 |
| Input embedding & LM head | Tied |

Model config and tokenizer are pinned to `codeparrot/codeparrot-small@e7e4f5d39319551a760f07c0e1035e379617c721`. Official BOS/EOS IDs are aligned to the tokenizer's `0` at model construction time.

NPU training uses FP32 weights, FP16 autocast, and FP32 attention protection. Because GPT-2's built-in CUDA autocast guard does not disable NPU autocast (risking FP16 overflow in attention matmuls), this project explicitly disables NPU autocast around the affected attention computations during both training and export loading.

## Convergence Criteria and Training Setup

Optimizers are compared by training-loss trends and full-validation loss/PPL at the end of an identical training budget. Periodic subset validation picks the `best` checkpoint; full validation produces the `final` ranking (best checkpoints from differing steps are not mixed into final rankings).

Formal historical experiments used a single paired seed (`20260906`), each running on a dedicated 8-NPU node:

| Setting | Value |
| --- | ---: |
| Micro-batch per NPU / grad accumulation | 8 / 16 |
| Effective global batch | 1,024 contexts |
| Target tokens per step | 1,048,576 |
| Total update steps | 27,436 |
| Total target tokens per run | 28,768,731,136 |
| Warmup steps / min LR ratio | 275 / 0.1 |
| Weight decay / grad clip norm | 0.1 / 1.0 |
| Subset val interval / subset contexts | 250 steps / 16,384 |
| Full validation steps | 0, 13,719, 27,436 |

The four configs use the learning rates of the final successful runs: AdamW `0.001`, LAMB `0.002`, Muon `0.02` (auxiliary AdamW `0.0005`), and SignSGD `0.0002`. Checkpoints store model weights, optimizer, scheduler, AMP scaler, per-rank RNG states, and sampler cursors. Resumption requires matching config, data, code, runtime version, and NPU count.

## Environment

Historical hardware: 8× Huawei Ascend 910 NPUs (64 GB HBM each). Software: aarch64 Linux, Python 3.9, PyTorch 2.1.0, `torch_npu` `2.1.0.post8`, CANN 8.3 series, and HCCL collective communication.

Prepare a CANN Toolkit matching your hardware and driver, then install dependencies:

```bash
cd codeparrot
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-npu.txt
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

For CPU-only usage, install `requirements.txt`. `torch-npu` wheels must match Python, CPU architecture, and PyTorch versions. CANN, drivers, and base container images are not bundled.

## How to Run

Execute all commands below from `codeparrot/`. Relative paths resolve against `codeparrot/`; absolute paths may point to external storage. Raw compressed shards, cleaned text, tokenized arrays, and checkpoints require substantial disk space.

### 1. Prepare Raw Data and Tokenizer

```bash
python scripts/prepare_assets.py --only tokenizer
python scripts/prepare_assets.py --only data
```

Writes to `artifacts/codeparrot-small-tokenizer` and `data/raw/codeparrot-clean` by default (override via `--raw-dir`, `--tokenizer-dir`). Downloads only pinned data, tokenizer, and config—no pretrained weights.

### 2. Clean, Deduplicate, and Split by Repository

```bash
CLEAN_ARGS=(
  --input-dir data/raw/codeparrot-clean
  --output-dir data/interim/clean_v2
  --state-db state/cleaning/progress.sqlite3
  --report reports/cleaning.json
)
python scripts/prepare_clean_split.py "${CLEAN_ARGS[@]}"
python scripts/prepare_clean_split.py "${CLEAN_ARGS[@]}" --verify-only
```

If interrupted, re-run the same command to resume after the last committed shard. Raw inputs remain read-only.

### 3. Pre-Tokenize and Verify

```bash
TOKENIZE_ARGS=(
  --input-dir data/interim/clean_v2
  --cleaning-report reports/cleaning.json
  --tokenizer-dir artifacts/codeparrot-small-tokenizer
  --output-dir data/processed/tokenized_v1
  --state-db state/tokenization/progress.sqlite3
  --report reports/tokenization/report.json
  --manifest data/processed/tokenized_v1/manifest.json
  --pid-file state/tokenization/process.pid
  --workers 4
)
python scripts/prepare_tokenized_data.py "${TOKENIZE_ARGS[@]}"
python scripts/prepare_tokenized_data.py "${TOKENIZE_ARGS[@]}" \
  --verify-only --verification-report reports/tokenization/verification.json
```

Full verification re-tokenizes and checks against binary outputs (may take a while). Training requires a passing verification report and validates manifest, tokenizer, and data file hashes. Re-run the same command to resume after interruption.

### 4. Launch Training

Formal single-node 8-NPU run:

```bash
HCCL_DETERMINISTIC=true HCCL_EXEC_TIMEOUT=600 \
torchrun --standalone --nnodes=1 --nproc_per_node=8 \
  scripts/train_codeparrot.py --mode ddp \
  --config configs/adamw.json --run-dir runs/adamw
```

Replace `adamw` with `lamb`, `muon`, or `signsgd` for other optimizers (always use a distinct `--run-dir` per run). The command uses all 8 visible NPUs.

Short single-NPU smoke test:

```bash
python scripts/train_codeparrot.py --mode npu \
  --config configs/adamw.json --run-dir runs/adamw_1p \
  --max-steps 10 --micro-batch-size 1 --gradient-accumulation-steps 1 \
  --workers 0 --validation-contexts 8
```

Short CPU smoke test:

```bash
python scripts/train_codeparrot.py --mode cpu \
  --config configs/adamw.json --run-dir runs/adamw_cpu \
  --max-steps 2 --micro-batch-size 1 --gradient-accumulation-steps 1 \
  --workers 0 --validation-contexts 1
```

CPU mode automatically uses FP32. Because the model remains 111M parameters, CPU runs still require noticeable RAM and time. Short runs are strictly for sanity checking and do not reproduce the benchmark table (initial and final full validations still execute).

Key CLI arguments:

| Argument | Description |
| --- | --- |
| `--config` | Optimizer and training config JSON |
| `--run-dir` | Isolated output directory for this run |
| `--mode` | `cpu`, single-card `npu`, or multi-card `ddp` |
| `--resume` | `none`, `auto`, or path to a checkpoint inside `--run-dir` |
| `--stop-after-step` | Save and stop cleanly after an absolute step while preserving total budget |
| `--max-steps`, `--seed` | Override total update steps or random seed |
| `--micro-batch-size`, `--gradient-accumulation-steps` | Per-NPU micro-batch and gradient accumulation steps |
| `--data-dir`, `--verification-report` | Tokenized data directory and verification report |
| `--tokenizer-dir` | Tokenizer and model config directory |
| `--workers`, `--validation-contexts` | Data loader workers per rank and subset validation size |

Adjust `validation.full_steps` in config to change full validation schedule (final validation always runs). Outputs inside `runs/<name>/` include `report.json`, `state/metrics.jsonl`, `checkpoints/`, and `output/`. By default, the last three checkpoints, configured milestones, and required best checkpoints are retained.

### 5. Interrupt and Resume

Append `--stop-after-step 1000` to save and exit gracefully; `Ctrl-C` or `SIGTERM` also saves after the current step finishes. To resume, keep the exact same config and overrides, drop `--stop-after-step`, and add:

```bash
# Append to the original command with identical run-dir, mode, device count, and args.
--resume auto
```

`auto` verifies checkpoint integrity and falls back to an earlier valid checkpoint if the latest is corrupt; config or provenance mismatches raise an error immediately.

### 6. Export and Offline Loading

Example export after an 8-NPU run:

```bash
HCCL_DETERMINISTIC=true HCCL_EXEC_TIMEOUT=600 \
torchrun --standalone --nnodes=1 --nproc_per_node=8 \
  scripts/export_model.py --mode ddp \
  --checkpoint runs/adamw/checkpoints/step_00027436 \
  --output runs/adamw/export/final
```

For single-NPU or CPU export, invoke `python scripts/export_model.py --mode npu` or `--mode cpu`. Export verifies full validation loss, 1,024-token context logits, and KV-cache continuation logits between source and reloaded weights before publishing atomically. Outputs include `safetensors` weights, tokenizer, precision policy, offline loader, and checksum manifest.

Loading inside the project environment:

```python
from codeparrot_training.export_loading import load_export_model

model = load_export_model("runs/adamw/export/final", device="cpu")
```

On NPU, import `torch_npu`, select the device, pass `device="npu:0"`, and run inference inside `torch_npu.npu.amp.autocast()`. Keep weights in FP32 (do not call `model.half()`; vanilla `from_pretrained` does not enable the attention guard). Export directories also include a standalone loader example requiring no project source. Pass `use_cache=True` explicitly for generation.

## Experimental Results

Historical results from the formal fixed-budget final checkpoints of the original full project:

| Optimizer | Final Full Val Loss | PPL | Active Training Time | Peak HBM |
| --- | ---: | ---: | ---: | ---: |
| AdamW | 1.086754 | 2.9646 | 24.23 h | 19.35 GiB |
| Muon | 1.143065 | 3.1364 | 24.42 h | 19.02 GiB |
| LAMB | 1.191024 | 3.2905 | 24.21 h | 19.34 GiB |
| SignSGD | 1.417170 | 4.1254 | 24.01 h | 18.50 GiB |

![Formal training loss convergence curves across four optimizers](docs/images/optimizer_convergence.png)

The plot shows training loss averaged over non-overlapping 100-step windows (final 36 steps as a separate window) against cumulative target tokens; the table reports final full-validation metrics.

Under this fixed-budget single-seed setup, AdamW achieves the lowest final validation loss, followed by Muon, LAMB, and SignSGD. Active runtime excludes tuning, failed runs, and follow-up validation; small cross-node differences should not be attributed solely to optimizer speed. Single-seed results do not imply universal rankings across other datasets, scales, or budgets.

## Directory Structure

```text
codeparrot/
├── README.md
├── requirements.txt
├── requirements-npu.txt
├── .gitignore
├── configs/                 # Default formal configs for all 4 optimizers
├── codeparrot_training/     # Data loading, training, optimizers, resume, export
├── scripts/                 # Asset prep, cleaning, tokenization, training, export
└── docs/images/             # Data statistics and convergence plots
```

Datasets, weights, run reports, caches, and state directories are ignored via `.gitignore`.
