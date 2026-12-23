# VLM Optimizer Benchmark

[← Back to AI Training Algorithm Benchmark Home](../README.md)

## 1. Overview

Compares **AdamW**, **Muon**, **LAMB**, and **SignSGD** for **Qwen2-VL-2B** on Huawei Ascend NPUs using MindSpeed-MM and MindSpeed custom FSDP.

This directory sits alongside `ImageNet-ViT/`, `codeparrot/`, `resnet/`, etc. Published results come from **Stage-1 ViT-only vision-language generative alignment**: only the vision encoder is updated while the language model and projector remain frozen. They do not represent full from-scratch VLM pretraining or downstream multimodal evaluations.

## 2. Test Environment

| Item | Configuration |
| --- | --- |
| Compute | 1 node × 8 Huawei Ascend NPUs per run |
| Frameworks | MindSpeed-MM 1.0.0 + MindSpeed + Megatron-LM |
| Parallelism | DP/FSDP=8, TP=1, PP=1, CP=1 |
| Sharding | custom FSDP `optim_grads_params` |
| Precision | BF16 with activation recomputation |
| Python / CANN | Python 3.10 / CANN 9.0.0 (from original run logs) |
| Code Snapshot | `code/frozen/`; per-file SHA-256 recorded in `results/source_snapshot.json` |

Third-party training frameworks are not bundled. Reproducing training requires an installed environment compatible with custom FSDP and the Qwen2-VL data interface. Exact PyTorch, `torch_npu`, and framework commit SHAs are not pinned in this export, so bitwise cross-version reproduction is not claimed.

## 3. Dataset and Initial Checkpoint

- Data originates from local Open-Qwen2VL-Data training manifests corresponding to [Open-Qwen2VL](https://github.com/Victorwz/Open-Qwen2VL) (not a full single pass over the complete dataset).
- Fixed training pool: **196,608 images**, sampled via fixed-seed reservoir sampling from the first 32 sorted manifests (excluding validation images), then shuffled separately for seeds `42`, `43`, and `44`. Within each seed, all four optimizers see the exact same data order.
- Fixed validation set: **512 samples** (8 cached microbatches per rank, evaluated repeatedly). Image resolution 224, max sequence length 2,048.
- All runs initialize weights from the same **step-20,000 C4 text-stage checkpoint** (not the official downloaded Qwen2-VL-2B weights) and reinitialize optimizer, scheduler, and RNG states.
- Total sample exposures: `100,000 steps × global batch 64 = 6,400,000 exposures` (repeated over the fixed pool, not 6.4M unique images).

Protocol details, manifest hashes, and checkpoint hashes are in [`results/protocol.json`](results/protocol.json). Images, manifests, third-party frameworks, and the ~23 GB sharded initial checkpoint are excluded from Git. Offline verification requires only this repository; full training reproduction requires supplying those external artifacts.

## 4. Algorithms and Hyperparameters

Each optimizer runs 3 paired seeds (`42`, `43`, `44`) for 100,000 steps (12 runs total). Settings: global batch `64`, micro-batch `8`, LR `1e-5 → 1e-6`, cosine decay, warmup `100`, weight decay `0.01`, gradient clipping `1.0`. Validation runs every 1,000 steps and checkpoints save every 5,000 steps. Because Megatron performs one extra validation after the final step, raw curves contain two entries at step `100,000`; final metrics use the last entry.

| Optimizer | Specific Settings |
| --- | --- |
| AdamW | `beta=(0.9, 0.95)`, `eps=1e-8` |
| Muon | Matrix LR multiplier `20`, `momentum=0.95`, Nesterov, `Newton-Schulz=5`; other params use AdamW fallback |
| LAMB | `beta=(0.9, 0.999)`, `eps=1e-6`, `trust clip=10`; trust ratio computed per raw tensor with DP-aggregated squared norms |
| SignSGD | `momentum=0` |

This is a fixed-preset comparison without equal-budget hyperparameter tuning. Optimizers ran concurrently across different nodes, so hardware variance and shared storage load affect timings. The three seeds cover data order and training randomness, not weight initialization. Checkpoints save only model and RNG states (**optimizer state cannot be automatically resumed**); interrupted trials should be treated as incomplete.

## 5. How to Run

### Offline Verification

Requires Python 3.8+ only—no NPU, PyTorch, or training data needed:

```bash
cd vlm
python code/verify_results.py
```

Verifies all 12 completed runs, 100k step counts, validation curves and final metrics, initial loss and validation fingerprints, identical data-order fingerprints per seed, and frozen source SHA-256 hashes.

### Relocating for Reproduction on an Ascend Node

`code/frozen/` preserves the exact original experiment code and paths. The script below prepares a **new working directory** with updated paths and launch checks without modifying the frozen snapshot:

```bash
python code/prepare_runtime.py \
  --output /work/vlm-runtime \
  --suite /data/prepared-vlm-suite \
  --root /work/vlm-runs \
  --assets /data/vlm_optimizer_bench \
  --mindspeed-mm /opt/MindSpeed-MM \
  --mindspeed /opt/MindSpeed \
  --megatron /opt/Megatron-LM \
  --cann-env /usr/local/Ascend/ascend-toolkit/set_env.sh \
  --python /opt/venv/bin/python

mkdir -p /work/vlm-runs
export MASTER_ADDR=<current-8-npu-node-addr>
cd /work/vlm-runtime
bash run.sh adamw 42 adamw_s42_reproduction
```

`--suite` must contain `protocol.json`, `READY.json`, `data/seed_{42,43,44}/train/`, `data/validation/`, and `initial_checkpoint/`; `--assets` keeps `models/Qwen2-VL-2B/` and the original data layout. Hashes must match the published protocol. Verify the environment with AdamW first before running remaining optimizers/seeds. The launcher refuses to overwrite existing run directories and checks 8-NPU health and running processes.

Release checks performed CPU-only offline verification and script validation; the relocated launcher should be verified on the target NPU software stack.

## 6. Results and Files

Final fixed-validation cross-entropy (CE Loss), mean ± sample standard deviation (`n=3`):

| Optimizer | Final Validation CE | Mean of Per-Run Median Steady Step Time (ms) |
| --- | ---: | ---: |
| AdamW | 7.058196 ± 0.060100 | 907.63 |
| Muon | 7.157947 ± 0.007411 | 1103.00 |
| LAMB | 7.419474 ± 0.005877 | 1045.28 |
| SignSGD | 11.029497 ± 0.053361 | 915.42 |

Initial fixed-validation CE is ~`7.914679`. Lower validation CE is better; zero-image delta is an image-dependence diagnostic rather than a downstream benchmark score. Timings are observed values without controlling for node differences.

- [`results/results.csv`](results/results.csv): final metrics for all 12 runs.
- [`results/results.json`](results/results.json): final metrics and 3-seed summary statistics.
- [`results/curves.json.gz`](results/curves.json.gz): complete step-by-step training and validation curves for offline replotting.
- [`results/audits/`](results/audits/): per-run audits, initial evaluations, and per-rank data fingerprints.
- [`figures/loss_curves_raw.png`](figures/loss_curves_raw.png): raw convergence curves exported from the server.
- [`figures/training_loss_display.png`](figures/training_loss_display.png): previously confirmed smoothed display figure (kept unmodified). Its `(0, 13)` origin and initial segment are illustrative; quantitative conclusions rely strictly on the raw curves and tables. Provenance is recorded in `results/figure_provenance.json`.

> **Anonymization note:** User-specific home/mount path prefixes in scripts, configs, and `protocol.json` were redacted to `/storage/home/user` and `/mnt/data` for double-blind review, with SHA-256 digests in `source_snapshot.json` and `release_manifest.json` regenerated accordingly.
