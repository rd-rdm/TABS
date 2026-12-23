# Materials Science Simulation · Matbench Crystal Property Regression Optimizer Benchmark

[← Back to AI Training Algorithm Benchmark Home](../README.md)

This directory contains the optimizer benchmark for materials science simulation. Inputs are crystal structures and outputs are continuous material property values. All eight subtasks share the three-layer crystal graph regression model `CrystalGraphRegressor`, trained with MSE on standardized targets, checkpoint-selected by validation MAE in original units, and evaluated on test MAE and RMSE.

All eight tasks use the same model and evaluation pipeline, reporting errors in each task's native unit. The formation energy task additionally tracks the time for validation MAE to first reach 0.10 eV/atom (used solely for formation energy analysis).

## Task Entry Points

Pick a task identifier (`--task`) from the table below for data preparation. The preparation script loads structures and targets and builds caches for the five official folds. During training, pass `--cache "$RUN/cache/$TASK/fold${FOLD}.pt"` to select the task and fold. All eight tasks share a single training entry point. [Task Definitions](experiment/campaign_spec.py) · [Data Preparation](experiment/prepare_campaign_data.py) · [Training Entry](experiment/train.py)

| Prediction Task | Task ID (`--task`) | Unit | Convergence Figure |
| --- | --- | --- | --- |
| Crystal formation energy (per atom) | `matbench_mp_e_form` | eV/atom | Figure 1 (top row) |
| Crystal band gap | `matbench_mp_gap` | eV | Figure 1 (bottom row) |
| Shear modulus (VRH, log) | `matbench_log_gvrh` | log₁₀(GPa) | Figure 2 (top row) |
| Bulk modulus (VRH, log) | `matbench_log_kvrh` | log₁₀(GPa) | Figure 2 (bottom row) |
| Perovskite formation energy (per unit cell) | `matbench_perovskites` | eV/unit cell | Figure 3 (top row) |
| Highest-frequency optical phonon peak | `matbench_phonons` | cm⁻¹ | Figure 3 (bottom row) |
| Refractive index | `matbench_dielectric` | dimensionless | Figure 4 (top row) |
| 2D material exfoliation energy | `matbench_jdft2d` | meV/atom | Figure 4 (bottom row) |

See the [Matminer Dataset Summary](https://hackingmaterials.lbl.gov/matminer/dataset_summary.html) for original target definitions.

## Code Layout

| Purpose | Entry Point | Notes |
| --- | --- | --- |
| Configure main campaign & single-factor sweeps | [campaign_spec.py](experiment/campaign_spec.py) | `DATASETS` defines sample counts and graph args; `BASE` defines the baseline; `SWEEPS` defines the four sweep grids |
| Prepare crystal graphs & 5 official folds | [prepare_campaign_data.py](experiment/prepare_campaign_data.py) · [data.py](experiment/ascend_bench/data.py) | Pass `--task` from the table to generate `cache/<task>/fold0.pt`–`fold4.pt` and shared graph cache |
| Inspect model or run a single job | [model.py](experiment/ascend_bench/model.py) · [train.py](experiment/train.py) | `CrystalGraphRegressor` is shared across all 8 tasks; `--cache` picks data, `--optimizer` picks optimizer |
| Optimizer implementations | [optim.py](experiment/ascend_bench/optim.py) | `build_optimizer` maps `adamw` → `torch.optim.AdamW`, `nadamw` → `NAdamW`; `nag` (Nesterov) and `sgdm` (Heavy Ball) use `SGDW` |
| Run full campaign and sweeps | [run_campaign.py](experiment/run_campaign.py) | `--plan-only` generates the deduplicated plan; `--devices` assigns NPU devices |
| Analyze hyperparameters & reproduce report plots | [analyze_campaign.py](experiment/analyze_campaign.py) · [report_results.py](report_results.py) | Summarizes validation metrics/failures per grid value and regenerates Figures 1–4 and report tables |

## Experiment Design

| Experiment | Setup | Unique Runs |
| --- | --- | ---: |
| Unified Baseline | 8 datasets × 4 optimizers × 5 official folds × 10 seeds | 1,600 |
| Single-Factor Sensitivity | Official fold 0, first 5 seeds; vary LR, batch size, momentum/β₁, or weight decay one at a time | 3,200 |
| Total | 160 baseline runs shared across both sets | 4,800 |

Training seeds range from `20260903` to `20260912`. Each fold reserves 10% of the official training split as validation using fixed split seed `20260903`. Baseline settings: LR `0.01`, batch size `128`, momentum/β₁ `0.9`, β₂ `0.999`, weight decay `1e-5`, 5% step warmup, cosine decay to 5% of peak LR. Main runs evaluate the official test fold using the lowest validation-MAE checkpoint; sensitivity comparisons use validation metrics. Full grids and graph parameters are defined in [campaign_spec.py](experiment/campaign_spec.py).

## Running on Ascend Nodes

Enter this directory from the `TABS` repository root and run all commands below from here. Original experiments ran on Linux aarch64, Python 3.12.13, CANN 9.0.1, PyTorch `2.10.0+cpu`, `torch-npu` `2.10.0.post2`, PyG 2.6.1, Matbench 0.6, and pymatgen 2026.5.4 in BF16 precision. Reuse an existing Ascend environment when possible. [Requirements](requirements.txt)

```bash
cd material_simulation
python experiment/check_env.py --all-devices
RUN="$PWD/output"
CACHE="$PWD/source_cache"
mkdir -p "$CACHE"
python experiment/run_campaign.py --campaign "$RUN" --source-cache "$CACHE" --plan-only
```

The final command only generates the execution plan and should report 4,800 unique runs. `--source-cache` accepts either a reusable fold-0 graph cache directory or an empty directory. New caches, checkpoints, and logs are written under `$RUN` (use persistent storage with sufficient space).

Graph construction fetches official datasets via Matbench on first use. For offline nodes, run the snippet below on an internet-connected machine, copy the eight `.json.gz` files to the node, and set `MATMINER_DATA` to that directory. For offline dependency installation, run `python -m pip install --no-index --find-links /path/to/wheelhouse -r requirements.txt` with wheels matching the node OS, architecture, and Python version.

```bash
export MATMINER_DATA="$PWD/raw_data"
mkdir -p "$MATMINER_DATA"
python - <<'PY'
from experiment.campaign_spec import DATASETS
from matminer.datasets import load_dataset

for task in DATASETS:
    load_dataset(task)
PY
```

**Single-task example**: Runs the AdamW baseline on fold 0 of 2D material exfoliation energy. Change `TASK` to any task ID above, `OPT` to `adamw` / `nadamw` / `nag` / `sgdm`, and `FOLD` to `0`–`4`. Each combination writes to its own output directory with `history.csv` (per-epoch curves) and `metrics.json` (test results and timing).

```bash
TASK=matbench_jdft2d
OPT=adamw
FOLD=0
SEED=20260903
python experiment/prepare_campaign_data.py --campaign "$RUN" --source-cache "$CACHE" \
  --task "$TASK" --workers 1
ASCEND_RT_VISIBLE_DEVICES=0 python experiment/train.py \
  --cache "$RUN/cache/$TASK/fold${FOLD}.pt" --output-dir "$RUN/examples/${TASK}/${OPT}/fold${FOLD}_s${SEED}" \
  --optimizer "$OPT" --lr 0.01 --epochs 50 --batch-size 128 --seed "$SEED" \
  --num-workers 2 --precision bf16 --device npu:0 --eval-test
```

**Full campaign**: Each assigned device runs an independent configuration. Pass allocated device IDs via `--devices` (e.g., `0` or `0,1,2,3,4,5,6,7`). Re-running the same command with the same `$RUN` directory resumes progress.

```bash
python experiment/run_campaign.py --campaign "$RUN" --source-cache "$CACHE" --devices 0,1,2,3,4,5,6,7
```

The scheduler prepares each dataset automatically. On the original node, parallel graph construction for perovskites encountered shared-memory exhaustion; run the preparation command above with `--task matbench_perovskites --workers 1` beforehand to construct it serially (this only changes construction parallelism).

## Recomputing Report Plots from Existing Results

With raw run records available, plots and tables can be regenerated on a standard CPU machine with NumPy and Matplotlib. Point `--campaign` to either a full campaign directory or a main-experiment snapshot containing `main_plan.json` and `runs/` (where each run contains `metrics.json` and `history.csv`).

```bash
python report_results.py --campaign /path/to/campaign_or_snapshot --output report_output
```

| Output File | Contents |
| --- | --- |
| `fig_1.png`–`fig_4.png` | Figures 1–4: standardized training MSE and original-unit validation MAE across all 8 datasets (mean over 50 runs, shaded IQR) |
| `main_summary.csv`, `main_folds.csv` | Test MAE, RMSE, best epoch, cross-fold variance, and wall-clock time (Tables 4–10) |
| `formation_threshold.csv` | Table 11: epoch and cumulative pure training time to first reach formation energy val MAE ≤ 0.10 eV/atom |
| `sensitivity_design.csv` | Table 12: grid values for the four single-factor sweeps |
| `status_counts.csv` | Unique run counts and terminal statuses covered by the input records |

When given only a main-experiment snapshot, only runs inside the snapshot are tallied. If you also have the final `status.json` from the same campaign, append `--final-status /path/to/status.json` to reconstruct Table 13. Pinpointing divergence per hyperparameter value requires individual run termination logs.

To compare validation error, completion counts, and failure counts by hyperparameter value, run the command below on a full campaign directory containing `plan.json` and `runs/`. Outputs are written to `analysis/`, including `sensitivity_summary.csv` grouped by dataset, optimizer, parameter, and value.

```bash
python experiment/analyze_campaign.py --campaign /path/to/full_campaign
```
