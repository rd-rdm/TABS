# 材料科学模拟 · Matbench 晶体性质回归优化器基准

[← 返回 AI 训练算法测试基准首页](../README.md)

本目录对应材料科学模拟任务优化器基准测试。输入为晶体结构，输出为一个连续的材料性质值。八项任务共用三层晶体图回归模型 `CrystalGraphRegressor`，按标准化目标计算训练 MSE，以原单位验证 MAE 选择检查点，主实验报告测试 MAE 和 RMSE。

八项任务使用相同的模型和评测流程，各自按目标单位报告误差。形成能任务另行统计验证 MAE 首次达到 0.10 eV/原子的时间。该阈值仅用于形成能分析。

## 八个材料任务对应入口

从下表选取任务标识，作为数据准备命令的 `--task`。准备程序按标识读取结构和目标值，生成五个官方折的缓存。训练时通过 `--cache "$RUN/cache/$TASK/fold${FOLD}.pt"` 选择任务和折。八项任务共用同一个训练入口。[任务定义](experiment/campaign_spec.py) · [数据准备](experiment/prepare_campaign_data.py) · [训练入口](experiment/train.py)

| 预测任务 | 任务标识（`--task`） | 目标单位 | 报告收敛图 |
| --- | --- | --- | --- |
| 晶体形成能（每原子） | `matbench_mp_e_form` | eV/原子 | 图 1 上排 |
| 晶体带隙 | `matbench_mp_gap` | eV | 图 1 下排 |
| 剪切模量（VRH，对数） | `matbench_log_gvrh` | log₁₀(GPa) | 图 2 上排 |
| 体积模量（VRH，对数） | `matbench_log_kvrh` | log₁₀(GPa) | 图 2 下排 |
| 钙钛矿形成能（每晶胞） | `matbench_perovskites` | eV/晶胞 | 图 3 上排 |
| 声子态密度中的最高频光学声子峰 | `matbench_phonons` | cm⁻¹ | 图 3 下排 |
| 折射率 | `matbench_dielectric` | 无量纲 | 图 4 上排 |
| 二维材料剥离能 | `matbench_jdft2d` | meV/原子 | 图 4 下排 |

各预测目标的原始定义见 [Matminer 数据集说明](https://hackingmaterials.lbl.gov/matminer/dataset_summary.html)。

## 代码

| 任务 | 代码入口 | 如何选择 |
| --- | --- | --- |
| 配置统一主实验或单因素扫描 | [campaign_spec.py](experiment/campaign_spec.py) | `DATASETS` 定义样本数和构图参数，`BASE` 定义统一基线，`SWEEPS` 定义四类扫描取值 |
| 准备晶体图和五个官方折 | [prepare_campaign_data.py](experiment/prepare_campaign_data.py) · [data.py](experiment/ascend_bench/data.py) | 传入表中的 `--task`，生成 `cache/<任务标识>/fold0.pt`～`fold4.pt` 及共享图缓存 |
| 查看模型或运行一次训练 | [model.py](experiment/ascend_bench/model.py) · [train.py](experiment/train.py) | `CrystalGraphRegressor` 用于八个任务；`--cache` 选择数据，`--optimizer` 选择算法 |
| 查看四个优化器的实现 | [optim.py](experiment/ascend_bench/optim.py) | `build_optimizer` 将 `adamw` 映射到 `torch.optim.AdamW`，`nadamw` 映射到 `NAdamW`；`nag`（Nesterov）和 `sgdm`（Heavy Ball）由 `SGDW` 实现 |
| 按冻结方案运行主实验和扫描 | [run_campaign.py](experiment/run_campaign.py) | `--plan-only` 生成去重计划，`--devices` 指定执行设备 |
| 分析超参数或复算报告图表 | [analyze_campaign.py](experiment/analyze_campaign.py) · [report_results.py](report_results.py) | 前者按参数档位汇总验证指标及失败数，后者生成上表的四张收敛图和报告数表 |

## 实验设计

| 实验 | 设置 | 唯一运行数 |
| --- | --- | ---: |
| 统一配置 | 8 个数据集 × 4 种优化器 × 5 个官方折 × 10 个训练种子 | 1,600 |
| 单因素敏感性 | 官方第 0 折、前 5 个种子，逐项改变学习率、批量大小、动量或 β₁、权重衰减 | 3,200 |
| 合计 | 两类实验共享 160 次基线运行 | 4,800 |

训练种子为 20260903～20260912。每折从官方训练集划出 10% 作验证集，划分种子固定为 20260903。基线采用学习率 0.01、批量 128、动量或 β₁ 0.9、β₂ 0.999、权重衰减 1e-5。按更新步数预热 5%，再以余弦衰减到峰值学习率的 5%。主实验用验证 MAE 最低的检查点评估官方测试折，敏感性比较使用验证指标。全部参数取值和构图设置见 [campaign_spec.py](experiment/campaign_spec.py)。

## 在昇腾节点运行

从 `algorithm_benchmark` 总仓库根目录先进入本任务目录，后续命令均在这里执行。原实验使用 Linux aarch64、Python 3.12.13、CANN 9.0.1、PyTorch 2.10.0+cpu、torch-npu 2.10.0.post2、PyG 2.6.1、Matbench 0.6 和 pymatgen 2026.5.4，训练精度为 BF16。优先复用已配置的昇腾环境。[依赖说明](requirements.txt)

```bash
cd material_simulation
python experiment/check_env.py --all-devices
RUN="$PWD/output"
CACHE="$PWD/source_cache"
mkdir -p "$CACHE"
python experiment/run_campaign.py --campaign "$RUN" --source-cache "$CACHE" --plan-only
```

最后一条命令仅生成计划，应显示 4,800 次唯一运行。`--source-cache` 指向可复用的第 0 折图缓存目录，也可以传入空目录。新建的图缓存、模型和运行记录写入 `$RUN`，应选用有足够空间的持久磁盘。

首次构图会通过 Matbench 加载官方数据。离线节点可在联网的 Matbench 环境中运行下面的命令，把生成的八个 `.json.gz` 原样复制到节点，并在节点上设置 `MATMINER_DATA` 指向它们所在的目录。离线补装 Python 依赖时，在已配置昇腾和 Matbench 的环境中执行 `python -m pip install --no-index --find-links /path/to/wheelhouse -r requirements.txt`，wheel 需匹配节点的系统、架构和 Python 版本。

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

**单任务示例。** 下面运行二维材料剥离能第 0 折的 AdamW 基线。替换 `TASK` 可运行表中任一任务，`OPT` 可取 `adamw`、`nadamw`、`nag` 或 `sgdm`，`FOLD` 可取 0～4。每个组合按任务、算法、折和种子生成独立输出目录，其中 `history.csv` 记录逐轮曲线，`metrics.json` 记录测试结果和耗时。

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

**运行整批实验。** 每个设备独立运行一个配置。`--devices` 填写分配给作业的设备编号，可只写 `0`。使用同一命令和运行目录可续跑。

```bash
python experiment/run_campaign.py --campaign "$RUN" --source-cache "$CACHE" --devices 0,1,2,3,4,5,6,7
```

调度器会准备各数据集。原节点在钙钛矿数据集并行构图时遇到过共享内存不足，可在启动整批实验前，用上面的准备命令指定 `--task matbench_perovskites --workers 1` 串行构图。该设置只改变构图并行度。

## 从已有结果复算报告

有原始记录时，可在普通电脑上直接出图。安装 NumPy 和 Matplotlib，将下面的输入目录改为完整实验目录，或含 `main_plan.json` 和 `runs/` 的主实验快照。每条主实验记录应包含 `metrics.json` 和 `history.csv`。

```bash
python report_results.py --campaign /path/to/campaign_or_snapshot --output report_output
```

| 输出文件 | 对应内容 |
| --- | --- |
| `fig_1.png`～`fig_4.png` | 报告图 1～4，八个数据集的标准化训练 MSE 和原单位验证 MAE。曲线为 50 次运行的均值，阴影为四分位区间 |
| `main_summary.csv`、`main_folds.csv` | 测试 MAE、RMSE、最佳轮次、折间波动及墙钟耗时，对应表 4～10 |
| `formation_threshold.csv` | 表 11，首次达到形成能验证 MAE ≤ 0.10 eV/atom 的轮次与累计纯训练时间 |
| `sensitivity_design.csv` | 表 12 对应的四类单因素扫描取值 |
| `status_counts.csv` | 输入记录覆盖的各组唯一运行数及终态计数 |

仅有主实验快照时，默认只统计快照覆盖的运行。如另存有同一批实验的最终 `status.json`，可在命令末尾加 `--final-status /path/to/status.json`，用终态总数与已核对的主实验数还原表 13。按参数档位定位发散则需要各次运行的终止记录。

要按参数档位比较验证误差、完成数和失败数，请对含 `plan.json` 及对应 `runs/` 的完整实验目录执行以下命令。结果位于该目录下的 `analysis/`，其中 `sensitivity_summary.csv` 按数据集、优化器、参数和取值分组。

```bash
python experiment/analyze_campaign.py --campaign /path/to/full_campaign
```
