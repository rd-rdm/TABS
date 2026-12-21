# CodeParrot：Ascend NPU 代码模型预训练

## 任务简介

本项目基于 PyTorch 和 Ascend NPU，从随机权重训练约 111M 参数的 Python 代码语言模型，覆盖数据清理、离线预分词、分布式训练、断点恢复和模型导出。复用 Hugging Face `codeparrot/codeparrot-small` 的 GPT-2 架构与 tokenizer，不加载官方预训练权重。

在相同初始化、数据顺序和训练预算下，对比 AdamW、LAMB、Muon 和 SignSGD 四种优化器，记录训练 loss、验证 loss、困惑度（PPL）、运行时长及峰值 HBM。Muon 用于 Transformer 内部矩阵参数，其他参数由辅助 AdamW 更新；SignSGD 在普通 DDP 梯度平均后取符号，不使用动量或梯度压缩。

本仓库提供训练主流程源码、四份配置和最终结果展示图。数据、tokenizer、模型权重及运行状态均由使用者在运行时准备；不包含外部仓库评测或代码生成评测。

## 数据集介绍

数据来自 [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean)，固定 revision 为 `35a59fb025bc0a102f7d96eac09d145b896d487b`，共 54 个压缩 JSONL 分片。处理流程如下：

1. 流式读取 Python 代码文件，规范化 CRLF、移除 NUL、过滤无效内容及高置信度秘密信息。
2. 对规范化内容计算 SHA-256，使用 SQLite 完成跨分片精确去重。
3. 按仓库名称哈希划分训练集和验证集，10,000 个桶中 50 个进入验证集；同一仓库始终属于同一侧。
4. 复用固定 tokenizer，为每份文档追加一个 EOS；输出连续 `uint16` token 数组和 `uint64` 文档偏移索引，不截断文档、不填充。

历史完整数据处理结果：

| 项目 | 数量 |
|---|---:|
| 原始记录 | 5,361,373 |
| 保留文档 | 5,328,190 |
| 去除精确重复 / 秘密信息记录 | 31,309 / 1,874 |
| 训练 / 验证文档 | 5,304,461 / 23,729 |
| 训练 token，含 EOS | 14,384,488,697 |
| 验证 token，含 EOS | 68,263,105 |
| 完整验证上下文 / 目标 token | 66,637 / 68,236,288 |

训练按分片以 1,024 步长读取 1,025 个 token，前 1,024 个作为输入，后 1,024 个作为目标。交叉熵在代码中显式计算，避免对目标再次移位。样本可跨同一分片内的文档边界，不跨分片或训练/验证边界；尾部不足一个窗口的 token 单独统计。

![全量数据清理与预分词规模](docs/images/data_tokenization.png)

## 模型架构介绍

模型为 decoder-only GPT-2，使用因果自注意力完成 next-token 预测。

| 参数 | 设置 |
|---|---:|
| 精确参数量 | 111,008,256 |
| Transformer 层数 / 注意力头数 | 12 / 12 |
| 隐藏维度 | 768 |
| 词表大小 | 32,768 |
| 上下文长度 | 1,024 |
| BOS / EOS token ID | 0 / 0 |
| 输入 embedding 与输出权重 | 共享 |

Tokenizer 与模型配置固定到 `codeparrot/codeparrot-small@e7e4f5d39319551a760f07c0e1035e379617c721`。官方配置中的 BOS/EOS 在构造训练模型时对齐为 tokenizer 的 0。

NPU 训练使用 FP32 参数、FP16 autocast 和 FP32 注意力保护。GPT-2 的原 CUDA autocast 保护不能关闭 NPU autocast，可能使注意力矩阵乘法以 FP16 执行并溢出。本项目在相应注意力计算范围内显式关闭 NPU autocast。此策略在训练和导出加载时保持一致。

## 收敛判定与训练设置

以训练 loss 趋势和相同训练预算终点的完整验证 loss / PPL 比较优化器效果。周期性子集验证用于选择 best checkpoint，完整验证用于报告 final 结果；不将不同训练步数的 best 结果混入 final 排名。

历史正式实验使用一个配对种子 `20260906`，每组在独立八卡节点上训练：

| 设置 | 值 |
|---|---:|
| 每卡 micro-batch / 梯度累积 | 8 / 16 |
| 有效全局 batch | 1,024 个上下文 |
| 每步目标 token | 1,048,576 |
| 总更新步数 | 27,436 |
| 每组总目标 token | 28,768,731,136 |
| Warmup 步数 / 最低学习率比例 | 275 / 0.1 |
| 权重衰减 / 梯度裁剪阈值 | 0.1 / 1.0 |
| 子集验证间隔 / 子集上下文数 | 250 步 / 16,384 |
| 完整验证步数 | 0、13,719、27,436 |

四份配置分别采用最终成功实验的学习率：AdamW `0.001`、LAMB `0.002`、Muon `0.02`（辅助 AdamW `0.0005`）、SignSGD `0.0002`。Checkpoint 保存权重、优化器、调度器、AMP scaler、各 rank 随机状态及采样游标。恢复要求配置、输入、代码、运行版本和卡数一致。

## 运行环境

历史硬件为每节点 8 张 Ascend 910、每卡 64 GB HBM；软件为 aarch64 Linux、Python 3.9、PyTorch 2.1.0、torch_npu 2.1.0.post8、CANN 8.3 系列，分布式通信使用 HCCL。

先准备与硬件及驱动兼容的 CANN Toolkit，然后安装依赖：

```bash
cd codeparrot
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-npu.txt
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

仅使用 CPU 时安装 `requirements.txt`。`torch-npu` wheel 必须与 Python、CPU 架构和 PyTorch 版本对应。项目不提供 CANN、驱动或基础镜像。

## 运行方法

下列命令均在项目根目录执行。命令行和配置中的相对路径按项目根目录解析；绝对路径可指向外部数据盘。原始压缩语料、清理语料、预分词结果和训练 checkpoint 均需要额外存储空间。

### 1. 准备原始数据和 tokenizer

```bash
python scripts/prepare_assets.py --only tokenizer
python scripts/prepare_assets.py --only data
```

默认写入 `artifacts/codeparrot-small-tokenizer` 和 `data/raw/codeparrot-clean`。下载器只获取固定版本的数据、tokenizer 和模型配置，不下载模型权重。可通过 `--raw-dir`、`--tokenizer-dir` 指定目录。数据集的来源与许可信息见其官方页面。

### 2. 清理、去重与仓库划分

以下数组供 Bash 复用清理和验证参数：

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

清理中断后，用相同命令继续处理已提交分片之后的数据。原始输入只读，SQLite、报告和锁文件均写入新指定的路径。

### 3. 预分词与完整校验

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

完整校验会重新分词并对照二进制内容，可能耗时较长。训练前必须存在成功的校验报告；训练还会核对清单、tokenizer 和数据文件哈希。中断后同样使用相同参数继续。

### 4. 启动训练

单机八卡正式配置：

```bash
HCCL_DETERMINISTIC=true HCCL_EXEC_TIMEOUT=600 \
torchrun --standalone --nnodes=1 --nproc_per_node=8 \
  scripts/train_codeparrot.py --mode ddp \
  --config configs/adamw.json --run-dir runs/adamw
```

将配置和运行目录分别替换为 `lamb`、`muon` 或 `signsgd` 即可训练其他优化器。不同训练任务必须使用不同运行目录。八卡命令会使用当前可见的全部八张卡。

单 NPU 短程运行：

```bash
python scripts/train_codeparrot.py --mode npu \
  --config configs/adamw.json --run-dir runs/adamw_1p \
  --max-steps 10 --micro-batch-size 1 --gradient-accumulation-steps 1 \
  --workers 0 --validation-contexts 8
```

CPU 短程运行：

```bash
python scripts/train_codeparrot.py --mode cpu \
  --config configs/adamw.json --run-dir runs/adamw_cpu \
  --max-steps 2 --micro-batch-size 1 --gradient-accumulation-steps 1 \
  --workers 0 --validation-contexts 1
```

CPU 自动使用 FP32。模型大小保持 111M，CPU 示例仍需要较多内存和计算时间。短程命令沿用默认 warmup；它们用于检查运行流程，训练 token 预算及学习率轨迹与正式实验不同，不用于复现结果表。初始和最终完整验证仍会执行，完整数据上验证可能明显长于短程训练。

主要参数：

| 参数 | 说明 |
|---|---|
| `--config` | 优化器和训练配置 JSON |
| `--run-dir` | 本次运行的独立目录 |
| `--mode` | `cpu`、单卡 `npu`、多卡 `ddp` |
| `--resume` | `none`、`auto` 或本次运行内的 checkpoint 路径 |
| `--stop-after-step` | 在指定绝对步数完成保存后停止，保持总预算不变 |
| `--max-steps`、`--seed` | 覆盖总更新步数或随机种子 |
| `--micro-batch-size`、`--gradient-accumulation-steps` | 每卡 batch 和累积次数 |
| `--data-dir`、`--verification-report` | 预分词目录及对应校验报告 |
| `--tokenizer-dir` | tokenizer 与模型配置所在目录 |
| `--workers`、`--validation-contexts` | 每 rank 数据 worker 数和验证子集大小 |

修改配置中的 `validation.full_steps` 可调整完整验证时点，训练结束始终执行完整验证。`runs/<名称>` 下保存 `report.json`、`state/metrics.jsonl`、`checkpoints/` 和 `output/`。默认保留最近三个 checkpoint、配置的里程碑及必要的 best checkpoint。

### 5. 中断与恢复

在原训练命令末尾追加 `--stop-after-step 1000`，可保存后主动停止；Ctrl-C 或 SIGTERM 也会请求在当前更新完成后保存。恢复时复用原配置和全部覆盖参数，移除停止参数并添加：

```bash
# 附加到原训练命令；run-dir、mode、卡数和其余参数保持一致。
--resume auto
```

`auto` 会检查 checkpoint 完整性，最新文件损坏时回退到较早的完整 checkpoint；配置或来源不一致时直接报错。也可以指定同一运行目录中的某个 checkpoint。恢复不会使用旧项目的历史实验状态。

### 6. 导出与离线加载

八卡训练完成后的导出示例：

```bash
HCCL_DETERMINISTIC=true HCCL_EXEC_TIMEOUT=600 \
torchrun --standalone --nnodes=1 --nproc_per_node=8 \
  scripts/export_model.py --mode ddp \
  --checkpoint runs/adamw/checkpoints/step_00027436 \
  --output runs/adamw/export/final
```

单卡和 CPU 导出分别使用 `python scripts/export_model.py --mode npu` 或 `--mode cpu`，再指定实际 checkpoint 和输出目录。导出会对比源模型与磁盘重载模型的完整验证 loss、1,024-token 上下文及缓存续算 logits，通过后原子发布。输出包含 safetensors 权重、tokenizer、数值策略、离线加载器及校验清单。

在项目环境内加载导出模型：

```python
from codeparrot_training.export_loading import load_export_model

model = load_export_model("runs/adamw/export/final", device="cpu")
```

在 NPU 上先导入 `torch_npu` 并选择设备，将 `device` 设置为 `npu:0`，在 `torch_npu.npu.amp.autocast()` 中推理。保持参数 FP32，不调用 `model.half()`；普通 `from_pretrained` 不会自动安装本项目的注意力保护。导出目录中也附有无需项目源码的独立加载示例。生成时显式设置 `use_cache=True`。

## 实验结果

以下为原完整项目修复后正式实验的历史结果，来自四组相同预算的 final checkpoint。精简版整理不重新执行完整预训练。

| 优化器 | 最终完整验证 loss | PPL | 正式活跃运行时长 | 峰值 HBM |
|---|---:|---:|---:|---:|
| AdamW | 1.086754 | 2.9646 | 24.23 小时 | 19.35 GiB |
| Muon | 1.143065 | 3.1364 | 24.42 小时 | 19.02 GiB |
| LAMB | 1.191024 | 3.2905 | 24.21 小时 | 19.34 GiB |
| SignSGD | 1.417170 | 4.1254 | 24.01 小时 | 18.50 GiB |

![四优化器正式训练 loss 收敛曲线](docs/images/optimizer_convergence.png)

图中是训练 loss：每 100 步取非重叠窗口均值，末尾 36 步单独成窗，横坐标为累计目标 token。表中是最终完整验证指标，二者统计口径不同。

在本次固定预算、单训练种子的条件下，AdamW 的最终验证 loss 最低，其次为 Muon、LAMB 和 SignSGD。运行时长只覆盖正式活跃训练，不含调参、失败尝试和后续验证；跨节点的小幅时差不能直接归因为优化器速度。单种子结果也不代表不同数据、模型规模及训练预算下的普遍排名。

## 项目目录

```text
codeparrot/
├── README.md
├── requirements.txt
├── requirements-npu.txt
├── .gitignore
├── configs/                 # 四种优化器的正式默认配置
├── codeparrot_training/     # 数据读取、训练、优化器、恢复与导出
├── scripts/                 # 资源准备、清理、预分词、训练与导出入口
└── docs/images/             # 数据处理汇总图与收敛图
```

数据、权重、运行报告、缓存及状态目录已加入 `.gitignore`。它们用于运行和恢复，不属于 GitHub 源码交付内容。
