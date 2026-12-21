# AI 训练算法测试基准（Algorithm Benchmark）

[项目简介](#1-项目简介) · [测试任务](#2-测试任务总览) · [目录结构](#3-测试任务目录结构) · [测试环境](#4-测试环境) · [快速开始](#5-快速开始) · [参考算法](#6-参考优化算法) · [评测方法](#7-评测方法与评价指标) · [评分规则](#8-评分规则) · [实验结果](#9-实验结果与测试报告) · [参考资料](#10-参考资料)

## 1. 项目简介

训练深度神经网络时，优化算法会影响收敛速度和最终模型质量。本项目在昇腾 NPU 平台上比较不同优化算法，评估它们达到相同质量目标所需的时间，以及在相同训练预算下取得的模型表现。

- **任务覆盖**　两个赛道包含 11 项测试，覆盖计算机视觉、自然语言处理、语音识别、科学计算和多模态学习。
- **算法对比**　选取 7 种参考优化算法，比较它们在不同模型架构和数据集上的收敛速度、训练稳定性及资源开销。
- **实验复现**　各任务提供独立的训练入口和实验配置。可从[结果索引](#9-实验结果与测试报告)查阅曲线、日志和报告，也可在普通电脑上[离线校验图文对齐实验](#5-3-校验实验结果)。

## 2. 测试任务总览

表中 ↑ 表示越高越好，↓ 表示越低越好。模型质量按各任务的核心指标评价，训练时间、吞吐量和显存开销另行统计。

### 2.1 一般性跨学科多任务赛道

| 测试任务 | 数据集 | 测试模型 | 损失函数 | 核心评价指标 | 项目入口 |
| --- | --- | --- | --- | --- | --- |
| 图像分类 | ImageNet-1K | ResNet-50 | Cross Entropy | Top-1 Accuracy ↑ | [ResNet](resnet/README.md) |
| 图像分类 | ImageNet-1K | ViT-B/32 | Cross Entropy | Top-1 Accuracy ↑ | [ViT](ImageNet-ViT/README.md) |
| 机器翻译 | WMT 2018（英译中） | Transformer | Cross Entropy | BLEU ↑ | [Translation](Translation/README.md) |
| 语音识别 | LibriSpeech 960 h 筛选版 | Conformer | CTC | WER ↓ | [Speech](speech/README.md) |
| 分子性质预测 | OGBG-molpcba | GCN | BCE | AP ↑ | [MPP-GNN](MPP-GNN/README.md) |
| 材料性质预测 | Matbench（8 项子任务） | CrystalGraphRegressor | MSE | MAE ↓ | [Material Simulation](material_simulation/README.md) |

### 2.2 大模型赛道

| 测试任务 | 数据集 | 测试模型 | 损失函数 | 核心评价指标 | 项目入口 |
| --- | --- | --- | --- | --- | --- |
| 稠密语言模型预训练 | C4 | Qwen3-0.6B | Cross Entropy | LM Loss ↓ | [Qwen3](qwen3_dense/README.md) |
| 混合专家语言模型预训练 | C4 | Qwen2 MoE 7B A1.5B | Cross Entropy | LM Loss ↓ | [Qwen2 MoE](qwen2_moe/README.md) |
| 代码语言模型预训练 | CodeParrot Clean | CodeParrot-small（111M） | Cross Entropy | LM Loss ↓ | [CodeParrot](codeparrot/README.md) |
| 文本到图像生成 | LAION-400M-filtered / MS-COCO 2014 验证子集 | Stable Diffusion v2 | MSE | FID ↓、CLIP Score ↑ | [Stable Diffusion](stable_diffusion/README.md) |
| 视觉语言模型图文对齐 | Open-Qwen2VL-Data 子集 | Qwen2-VL-2B | Cross Entropy | CE Loss ↓ | [VLM](vlm/README.md) |

## 3. 测试任务目录结构

```text
algorithm_benchmark/
├── resnet/                 # ResNet-50 图像分类
├── ImageNet-ViT/           # ViT-B/32 图像分类
├── Translation/            # Transformer 英译中
├── speech/                 # Conformer 语音识别
├── MPP-GNN/                # GCN 分子性质预测
├── material_simulation/    # Matbench 晶体性质回归
├── qwen3_dense/            # Qwen3 稠密语言模型预训练
├── qwen2_moe/              # Qwen2 混合专家语言模型预训练
├── codeparrot/             # Python 代码语言模型预训练
├── stable_diffusion/       # Stable Diffusion 文本到图像生成
└── vlm/                    # Qwen2-VL 图文对齐
```

## 4. 测试环境

### 4.1 硬件环境

| 配置项 | 实验环境 |
| --- | --- |
| AI 加速设备 | 华为昇腾 910 系列 NPU |
| 处理器架构 | 以 ARM64（aarch64）为主 |
| 训练规模 | 单机单卡、单机多卡及多机多卡 |
| 实验示例 | Qwen2-VL 图文对齐使用单节点 8 卡，Qwen2 MoE 预训练使用 8 节点共 64 卡 |

### 4.2 软件环境

| 软件组件 | 用途 |
| --- | --- |
| Linux、Python | 训练与评估程序的运行环境 |
| CANN | 昇腾计算运行时与算子库 |
| PyTorch、`torch_npu` | 模型训练与昇腾设备适配 |
| HCCL | 多设备集合通信 |
| Megatron-LM、MindSpeed、MindSpeed-LLM | 大语言模型并行训练与性能优化 |
| MindSpeed-MM | 多模态模型训练 |

各任务按需使用上表中的组件。驱动、CANN、PyTorch 和 `torch_npu` 的版本组合及安装步骤见[各任务说明](#2-测试任务总览)。

## 5. 快速开始

### 5.1 获取项目

```bash
git clone --depth 1 --branch master https://openi.pcl.ac.cn/TABS/algorithm_benchmark.git
cd algorithm_benchmark
```

以下两个示例均从仓库根目录执行，可独立运行。

### 5.2 运行测试任务

以 [MPP-GNN](MPP-GNN/README.md) 的分子性质预测为例。在有两张可用昇腾 NPU 的 Linux 节点上，按子项目说明配置 CANN、PyTorch、`torch_npu`、PyTorch Geometric 和 OGB。首次运行前，将 OGB 的 `ogbg-molpcba` 数据集准备到 `MPP-GNN/datasets/ogbg_molpcba/`。

以下命令使用设备 0 和 1，按 [AdamW 配置](MPP-GNN/configs/gcn/adamW.yaml)训练 100 轮。

```bash
(
  cd MPP-GNN || exit 1
  ASCEND_RT_VISIBLE_DEVICES=0,1 \
    torchrun --standalone --nproc_per_node=2 main.py \
    --cfg configs/gcn/adamW.yaml --repeat 1
)
```

训练结束后，主进程在日志中打印结果目录，其中的 `ogbg-molpcba_result.txt` 记录所选训练轮次的测试集 AP。其他优化器的参数见 [GCN 配置目录](MPP-GNN/configs/gcn/)。

### 5.3 校验实验结果

使用 Python 3.8 或更高版本即可校验 Qwen2-VL 的已有实验记录，无需 NPU、PyTorch 或原始训练数据。

```bash
python vlm/code/verify_results.py
```

校验程序会检查训练步数、验证曲线、最终指标、配对种子的数据顺序及源码哈希。成功时输出的 JSON 包含以下字段。

```json
{
  "ok": true,
  "trials": 12,
  "steps_per_trial": 100000,
  "source_files": 19,
  "paired_seeds": [42, 43, 44]
}
```

## 6. 参考优化算法

下表列出各赛道的参考优化算法。实际采用的学习率、权重衰减、动量和调度策略见各任务的实验配置。

| 优化算法 | 算法类别 | 一般性跨学科多任务赛道 | 大模型赛道 |
| --- | --- | :---: | :---: |
| AdamW | 自适应梯度优化 | ✓ | ✓ |
| NAdamW | 结合 Nesterov 动量的自适应梯度优化 | ✓ | — |
| Nesterov（NAG） | 加速梯度法 | ✓ | — |
| Heavy Ball（SGDM） | 动量梯度法 | ✓ | — |
| SignSGD | 符号梯度优化 | — | ✓ |
| LAMB | 逐层自适应优化 | — | ✓ |
| Muon | 基于矩阵正交化的优化 | — | ✓ |

## 7. 评测方法与评价指标

### 7.1 评测方法

| 评测方法 | 比较方式 | 任务示例 |
| --- | --- | --- |
| 达到目标质量的时间（Time-to-Target） | 在相同评估集和评估间隔下，比较首次观测到达标时的累计训练时间 | Stable Diffusion 要求同一次评估中 FID ≤ 90 且 CLIP Score ≥ 0.15 |
| 固定预算下的模型质量（Fixed-Budget Evaluation） | 固定训练步数、全局批量和序列长度，或固定处理的有效 Token 总数，比较预算结束时的模型质量 | Qwen2 MoE 训练 4,769 步，CodeParrot 训练 27,436 步，分别比较各自的最终验证损失 |

英译中实验的耗时表采用验证集 BLEU ≥ 25，任务设计目标为 BLEU ≥ 26。语音识别的部分续训实验在验证集 WER 进入平台期后停止，单独报告停止时间和最终 WER。

### 7.2 评价指标

| 评价维度 | 指标 | 用途 |
| --- | --- | --- |
| 模型质量 | [任务总览](#2-测试任务总览)中的核心指标 | 评价分类、预测或生成质量 |
| 收敛效率 | 达标时间、训练步数、训练轮数 | 衡量达到目标质量的训练成本 |
| 计算效率 | 训练吞吐量、单步训练时间 | 衡量单位时间处理的样本或 Token 数及每步开销 |
| 资源开销 | 峰值显存占用 | 衡量训练期间的设备内存需求 |
| 训练稳定性 | 损失曲线、重复实验的指标波动、发散次数 | 观察训练稳定性和重复实验的一致性 |

语言模型的 LM Loss 按各任务指定的数据划分计算。Qwen3 的目标为测试集 LM Loss ≤ 3.0，Qwen2 MoE 和 CodeParrot 报告验证集 LM Loss。只有使用相同语料、分词方式和评估协议的结果才适合直接比较。Qwen2-VL 在图文对齐阶段仅更新视觉编码器，以固定验证集上的交叉熵（CE Loss）评价模型。

### 7.3 实验设置与统计方法

下列原则用于设计对照实验。各项已发布结果的具体设置见[实验记录](#9-实验结果与测试报告)。

- **对照条件**　同一任务内固定数据划分、模型初始化、设备配置和计算精度，记录各优化器的超参数及调参预算。
- **计时范围**　区分纯训练时间和端到端耗时，注明是否计入预热、评估及检查点保存与恢复。
- **重复实验**　按任务协议报告随机种子、重复次数和汇总方法。Qwen2-VL 报告 3 个配对种子的均值和样本标准差。材料性质预测按 5 折、每折 10 个种子评测，按各性质的原始单位分别报告 MAE。
- **检查点选择**　区分预算终点和验证集表现最佳的检查点。材料任务按验证集 MAE 选择检查点，CodeParrot 则以预算终点的完整验证结果比较优化器。

## 8. 评分规则

### 8.1 单任务评分

在任务 *i* 上，单任务得分等于最快参考算法的达标时间除以待测算法的达标时间。

> **Rᵢ = min { T(a, i) | a ∈ Aᵢ } / T(TAG, i)**

其中，Aᵢ 是任务 *i* 的参考算法集合，T(a, i) 是算法 *a* 在该任务上的达标时间，TAG 表示待测算法。

得分为 1 表示两者用时相同，得分大于 1 表示待测算法更快。例如，最快参考算法用时 100 分钟，待测算法用时 80 分钟，则该项得分为 **100 / 80 = 1.25**。

### 8.2 多任务综合评分

在预先确定的 *n* 个可比任务上，待测算法的综合得分为各单任务得分的算术平均。

> **R = (R₁ + R₂ + … + Rₙ) / n**

### 8.3 评分适用范围

相对耗时评分适用于目标质量、计时范围及重复实验统计规则一致的任务。固定预算下的最终质量、平台期停止时间和多折误差单独报告。

未达标时，记录最后一次评估结果、已用时间及停止原因，区分预算耗尽、超时、训练发散和人为终止。若缺少有效达标时间且任务未约定失败处理规则，保留各项结果和失败记录，暂不计算综合得分。

## 9. 实验结果与测试报告

| 测试模型 | 配置与运行 | 结果与分析 | 详细说明与报告 |
| --- | --- | --- | --- |
| ResNet-50 | [单卡训练](resnet/pytorch_resnet50_apex.py) | [Top-1 曲线](resnet/results/acc1_vs_time.png) · [全部曲线](resnet/results/) | [实验说明](resnet/README.md) |
| ViT-B/32 | [训练入口](ImageNet-ViT/vit_train.py) | [按训练轮数](ImageNet-ViT/p4.png) · [按累计时间](ImageNet-ViT/p5.png) | [实验说明](ImageNet-ViT/README.md) |
| Transformer | [训练参数](Translation/config.py) | [BLEU 达标耗时](Translation/README.md#user-content-测试结果) · [实验记录](Translation/experiment/) | [实验说明](Translation/README.md) |
| Conformer | [优化器配置](speech/configs/optimizers/) | [WER 对比](speech/results/20260922/comparisons/seed42_updated_adamw/seed42_comparison.png) · [数值汇总](speech/results/20260922/results.json) | [实验索引](speech/results/20260922/README.md) |
| GCN | [优化器配置](MPP-GNN/configs/gcn/) | [AP 对比](MPP-GNN/images/4.png) | [实验说明](MPP-GNN/README.md) |
| CrystalGraphRegressor | [实验设计](material_simulation/experiment/campaign_spec.py) | [图表复算脚本](material_simulation/report_results.py) | [实验说明](material_simulation/README.md) |
| Qwen3-0.6B | [预训练示例](qwen3_dense/code/examples/mcore/qwen3/pretrain_qwen3_0point6b_4K_ptd.sh) | [训练日志](qwen3_dense/result/) | [评测报告](qwen3_dense/code/README.md) |
| Qwen2 MoE 7B A1.5B | [模型配置](qwen2_moe/configs/qwen2_moe.sh) | [验证指标](qwen2_moe/img/validation.png) · [吞吐量](qwen2_moe/img/throughput.png) | [在线报告](qwen2_moe/README.md) · [Word 报告](megatron_update/reports/测试报告-qwen2-moe-7b-a1.5b.docx) |
| CodeParrot-small | [训练配置](codeparrot/configs/) | [收敛曲线](codeparrot/docs/images/optimizer_convergence.png) | [实验说明](codeparrot/README.md) |
| Stable Diffusion v2 | [训练配置](stable_diffusion/configs/train_01x08x08.yaml) | [质量曲线](stable_diffusion/img/fig2_metrics_vs_steps.png) · [验证日志](stable_diffusion/logs/) | [实验说明与日志复核](stable_diffusion/README.md) |
| Qwen2-VL-2B | [实验协议](vlm/results/protocol.json) | [逐次结果](vlm/results/results.csv) · [汇总统计](vlm/results/results.json) | [实验说明](vlm/README.md) |

Stable Diffusion 报告未注明 CLIP 分值的缩放方式。复核联合达标步数时，使用日志中同一步的 `validation/fid` 和 `validation/clip` 原始记录。

## 10. 参考资料

- **数据集**　[ImageNet](https://www.image-net.org/)、[WMT 2018](https://www.statmt.org/wmt18/translation-task.html)、[LibriSpeech](https://www.openslr.org/12/)、[OGB](https://ogb.stanford.edu/docs/graphprop/)、[Matbench](https://github.com/materialsproject/matbench)、[C4](https://huggingface.co/datasets/allenai/c4)、[CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean)。
- **模型与实现**　[PyTorch Image Models](https://github.com/huggingface/pytorch-image-models)、[ChineseNMT](https://github.com/hemingkx/ChineseNMT)、[Conformer 论文](https://arxiv.org/abs/2005.08100)、[Qwen3](https://github.com/QwenLM/Qwen3)、[Open-Qwen2VL](https://github.com/Victorwz/Open-Qwen2VL)。
- **相关基准**　[MLPerf Stable Diffusion](https://github.com/mlcommons/training/tree/master/retired_benchmarks/stable_diffusion)、[AlgoPerf](https://github.com/mlcommons/algorithmic-efficiency)。
- **历史版本**　[原始任务表与参考耗时（Markdown 原文，a41b5a38）](https://openi.pcl.ac.cn/TABS/algorithm_benchmark/raw/commit/a41b5a38651df55f4c1367d4bf2c4aaf3b1629d3/README.md)。
