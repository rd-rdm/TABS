# LibriSpeech Conformer 语音识别算法测试

[← 返回 AI 训练算法测试基准首页](../README.md)

本页按“测试任务简介、数据集介绍、模型架构介绍、收敛判定介绍、测试环境、测试结果”六部分说明已完成的语音识别实验。文档更新于2026-09-23，实验记录截至2026-09-22。

**查看最新图：[四算法 seed 42 对比图](results/20260922/comparisons/seed42_updated_adamw/seed42_comparison.png)**。图已在第6节直接展示，其中 AdamW 已替换为第498703步恢复、保持原非零学习率的续训结果。

1. [测试任务简介](#1-测试任务简介)
2. [数据集介绍](#2-数据集介绍)
3. [模型架构介绍](#3-模型架构介绍)
4. [收敛判定介绍](#4-收敛判定介绍)
5. [测试环境](#5-测试环境)
6. [测试结果](#6-测试结果)

## 1. 测试任务简介

任务为英文自动语音识别：输入语音，输出对应文本。在 Ascend NPU 上测试 AdamW、NadamW、Nesterov、Heavy Ball（SGDM）四种优化算法，记录训练损失、测试及验证 WER、评估 CTC loss 和纯训练时间。

| 项目 | 本次任务 |
| --- | --- |
| 数据集 | LibriSpeech 960 h 的历史筛选版本 |
| 模型 | Conformer 编码器＋CTC 输出头 |
| 训练损失 | Connectionist Temporal Classification（CTC） |
| 精度指标 | Word Error Rate（WER），越低越好 |
| 解码 | 贪心 CTC 解码，不使用外部语言模型 |
| 本页展示范围 | 四算法已实际运行的 seed 42 指定分支 |

结构思想来自 [Conformer 论文](https://arxiv.org/abs/2005.08100)，任务实现基于 [AlgoPerf 历史代码](https://github.com/mlcommons/algorithmic-efficiency/tree/27774a6e5cb4c0f9a879bf7216306306da3e2ebc/algorithmic_efficiency/workloads/librispeech_conformer)，增加 Ascend 兼容处理和 HCCL 分布式训练。来源和改动见 [provenance/README.md](provenance/README.md)。

本项目使用 Conformer＋CTC，不是原论文 Conformer-Transducer（RNN-T）的完整复现；也不把当前单种子探索结果称为四算法×五种子的完整正式基准。

## 2. 数据集介绍

数据来自 [OpenSLR LibriSpeech](https://www.openslr.org/12/)，为16 kHz英文朗读语音。训练使用 train-clean-100、train-clean-360、train-other-500；验证使用 dev-clean 和 dev-other；测试使用 test-clean。

| 用途 | 原始语句数 | 实际筛选后语句数 |
| --- | ---: | ---: |
| 训练 | 281,241 | 263,838 |
| 验证 | 5,567 | 5,348 |
| 测试 | 2,620 | 2,472 |

沿用历史数据筛选：单条音频不超过320,000个采样点（20秒），转写字符数不超过256，并检查分词后长度；不通过截断凑齐样本。使用在 train-clean-100 转写上训练的 SentencePiece unigram 分词器，词表大小1,024。模型内部提取80维 log-Mel 特征，训练时使用 SpecAugment。

**下文“完整评估”指全部筛选后样本。** 测试不包含 test-other，也不等同于原论文未经筛选的全部 test-clean。具体规则见 [configs/workload.yaml](configs/workload.yaml)；数据准备入口为 [scripts/prepare_librispeech.py](scripts/prepare_librispeech.py)。音频、转写、分词器产物和大体积检查点不随仓库发布。

## 3. 模型架构介绍

计算流程为：16 kHz语音 → log-Mel特征 → 卷积下采样 → 4个Conformer Block → 线性词表输出头 → CTC损失／贪心解码。

| 参数 | 数值 |
| --- | ---: |
| 编码器层数 | 4 |
| 编码维度 | 512 |
| 注意力头数 | 8 |
| 前馈扩展倍数 | 4 |
| 卷积核大小 | 5 |
| 词表大小 | 1,024 |
| 模型参数量 | 32,321,792 |

每个Conformer Block包含前馈模块、多头注意力、卷积模块和归一化。四个优化器训练的是同一类语音模型，而不是四种不同模型。四层结构来自历史AlgoPerf工作负载，并非NPU适配时临时删减。

**第6节主图实际使用的学习率方案如下。** 这张表不是仓库默认启动配置表。

| 算法 | 原峰值学习率 | 主图对应的实际训练分支 |
| --- | ---: | --- |
| NadamW | 0.001308209823469072 | 9,999步预热，500,000步余弦衰减；第443091步续训，沿原余弦下降至峰值1%后保持，即1.3082098234690721e-05 |
| AdamW | 0.002106913873888147 | 1,999步预热，500,000步余弦衰减；从归零前第498703步恢复，此后固定保持检查点学习率3.5261731702440425e-08，不重新预热 |
| Nesterov | 0.022941 | 原线性衰减至非零下限；已运行的row11配置，梯度裁剪范数1.0 |
| Heavy Ball | 0.130821 | 原线性衰减至非零下限；沿用此前已结束的SGDM运行 |

实际配置：[NadamW](results/20260922/nadamw_500k_resume_floor1pct/configuration.json)、[AdamW](results/20260922/adamw_hold498703/configuration.json)、[Nesterov](results/20260922/nesterov_linear_clip1/configuration.json)、[Heavy Ball](results/20260922/heavy_ball_linear_continuation/configuration.json)。公开旧记录中没有保留的配置字段不猜测；对应优化器YAML和来源另见 [configs/optimizers/](configs/optimizers/)。

各算法的dropout、正则化和停止历史存在差异，这些结果不能解释为“仅优化器更新公式不同”的严格控制实验。仓库默认NadamW／AdamW配置仍是99,999步余弦降至1%峰值版本；该默认入口不等同于主图续训流程，也不自动支持任意历史检查点恢复。已实际使用的其他调度保留在 [configs/history/](configs/history/)。

## 4. 收敛判定介绍

WER为“替换词数＋删除词数＋插入词数”除以参考文本总词数。完整评估先汇总整个数据集的词数，再计算WER，而不是平均各batch的WER。

本次 NadamW、AdamW 续训采用验证WER平台期停止：

1. 到达各自规定的计数阶段后，以第一次完整验证WER作为记录基准，计数为0。NadamW续训在第500000步后进入计数阶段；AdamW非零保持分支从第498704步起进入该阶段。
2. 后续验证WER相对上一次有效改善基准下降至少0.0005（0.05个百分点），更新基准并清零计数；否则计数加1。
3. 连续6次后续完整验证没有有效改善时停止。每次评估间隔约40分钟纯训练时间，因此相当于约4小时无有效改善。
4. 不设总训练时间、总步数或Test WER达标即停条件。另行保存最低验证WER的检查点，同值选最早一次。

这是约定的工程平台期判据，不是数学收敛证明。NaN、OOM、通信故障等仍算异常，不能记为收敛。最低验证WER检查点与最后一步可能不同，第6节分别列示。

**历史实验按真实停止原因记录：本图Nesterov触及旧时间上限，Heavy Ball由用户停止，不能事后改称平台期收敛。** 原任务表中的0.046973是WER参考值（4.6973%），不是CTC loss，也不是本次续训的停止阈值。

日志每2,400秒累计纯训练时间记录一次完整测试／验证评估，包括WER、CTC loss、错误词数、参考词数和步数；训练前10步及之后每100步记录batch loss和学习率。没有真实评估的时刻不补造点，训练batch loss不替代完整集CTC loss。

## 5. 测试环境

| 项目 | 实测环境 |
| --- | --- |
| 加速器 | Ascend A3，设备标识Ascend910_9392 |
| 并行规模 | 2节点，每节点8个逻辑NPU，共16个训练进程 |
| 物理拓扑 | 每节点4张双芯片板卡，不等于16张独立物理板卡 |
| CPU架构 | aarch64 |
| Python | 3.12.13 |
| PyTorch／torch_npu | 2.10.0+cpu／2.10.0.post2 |
| CANN／驱动 | 9.0.1／25.2.3 |
| 计算精度／分布式后端 | FP32／HCCL |
| 全局batch size | 256 |

基础容器为 `quay.io/ascend/vllm-ascend:v0.23.0rc1-a3-openeuler`；只用它提供运行环境，语音训练不调用vLLM。实际镜像身份、来源说明和此前安装／双节点启动示例保留在 [原说明存档](README_history_20260923.md#5-测试环境)。

训练入口为 [scripts/train_one.py](scripts/train_one.py)，数据准备和分布式检查脚本也保留。复现需自行准备真实语音数据，并使用与NPU兼容的软件栈；上述启动示例使用的是公开默认配置，不是自动重放主图的全部历史续训操作。账号、密码、内部节点地址和SSH材料不公开。

## 6. 测试结果

以下为第3节指定分支的真实seed 42结果。**这是最新四算法对比图，AdamW已替换为非零学习率保持续训，另外三个算法不变。**

![最新四算法seed42对比图](results/20260922/comparisons/seed42_updated_adamw/seed42_comparison.png)

[直接打开PNG原图](results/20260922/comparisons/seed42_updated_adamw/seed42_comparison.png) · [SVG](results/20260922/comparisons/seed42_updated_adamw/seed42_comparison.svg) · [绘图数据和分支说明](results/20260922/comparisons/seed42_updated_adamw/README.md)

横轴为含对应父段的累计纯训练小时，不含停机等待；纵轴WER为百分数，越低越好；竖虚线表示续训边界。AdamW只继承父运行至第498703步的数据，再接本次续训，不混入恢复点之后的另一条历史分支。

**最后一次完整评估**

| 算法 | 累计纯训练秒 | Test WER | 验证WER | 测试CTC loss | 验证CTC loss | 实际停止原因 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| NadamW | 115200.019 | 4.5361% | 8.0199% | 0.150840 | 0.303289 | 验证平台期 |
| AdamW | 115200.136 | 4.7348% | 8.3117% | 0.148761 | 0.286733 | 验证平台期 |
| Nesterov | 101780.073 | 7.9297% | 13.0162% | 0.233682 | 0.416964 | 旧时间上限 |
| Heavy Ball | 86400.168 | 8.5168% | 13.7689% | 0.250116 | 0.436497 | 用户停止；列最后完整评估 |

**按最低验证WER选择的检查点**

| 算法 | 检查点步数 | 最低验证WER | 同次Test WER |
| --- | ---: | ---: | ---: |
| NadamW | 514605 | 7.7981% | 4.4593% |
| AdamW | 547775 | 8.2956% | 4.7167% |
| Nesterov | 507433 | 12.9850% | 7.9072% |
| Heavy Ball | 441634 | 13.7689% | 8.5168% |

最佳模型按验证WER选择，不按最低Test WER挑选。AdamW本次新增约4小时40分钟纯训练，Test WER从恢复点4.7167%变为最终4.7348%，整体变化很小，没有明显提升。[AdamW局部放大图](results/20260922/adamw_hold498703/continuation_zoom.png)保留所有真实评估点。

全部已发生的调度试验、续训分支、中断与失败见 [结果索引](results/20260922/README.md)和 [数值汇总](results/20260922/results.json)。每个分支附实际配置、训练／评估CSV、公开数值日志及曲线；原始私有日志本地保留。旧图、旧结果及先前AlgoPerf对照保留在 [历史说明](README_history_20260923.md)，不与本页当前主图混用。

这些是单种子描述性结果，不是五种子中位数成绩；不同配置与历史资源占用条件下的曲线不能证明优化器的普遍优劣，也不能直接等同于原Conformer论文的WER结果。
