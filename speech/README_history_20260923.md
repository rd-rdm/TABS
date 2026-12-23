# 历史 README 存档（2026-09-23 整理前）

本文件保留此前的说明、安装命令和历史实验对照。最新六节说明及主图请看 [README.md](README.md)；下文带“当前”“本次”的文字仅指存档时版本，不作为后续状态更新。

# LibriSpeech Conformer-CTC：Ascend NPU 优化算法测试

本目录提供基于 AlgoPerf 历史实现的 Conformer-CTC 训练、评估及优化器对比代码。网络结构思想来自 Conformer 论文，当前任务实现来自 AlgoPerf；不是 Conformer 原论文的完整 RNN-T 实验复现。

## 目录

1. [测试任务简介](#1-测试任务简介)
2. [数据集介绍](#2-数据集介绍)
3. [模型架构介绍](#3-模型架构介绍)
4. [收敛判定介绍](#4-收敛判定介绍)
5. [测试环境](#5-测试环境)
6. [测试结果](#6-测试结果)

## 1. 测试任务简介

任务是将英文语音转写为文本，比较 AdamW、NadamW、Nesterov、Heavy Ball（SGDM）的训练效果、验证指标变化和进入平台期所需的训练时间。

| 项目 | 本实现 |
| --- | --- |
| 任务 | 英文自动语音识别（ASR） |
| 数据 | LibriSpeech 960 h 的历史筛选版本 |
| 模型 | 4 层、512 维 Conformer 编码器与 CTC 输出头 |
| 损失 | Connectionist Temporal Classification（CTC） |
| 精度指标 | Word Error Rate（WER），越低越好 |
| 解码 | 贪心 CTC 解码，不使用外部语言模型 |
| 发布版默认停止规则 | 完成主要学习率衰减后，连续6次完整验证无有效改善 |
| 最小有效改善 | 验证 WER 下降至少0.0005，即0.05个百分点 |
| 总训练时间／步数上限 | 平台模式均不设上限；评估耗时单独记录 |

代码来源与版本：

- Conformer 结构：[Gulati et al., 2020, Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100)。
- 历史基准：[Dahl et al., 2023, Benchmarking Neural Network Training Algorithms](https://arxiv.org/abs/2306.07179v1)。
- 核心实现：[mlcommons/algorithmic-efficiency](https://github.com/mlcommons/algorithmic-efficiency)，工作负载提交 `27774a6e5cb4c0f9a879bf7216306306da3e2ebc`。模型文件注明其 PyTorch 实现参照 Google init2winit 的 Conformer。
- 本目录增加了 Ascend 兼容处理、HCCL 分布式训练、结果记录、检查点及独立学习率调度试验。来源和文件校验见 [provenance/README.md](provenance/README.md)。

这些优化器用于训练同一模型，不是四种不同的语音模型。本目录不包含 SpeechBrain 或最初下载的 SurajDonthi 工程作为训练入口。

## 2. 数据集介绍

数据来自 [OpenSLR LibriSpeech](https://www.openslr.org/12/)。使用 16 kHz 英文朗读语音；必须有真实音频和转写文本才能计算有意义的 WER，合成输入只能用于算子或流程检查。

| 用途 | 原始子集 | 原始语句数 | 筛选后语句数 |
| --- | --- | ---: | ---: |
| 训练 | train-clean-100、train-clean-360、train-other-500 | 281,241 | 263,838 |
| 验证 | dev-clean、dev-other | 5,567 | 5,348 |
| 测试 | test-clean | 2,620 | 2,472 |

历史筛选规则限制单条音频不超过 320,000 个采样点（20 秒），转写字符数不超过 256；分词后的长度也进行检查，不通过截断来凑齐样本。完整规则见 [configs/workload.yaml](configs/workload.yaml)。

使用在 train-clean-100 转写上训练的 SentencePiece unigram 分词器，词表大小为 1,024；模型内部提取 80 维 log-Mel 特征并使用 SpecAugment。数据准备流程校验下载归档、保存筛选统计、分词器及带完整性校验的数据清单。

**本文“完整评估”指全部筛选后样本。测试不含 test-other，也不等同于未经筛选的全部 test-clean。** 测试与验证统计必须分开，不能将 test-clean 的 WER 与其他论文的 test-other WER 混比。

下载和预处理（在已安装依赖的环境中）：

```bash
cd speech
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python scripts/prepare_librispeech.py --data-root /path/to/librispeech_prepared --workers 32
```

数据集、分词器产物、检查点及原始运行日志不上传到代码仓库。不同机器需自行准备数据；不能用随机数据得到的数值替代此处的实验结果。

## 3. 模型架构介绍

计算流程：

```text
16 kHz 音频 → log-Mel 特征 → 卷积下采样
            → 4 个 Conformer Block → 线性词表输出头
            → CTC 损失（训练）／贪心解码与 WER（评估）
```

| 结构参数 | 值 |
| --- | ---: |
| 编码器层数 | 4 |
| 编码维度 | 512 |
| 注意力头数 | 8 |
| 前馈扩展倍数 | 4 |
| 卷积核大小 | 5 |
| 词表大小 | 1,024 |
| 参数量 | 32,321,792 |

每个 Block 组合半步前馈残差、多头注意力、卷积模块、第二个半步前馈残差和归一化。CTC 将不同长度的语音帧序列与文本标签对齐；解码时先逐帧取最大概率标签，再合并连续重复标签并去除 blank。

四层结构来自历史 AlgoPerf 工作负载，不是适配 NPU 时临时删减的结构。改变层数、宽度或改用 RNN-T 都会改变实验模型。各算法的 dropout 等非优化器参数按各自配置记录，因此当前探索结果不能自动视为“仅更新公式不同”的严格控制实验。

当前默认配置与已有实验对应：

| 算法 | 峰值学习率 | 预热 | 预热后调度 | 备注 |
| --- | ---: | ---: | --- | --- |
| NadamW | 0.001308209823469072 | 9,999 步 | 含预热总计 99,999 步余弦降至峰值 1%，之后保持 | 新 v20 试验 |
| AdamW | 0.002106913873888147 | 1,999 步 | 含预热总计 99,999 步余弦降至峰值 1%，之后保持 | 新 v20 试验 |
| Nesterov | 0.022941 | 4,999 步 | 线性衰减至非零下限，之后保持 | 已运行的 row11＋梯度裁剪 1.0 |
| Heavy Ball | 0.130821 | 4,999 步 | 线性衰减至非零下限，之后保持 | 已运行的公开候选配置 |

具体动量、权重衰减、dropout 和衰减参数见 [configs/optimizers/](configs/optimizers/)。Nesterov 的裁剪是已明确记录的稳定化改动，不是原公开参数的无修改复现。

NadamW、AdamW 实际使用过的旧 99,999 步余弦、500,000 步余弦以及 10,000 步预热后反平方根调度配置保存在 [configs/history/](configs/history/)，调度实现均保留。不要直接改正在运行的配置或将不同版本的曲线拼成一个从头训练的成绩。

## 4. 收敛判定介绍

WER 定义为 `(替换词数 + 删除词数 + 插入词数) / 参考文本总词数`。本实现汇总整个评估集的错误词数和参考词数后计算 WER，而不是平均各 batch 的 WER。

发布版 `scripts/train_one.py` 默认使用 `--stop-policy plateau`。四个算法使用相同判据：

1. 完成既定学习率的主要衰减后才开始计数。当前 NadamW、AdamW 为第99,999步；Nesterov 为第92,872步，Heavy Ball 为第82,570步，后两者由各自现有线性衰减公式计算，不修改原学习率。
2. 以该阶段第一次完整验证的 WER 为记录基准，计数器置0。
3. 后续 WER 相对记录基准下降至少 **0.0005（0.05个百分点）**，更新基准并将计数器清零；否则计数器加1。比较的是上一次有效改善基准，不是相邻两点，所以小幅改善可以累计。
4. 连续 **6次后续完整验证**没有有效改善，正常结束，记录 `status=converged`、`stop_reason=validation_plateau`。这表示约定的工程早停，不是数学收敛证明，也不要求某个固定 WER。
5. 每次完整评估保留检查点；独立跟踪实际最低验证 WER，同值保留最早一次。结束时 `best_checkpoint.json` 指向相应检查点，`result.json` 的 `best_validation_evaluation` 保存同一次的测试/验证 WER 和 CTC loss，`evaluations` 则仍表示最后一次评估。

**平台模式取消总训练时间上限、训练步数上限和测试 WER 达标即停。** 测试 WER、测试/验证 CTC loss 仍如实记录，但不用于触发平台停止。NaN、OOM、通信异常等仍保存为异常，不计作收敛，不自动重试。

完整验证和测试评估默认每累计 **2,400 秒纯训练时间（40 分钟）**执行一次。训练前 10 步及之后每 100 步记录 batch loss 和学习率。因此训练 loss 点数多于 WER 点数；不能插值冒充真实评估。

六次指六个完整评估间隔，约4小时纯训练无有效改善，不是六个训练步。出现有效改善后重新计数，因此总训练时间没有固定上限。**99,999 只是当前余弦学习率的衰减终点**，之后保持非零下限，不直接触发停止。

平台模式拒绝同时传入 `--max-training-seconds`、`--max-steps`、`--eval-max-batches`，并要求2400秒评估间隔和评估检查点，避免静默混用旧停止条件。默认参数为 `--plateau-min-delta 0.0005 --plateau-patience 6`。

旧行为仍可通过 `--stop-policy legacy` 使用；底层 `RunRequest` 也保持 legacy 默认以兼容原调用。历史反平方根版本没有有限衰减终点，应使用 legacy 入口，不自动套用此处的平台计数起点。

本项目与论文的判定口径：

- 发布版平台实验使用 `--mode smoke`；该名称表示非旧正式认证模式，未限制评估 batch 时仍是真实数据的完整训练与评估。平台规则不冒充 AlgoPerf 原始计分协议。
- AlgoPerf 2023 表7：另有验证 WER 7.8477% 的目标；外部调参正式评测不能只用“本项目测试集达标”代替完整要求。

**历史参考值0.046973是测试 WER，不是CTC loss。** 第6节原有运行采用旧停止规则，历史时间、指标、结束原因均保留，不事后改称按新平台规则完成。

本文结果按各次实际运行分别记录，不把不同配置的结果合并成跨种子统计成绩。

已有检查点用于保留训练状态，不保证任意中断都可直接续训。平台入口拒绝直接套用旧版 `--resume-manifest`；运行中的 Python 进程也不会因修改磁盘文件而自动换规则。跨规则续训需独立核验和记录，不能冒充从头训练。

## 5. 测试环境

以下为现有 NPU 实验使用的环境，不代表任意版本组合均已验证：

| 项目 | 实测环境 |
| --- | --- |
| 加速器 | Ascend A3，设备标识 Ascend910_9392 |
| 并行规模 | 2 节点，每节点 8 个逻辑 NPU，共 16 个训练进程 |
| 物理拓扑 | 每节点 4 张双芯片板卡；不等于 16 张独立物理板卡 |
| CPU 架构 | aarch64 |
| Python | 3.12.13 |
| PyTorch / torch_npu | 2.10.0+cpu / 2.10.0.post2 |
| CANN / 驱动 | 9.0.1 / 25.2.3 |
| 计算精度 / 后端 | FP32 / HCCL |
| 全局 batch size | 256 |

基础容器为 `quay.io/ascend/vllm-ascend:v0.23.0rc1-a3-openeuler`，记录的本地镜像 ID 为 `sha256:3c9f4c404bf4daab3e2d8e8bc90726839510cf38e1cfd71cdc90a4694bd3d215`。使用该镜像作为运行环境不表示训练过程调用 vLLM。相同 tag 不能代替镜像与软件版本核验。

### 安装与检查

先按运行平台提供的兼容组合准备驱动、CANN、PyTorch 和 torch_npu；不要直接升级或覆盖已有 NPU 栈。然后安装本项目及音频依赖：

```bash
cd speech
python -m pip install --no-deps -e .
python -m pip install numpy PyYAML sentencepiece soundfile pytest
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest tests/unit -q -p no:cacheprovider
```

发布前本地CPU测试：115项通过、1项跳过（Windows环境不能运行该Linux Gloo测试）。其中新增停止规则测试使用合成微型训练及受控评估值检查计数、旧条件失效、最佳检查点和异常记录；这些不是新的NPU实验结果。

CPU 单元测试不能代替真实 NPU 算子及多节点通信检查。训练前使用 `npu-smi info` 检查占用，按集群管理要求申请资源；容器启动不等于取得设备独占权。不要停止其他用户的进程。

### 双节点启动

在两个已分配资源、配置相同的节点上分别执行下例。两端使用同一个已准备的数据目录、同一个新建输出路径及同一组 rendezvous 参数；将环境变量填为自己的值。不要把账号、密码或密钥写进代码。

```bash
cd speech
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MASTER_ADDR="<主节点可达地址>"
export MASTER_PORT="<两端一致的空闲端口>"
export NODE_RANK="<主节点填0，第二节点填1>"
export HCCL_IF_IP="<当前节点的通信地址>"
export HCCL_SOCKET_IFNAME="<实际通信网卡>"
export GLOO_SOCKET_IFNAME="$HCCL_SOCKET_IFNAME"
export OPTIMIZER="nadamw"  # adamw / nesterov / heavy_ball
export DATA_ROOT="/path/to/librispeech_prepared"
export RUN_OUTPUT="/path/to/shared_outputs/${OPTIMIZER}_seed42_new_run"

# 先在两端用同一组参数执行 HCCL 检查。
torchrun --nnodes=2 --nproc_per_node=8 --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  scripts/hccl_smoke.py --expected-world-size 16 \
  --output /path/to/shared_outputs/new_hccl_check.json

# HCCL 检查成功后，在两端启动同一实验；RUN_OUTPUT 必须尚不存在。
torchrun --nnodes=2 --nproc_per_node=8 --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  scripts/train_one.py \
  --optimizer-config "configs/optimizers/${OPTIMIZER}.yaml" \
  --data-manifest "$DATA_ROOT/data_manifest.json" \
  --output-dir "$RUN_OUTPUT" --seed 42 --mode smoke \
  --stop-policy plateau --plateau-min-delta 0.0005 --plateau-patience 6 \
  --eval-period-seconds 2400
```

这里没有传 `--eval-max-batches`，所以执行完整筛选集评估。源码不包含原集群的 SSH 调度器、内部节点清单或登录凭据；在自己的平台按资源管理规范启动即可。`configs/formal_protocol.yaml` 中节点名已替换为通用占位符；上述命令的实际节点由 torchrun 参数指定。

主要输出：`run_manifest.json`（配置与环境身份）、`events.jsonl`（训练/评估事件）、`checkpoints/`、`best_checkpoint.json`、`result.json`、`failures/`。评估事件包括 `training_seconds`、`global_step`、测试/验证 `wer`、`ctc_loss`、错误词数和参考词数；平台模式另记录 `stopping` 中的基准、连续无改善次数、最佳步数和判定状态。`learning_rate_used` 表示本步实际学习率，`learning_rate` 表示调度器更新后的下一步值。

## 6. 测试结果

本节图表更新至 **2026-09-23**，实验记录截至 **2026-09-22**。全部已整理分支见 [结果索引](results/20260922/README.md)，以及 [数值汇总](results/20260922/results.json)。不同调度与续训来源分别列出，不合并成五种子正式成绩。

### 6.0 最新已结束记录

下表是四算法的指定分支，**不是同配置、同预算的公平排名**。完整分支、曲线、评估CSV及公开派生日志见结果索引。

![四算法 seed 42 对比：AdamW 替换为非零学习率保持续训](results/20260922/comparisons/seed42_updated_adamw/seed42_comparison.png)

[下载 SVG](results/20260922/comparisons/seed42_updated_adamw/seed42_comparison.svg) · [图中数据与说明](results/20260922/comparisons/seed42_updated_adamw/README.md) · [AdamW 续训局部放大图](results/20260922/adamw_hold498703/continuation_zoom.png)

这张图仅将旧四算法对比图的 AdamW 替换为第498703步恢复、固定非零学习率续训的分支；NadamW、Nesterov、Heavy Ball 保持原数据。未混入恢复点之后的父运行旧分支或1%峰值续训分支。原对比图继续保存在 [历史图](results/20260922/historical_figures/500k_resume_1pct.png)。

| 分支 | 停止原因 | 最后评估累计纯训练秒 | 最后Test WER | 最后验证WER | 最佳验证对应Test WER |
| --- | --- | ---: | ---: | ---: | ---: |
| [nadamw_500k_resume_floor1pct](results/20260922/nadamw_500k_resume_floor1pct/overview.png) | validation_plateau | 115200.019 | 4.5361% | 8.0199% | 4.4593% |
| [adamw_hold498703](results/20260922/adamw_hold498703/overview.png) | validation_plateau | 115200.136 | 4.7348% | 8.3117% | 4.7167% |
| [nesterov_linear_clip1](results/20260922/nesterov_linear_clip1/overview.png) | max_training_seconds | 101780.073 | 7.9297% | 13.0162% | 7.9072% |
| [heavy_ball_linear_continuation](results/20260922/heavy_ball_linear_continuation/overview.png) | stopped_by_user | 86400.168 | 8.5168% | 13.7689% | 8.5168% |

本次AdamW从第498703步恢复，固定学习率3.5261731702440425e-08，到第584593步按平台规则结束。无时间/步数/TestWER停止限制，两节点退出0。
其最后测试/验证CTC loss为0.148761／0.286733；最佳验证检查点第547775步的TestWER为4.7167%，不是最后TestWER。
本轮未观察到此前1%下限续训那样的明显退化，但也未显示明显提升；不同恢复点和调度的比较不能据此作因果结论。

本次只增补结果、图表和实际配置导出，公开训练代码未改变。公开入口没有因此自动获得全部历史检查点恢复能力。
Nesterov和Heavy Ball仍为此前已结束实验，没有新增训练。其余种子未全部完成；失败和外部中断记录保留。

**以下6.1—6.3是2026-09-11历史快照，保留供追溯，不表示仍在训练。** 旧数值摘录 [metrics_snapshot.json](results/metrics_snapshot.json) 保持原样。

### 6.1 已结束的 seed 42 实验

| 算法与运行版本 | 状态 | 最后评估时累计纯训练秒数 | 测试 WER | 验证 WER | CTC loss（测试／验证） |
| --- | --- | ---: | ---: | ---: | --- |
| NadamW，旧99,999步余弦＋续训 | 测试目标达标；续训协议有变更 | 55,200.139 | 4.5610% | 7.9531% | 0.143727／0.277388 |
| NadamW，10,000步预热＋反平方根 | 时间预算内未达标 | 101,780.087 | 5.5906% | 9.5952% | 0.168430／0.324433 |
| AdamW，10,000步预热＋反平方根 | 时间预算内未达标 | 101,780.041 | 6.8595% | 11.5507% | 0.203003／0.374745 |
| Nesterov，线性衰减，row11＋clip1 | 时间预算内未达标 | 101,780.073 | 7.9297% | 13.0162% | 0.233682／0.416964 |
| Heavy Ball，线性衰减＋续训 | 用户停止；列最后完整评估 | 86,400.168 | 8.5168% | 13.7689% | 0.250116／0.436497 |

Heavy Ball 的上述评估时刻不是精确停止时刻。Nesterov 更早的两次无裁剪配置发生数值异常，失败记录保留，不能只将稳定化后的运行当作所有尝试。

### 6.2 2026-09-11时的余弦非零下限试验快照（现已结束）

截至 **2026-09-11 19:17（UTC+8）核查**，最近完整评估发生于19:16；两个实验均从头初始化 seed 42，尚在训练，运行进程仍使用旧停止规则。

| 算法 | 调度 | 评估时纯训练秒数 | 测试 WER | 验证 WER | CTC loss（测试／验证） |
| --- | --- | ---: | ---: | ---: | --- |
| NadamW | 99,999步余弦→1%峰值下限 | 31,200.053 | 4.9019% | 8.4883% | 0.156197／0.295096 |
| AdamW | 99,999步余弦→1%峰值下限 | 31,200.235 | 5.1909% | 8.8792% | 0.162388／0.306685 |

这里的学习率已经降至下限并保持，没有在第99,999步自动重启。不能将运行中的快照写成最终结果，也不能因发布版已修改就认定原进程已自动切换停止规则。

### 6.3 与 AlgoPerf 表9对照

表9比较的是每个算法200组调参试验中最佳试验的**验证 WER**，不是测试 WER。以下仅作描述性数值对照，不是同预算、同调参程序的严格复现。

| 算法 | AlgoPerf 表9验证 WER | 本项目指定运行的验证 WER |
| --- | ---: | ---: |
| NadamW | 7.7790% | 7.9531%（旧余弦＋续训） |
| AdamW | 7.8327% | 11.5507%（已结束反平方根版） |
| Nesterov | 13.0823% | 13.0162%（row11＋clip1） |
| Heavy Ball | 13.2797% | 13.7689%（已停止线性衰减版） |

来源：[AlgoPerf 2023 表9](https://arxiv.org/pdf/2306.07179v1#page=39)。旧 NadamW 的测试 WER 4.5610%低于表7测试目标，但同次验证 WER 7.9531%仍高于表7验证目标7.8477%，不能据此声称完整满足 AlgoPerf 外部调参评测。

不同调度、训练长度、稳定化改动、单种子随机性及曾观察到的共享设备负载会影响比较。本节只报告各版本实际运行的 seed 42 结果，不据此声称统计显著性、优化器普遍优劣或跨硬件加速比。
