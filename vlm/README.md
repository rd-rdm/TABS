# VLM 优化器测评

## 1. 任务介绍

在昇腾 NPU 上，使用 MindSpeed-MM 和 MindSpeed custom FSDP，比较 Qwen2-VL-2B 的 AdamW、Muon、LAMB、SignSGD 优化器。

本目录与仓库根目录的 `ImageNet-ViT/`、`codeparrot/`、`resnet/` 等任务并列。当前结果来自 **Stage-1 ViT-only 图文生成式对齐**：只更新视觉编码器，冻结语言模型和投影层。它不代表完整 VLM 从零预训练或下游多模态能力评测。

## 2. 测试环境

| 项目 | 设置 |
| --- | --- |
| 计算设备 | 每次运行使用单节点 8 卡昇腾 NPU |
| 训练框架 | MindSpeed-MM 1.0.0 目录版本 + MindSpeed + Megatron-LM |
| 并行策略 | DP/FSDP=8，TP=1，PP=1，CP=1 |
| 参数分片 | custom FSDP `optim_grads_params` |
| 精度 | BF16，activation recomputation |
| Python / CANN | 原运行日志中的 Python 3.10 / CANN 9.0.0 |
| 代码快照 | `code/frozen/`；逐文件 SHA-256 记录在 `results/source_snapshot.json` |

本仓库不包含第三方训练框架。必须使用兼容 custom FSDP 和 Qwen2-VL 数据接口的已安装环境。Torch、torch_npu 和框架提交版本未在本次导出中完整固化，不能据此宣称跨版本逐位复现。

## 3. 数据集与初始模型

- 数据来自 [Open-Qwen2VL](https://github.com/Victorwz/Open-Qwen2VL) 对应的本地 Open-Qwen2VL-Data 图文训练清单；并非直接对完整数据集跑一遍。
- 固定训练池包含 **196,608 张图像**。先从排序后的前 32 个训练清单中进行固定种子 reservoir 抽样，排除验证图像，再按 42、43、44 三个种子分别打乱。同一种子下四种优化器使用相同顺序。
- 固定验证集为 **512 个样本**；缓存每个 rank 的 8 个 microbatches 并重复评估。图像分辨率 224，序列上限 2048。
- 所有实验从同一个 **C4 文本阶段第 20,000 步的模型检查点**加载模型参数，重新初始化优化器、调度器及随机状态。这个检查点不是直接下载的官方 Qwen2-VL-2B 权重。
- 训练池重复曝光：100,000 步 × global batch 64 = **6,400,000 次样本曝光**，不是 640 万张不同图像。

原协议、源清单哈希和检查点哈希见 [`results/protocol.json`](results/protocol.json)。图像、训练清单、第三方框架和约 23 GB 的分布式初始检查点不放入 Git。训练复现前必须准备这些外部工件；仅凭本仓库可以离线复核已发布结果，不能重建缺失的初始模型。

## 4. 算法与实验配置

每种优化器运行 42、43、44 三个配对种子，每次 100,000 步，共 12 次运行。global batch=64，micro batch=8；学习率 1e-5 → 1e-6，cosine decay，warmup=100，weight decay=0.01，gradient clipping=1.0。验证间隔 1,000 步，保存间隔 5,000 步。Megatron 在训练结束后额外验证一次，因此原始曲线保留两条 step=100,000 的验证记录；最终指标使用最后一条。

| 优化器 | 专用设置 |
| --- | --- |
| AdamW | beta=(0.9, 0.95)，eps=1e-8 |
| Muon | 矩阵 LR 倍率 20，momentum=0.95，Nesterov，Newton-Schulz=5；其他参数使用 AdamW fallback |
| LAMB | beta=(0.9, 0.999)，eps=1e-6，trust clip=10；按原始张量、跨 DP 汇总平方范数计算 trust ratio |
| SignSGD | momentum=0 |

这是固定预设参数的比较，未进行等预算超参数搜索。四种优化器并行运行在不同节点，节点差异和共享存储负载会影响耗时；三个种子覆盖数据顺序和训练随机性，不覆盖初始化差异。各算法仅保存模型/RNG，**不能自动恢复优化器状态**；中断试验应按不完整处理。

## 5. 运行方式

### 离线核对结果

使用 Python 3.8 或更新版本，无需 NPU、PyTorch 或训练数据：

```bash
cd vlm
python code/verify_results.py
```

校验内容包括 12 次完整运行、100k 训练步、验证曲线与最终指标、初始损失/验证样本指纹、同一种子的训练顺序指纹，以及冻结代码哈希。

### 在已准备好的 NPU 环境重定位运行

`code/frozen/` 保留原始实验代码及路径。下面的工具将安装路径和启动检查调整到一个**新的工作目录**，不会修改冻结快照：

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
export MASTER_ADDR=<当前八卡节点地址>
cd /work/vlm-runtime
bash run.sh adamw 42 adamw_s42_reproduction
```

`--suite` 必须包含原实验的 `protocol.json`、`READY.json`、`data/seed_{42,43,44}/train/`、`data/validation/` 和 `initial_checkpoint/`；`--assets` 保留 `models/Qwen2-VL-2B/` 及原数据目录结构。检查点和清单必须与已发布协议中的哈希一致。先完成 AdamW 的环境验证，再运行其余优化器和种子。启动脚本拒绝覆盖已有 run 目录，并检查八卡健康状态及现有 NPU 进程。

发布过程只做 CPU 离线校验和脚本检查，未额外启动 NPU 训练；重定位后的启动入口尚需在目标 NPU 软件栈上验证。

## 6. 结果与文件

固定验证集最终 CE，均值 ± 样本标准差（n=3）：

| 优化器 | 最终验证 CE | 每次运行稳态 step time 中位数的平均值（ms） |
| --- | ---: | ---: |
| AdamW | 7.058196 ± 0.060100 | 907.63 |
| Muon | 7.157947 ± 0.007411 | 1103.00 |
| LAMB | 7.419474 ± 0.005877 | 1045.28 |
| SignSGD | 11.029497 ± 0.053361 | 915.42 |

初始固定验证 CE 约为 7.914679。验证 CE 越低越好；zero-image delta 是图像依赖诊断，不是下游能力分数。耗时仅作为原实验观测值，不用于排除节点因素后的加速排名。

- [`results/results.csv`](results/results.csv)：12 次运行的最终指标。
- [`results/results.json`](results/results.json)：最终指标与三种子统计。
- [`results/curves.json.gz`](results/curves.json.gz)：全部逐步训练曲线和定期验证曲线，可离线重新绘图。
- [`results/audits/`](results/audits/)：逐运行审计、初始评估及逐 rank 的数据指纹。
- [`figures/loss_curves_raw.png`](figures/loss_curves_raw.png)：服务器导出的原始收敛图。
- [`figures/training_loss_display.png`](figures/training_loss_display.png)：先前确认的平滑展示图，保持原图不修改。其 `(0, 13)` 起点及前段连接为示意值；定量结论以原始曲线和指标为准。处理记录见 `results/figure_provenance.json`。
