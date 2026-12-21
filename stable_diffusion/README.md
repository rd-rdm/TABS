# Stable Diffusion v2 文本到图像生成

[← 返回 AI 训练算法测试基准首页](../README.md)

## 1. 测试任务简介

本次测试基于 MLCommons/MLPerf Training 基准套件中的 Stable Diffusion v2 文本到图像生成任务，参考实现来自 mlcommons/training 仓库中 *retired_benchmarks/stable_diffusion* 目录。测试旨在在给定数据集上对 Stable Diffusion v2 模型进行训练，并以“达到指定质量阈值所需时间”作为核心性能评价指标。

按照 MLPerf Stable Diffusion 基准规范，本次测试采用如下收敛判定标准：在验证集上，当生成模型满足 FID ≤ 90 且 CLIP Score ≥ 0.15 时，即认为达到目标质量，记录对应的训练时间与训练步数。

本测试任务覆盖完整的端到端流程，包括：

（1）数据准备与下载：从指定数据源获取训练集与验证集，并完成必要的格式转换与一致性检查；
（2）模型训练：在被测系统上运行 Stable Diffusion v2 训练作业，遵循 MLPerf 规定的模型结构及超参数配置；
（3）质量评估与收敛判定：在训练过程中定期对模型进行验证，计算 FID 与 CLIP Score，并依据官方标准判定是否收敛；
（4）性能结果统计与分析：在模型收敛的前提下，对 time-to-train、吞吐率以及资源利用率等指标进行汇总与分析，用于评价被测系统在大规模文本-图像生成任务上的计算能力与收敛效率。

![img](./img/framework.png) 

图 1测试任务整体流程示意图

## 2. 数据集介绍

### 2.1 训练数据集：LAION-400M-filtered

本基准使用的训练数据集为 LAION-400M-filtered，是基于 LAION 团队开源的 LAION-400M 文本-图像对数据集构建而成。原始 LAION-400M 数据集约包含 4 亿对图像及其对应的自然语言文本描述。

在 MLPerf Training Stable Diffusion 基准中，为在兼顾语义与视觉多样性的同时控制存储与计算成本，官方从中选取约 650 万对图文样本构成训练子集，用作本测试的训练数据。训练样本形式包括：

（1）RGB 图像：由网络爬取并经过基础质量过滤及版权合规性过滤；
（2）自然语言文本描述（caption）：为每张图像提供语义条件，用于驱动条件扩散模型进行生成。

### 2.2 验证数据集：MS-COCO 2014 Validation Set

验证阶段采用 MS-COCO 2014 验证集，用于在训练过程中定期生成图像并计算 FID 与 CLIP Score，从而判定模型是否达到给定质量阈值。通常选取验证集中前约 30,000 个图像/文本提示对，构建零样本（Zero-shot）文本到图像生成任务，用于评估模型的生成质量与图文对齐能力。

MLPerf Training 官方说明及 NVIDIA 公开资料均指出：Stable Diffusion v2 基准使用 LAION-400M-filtered 作为训练数据集，MS-COCO 2014 验证集作为评估数据集，并在该设置下进行统一的跨系统对比。

表 1 数据集配置与统计信息

| 数据集名称          | 用途 | 样本数量         | 样本类型 | 备注            |
| ------------------- | ---- | ---------------- | -------- | --------------- |
| LAION-400M-filtered | 训练 | ~400万对训练样本 | 图文对   | MLPerf 官方规定 |
| MS-COCO 2014 Val    | 验证 | ~3万对验证样本   | 图文对   | 子集            |

 

## 3. 模型架构介绍

![img](./img/overview.png) 

图 2 Stable Diffusion v2 模型总体架构示意图

本基准采用 MLPerf Training 官方提供的 Stable Diffusion v2 模型实现，属于潜空间扩散模型（Latent Diffusion Model，LDM）。模型主体由三部分组成：

（1）文本编码器：采用预训练的 OpenCLIP ViT-H/14，将文本提示编码为语义嵌入；

（2）VAE：将图像在像素空间与低维潜空间之间映射，下采样因子为 8，以降低计算成本；

（3）U-Net 去噪网络：约 8.65 亿参数，在潜空间中逐步去噪，是本次训练的主要优化对象。

在 MLPerf Stable Diffusion 基准设置下，文本编码器和 VAE 使用固定的预训练权重，仅在训练中参与前向推理；实际需要更新的参数主要集中在 U-Net 去噪网络上。这样既保持了与官方基准的一致性，又将计算资源集中在影响生成质量的核心部分。

训练过程中，在潜空间对特征加入噪声，由 U-Net 预测并去除噪声；推理阶段则从高噪声潜向量出发，采用如 DDIM 等方法逐步去噪，最后经 VAE 解码得到输出图像。本节仅对模型做简要交代，后续测试结果均基于上述官方参考实现。

在训练阶段，模型在不同时间步 t 对潜空间特征施加随机噪声，并令 U-Net 预测噪声或无噪声潜向量。训练目标通常采用均方误差（MSE）等损失函数，以指导 U-Net 学习从噪声潜向量恢复干净潜向量的映射。

在推理 / 采样阶段，模型从高噪声潜向量出发，采用如 DDIM 等采样方法逐步去噪，得到清晰潜特征，最终再经 VAE 解码为输出图像。

该整体架构在可扩展性、可训练性以及图文对齐能力之间取得了较好平衡，适合作为 MLPerf Training 中的代表性训练基准模型。

![img](./img/train_inference_v4.png) 

图 3训练与采样流程示意图

## 4. 收敛判定介绍

本报告按照 MLPerf Stable Diffusion 官方标准判定模型收敛：在验证数据集上，当同时满足

（1）FID（Fréchet Inception Distance）≤ 90

（2）CLIP Score ≥ 0.15

即认为在当前配置下训练收敛，并记录对应的训练时间和训练步数作为主要性能指标。

FID 指标用于衡量生成图像分布与真实图像分布的接近程度：基于预训练 Inception 网络提取的特征统计量计算得到，数值越低代表图像质量越接近真实数据。在本测试中，我们在 COCO 2014 验证子集上，针对文本提示生成图像，并与真实图像一起计算 FID，当 FID ≤ 90 时满足质量要求之一。

CLIP Score用于衡量图文语义对齐程度：利用预训练 CLIP 模型分别编码文本和生成图像，计算嵌入向量的相似度，数值越高代表语义匹配越好。当平均 CLIP Score ≥ 0.15 时，说明模型在图文对齐方面达到基准要求。

## 5. 测试环境

本节用于描述测试所依托的软硬件环境，包括硬件配置、软件栈以及与 MLPerf 相关的配置版本等信息。完善的环境描述有助于保证测试结果的可复现性和可比性。

### 5.1 硬件环境

被测系统的硬件配置如下：

表 2硬件环境配置

| NPU型号 | NPU数量 | 单卡NPU显存 |
| ------- | ------- | ----------- |
| 910C    | 8       | 64GB        |

### 5.2 软件环境

软件环境包括操作系统版本如下：

表 3软件环境配置

| 操作系统版本                       | NPU 驱动版本 | Pytorch版本 | Torch NPU版本 | Python版本 |
| ---------------------------------- | ------------ | ----------- | ------------- | ---------- |
| Huawei Cloud EulerOS 2.0 (aarch64) | 24.1.rc3.3   | 2.1.0       | 2.1.0         | 3.9        |

您可以直接运行下列指令来恢复环境
```shell
conda env create -f environment_910c.yaml
```

### 5.3 训练配置与关键参数

我们对训练过程中的关键超参数与配置进行以下说明：

表 4 关键超参数

| Global Batch Size | Single Device Batch Size | Max Learning Rate | Learning Rate Scheduling |
| ----------------- | ------------------------ | ----------------- | ------------------------ |
| 512               | 4                        | 6e-5              | Linear                   |

 

表 5 对比的优化器及其配置

| Optimizer | Betas       | Momentum |
| --------- | ----------- | -------- |
| AdamW     | (0.9,0.999) | -        |
| SignSGD   | -           | -        |
| Muon      | (0.9,0.999) | 0.95     |
| LAMB      | (0.9,0.999) | -        |

 

## 6. 测试结果

本节在前述硬件环境与训练配置下，给出 Stable Diffusion v2 的基准测试结果，包括收敛时间、质量指标以及吞吐率与资源利用效率等方面的分析。在满足 MLPerf 收敛标准（FID ≤ 90 且 CLIP Score ≥ 0.15）的前提下，我们对不同优化算法在收敛时间、训练步数及最终生成质量等维度进行了对比，以支持横向的算法比较和纵向的配置优化。

**注意**：不同机器、随机数种子运行的结果会有差异，但整体趋势差异不大，因此此结果数值仅供参考。

### 6.1 原报告的达标耗时

表 6　达到联合质量阈值所需时间（历史记录）

> **CLIP 数值说明**　[编码器](ldm/models/clip_encoder.py)返回归一化图文向量的内积，[验证代码](ldm/models/diffusion/ddpm.py)取均值，[训练入口](main_910.py)的默认阈值为 0.15。下表沿用原报告的 15.97、15.46、16.11。原表没有注明缩放规则，不能直接与 0.15 比较。

| Optimizer | 测试用时 | 收敛指标FID | 收敛指标CLIP Score |
| --------- | -------- | ----------- | ------------------ |
| AdamW     | 1.251h   | 87.71       | 15.97              |
| SignSGD   | 1.248h   | 89.43       | 15.46              |
| Muon      | 1.117h   | 87.25       | 16.11              |
| LAMB      | 不收敛   | 不收敛      | 不收敛             |

 

### 6.2 仓库日志复核

[仓库中的四份训练日志](logs/)每 1,000 步记录一次验证结果。按同一步的 `validation/fid` ≤ 90 和 `validation/clip` ≥ 0.15 筛选，AdamW 首次达标记录为第 7,000 步，Muon 和 SignSGD 均为第 8,000 步，LAMB 到第 10,000 步仍未达标。日志中的 FID、CLIP 数值与表 6 无法逐项对应，不能据此将表 6 的用时与日志中的步数配对。

### 6.3 原报告的结果分析

从质量指标与收敛效率来看，Muon 在 FID 和 CLIP Score 上整体优于 AdamW：在相近甚至更短的训练步数内，Muon 能更快达到 MLPerf 收敛阈值，表现出更好的样本效率和更稳定的收敛轨迹。与之相比，SignSGD 的收敛行为与 AdamW 接近，在最终指标上整体略逊于 Muon，但在大部分训练区间内仍能维持与 AdamW 相当的质量水平。

![img](./img/fig2_metrics_vs_steps.png)



(a) FID与CLIP Score随训练步数变化

![img](./img/fig1_throughput_smooth_sampled.png)


（b）吞吐率随并行规模变化


![img](./img/fig4_train_loss_wallclock.png)


(c) Wall-clock 时间 vs 训练 Loss

图 4 训练指标随步数与时间变化

其次，从吞吐率与 wall-clock 视角分析，由于采用 8 卡 DDP 且 global batch size 固定为 512，三种算法在单步处理样本数上保持一致，因此吞吐率差异主要反映在每步用时上。实验结果表明，AdamW 与 SignSGD 具有更高的吞吐率，单位时间内可处理更多样本；Muon 在每步计算上的开销更大，导致整体吞吐率低于 AdamW 和 SignSGD。然而，结合收敛曲线可以看到，Muon 通过更高的样本效率部分抵消了吞吐率不足带来的 wall-clock 时间劣势，在达到目标 FID 与 CLIP 时，其总训练时间并未出现成比例的放大。

最后，从训练 loss 曲线及其 wall-clock 视图来看，Muon 在整个训练过程中呈现出更平滑且更快速下降的 loss 轨迹，在中后期 loss 水平明显低于 AdamW 和 SignSGD，表明其在优化稳定性和最终拟合质量上具有一定优势。SignSGD 的 loss 下降趋势与 AdamW 大体一致，在早期阶段略快，但后期收敛到相近水平。综合质量指标、收敛时间与吞吐率，可以认为 Muon 在生成质量和收敛效率上整体优于 AdamW 和 SignSGD，但需付出一定的计算开销；而 AdamW 与 SignSGD 在保持较高吞吐率的同时，提供了与传统基线一致的稳定收敛表现。



## 7. 运行方法

以下命令均在 `stable_diffusion/` 目录执行。请先核对数据、权重和日志的存储路径。

### 下载数据集

为了建立一个公平的基准并确保结果的再现性，我们需要使用这里提供的脚本从 MLCommons 存储中下载预处理后的时刻或原始图像。这些图像和时刻是按照以下步骤生成的：

1.  Download the metadata: `bash scripts/datasets/laion400m-download-metadata.sh --output-dir /datasets/laion-400m/metadata`
    下载元数据： `bash scripts/datasets/laion400m-download-metadata.sh --output-dir /datasets/laion-400m/metadata`
2.  Filter the metadata based on LICENSE information: `bash scripts/datasets/laion400m-filter-metadata.sh --input-metadata-dir /datasets/laion-400m/metadata --output-metadata-dir /datasets/laion-400m/metadata-filtered`
    根据 LICENSE 信息筛选元数据： `bash scripts/datasets/laion400m-filter-metadata.sh --input-metadata-dir /datasets/laion-400m/metadata --output-metadata-dir /datasets/laion-400m/metadata-filtered`
3.  Download the filtered subset: `bash scripts/datasets/laion400m-download-dataset.sh --metadata-dir /datasets/laion-400m/metadata-filtered --output-dir /datasets/laion-400m/webdataset-filtered`
    下载过滤后的子集： `bash scripts/datasets/laion400m-download-dataset.sh --metadata-dir /datasets/laion-400m/metadata-filtered --output-dir /datasets/laion-400m/webdataset-filtered`
4.  Preprocess the images to latents `bash scripts/datasets/laion400m-convert-images-to-moments.sh --input-folder /datasets/laion-400m/webdataset-filtered --output-dir /datasets/laion-400m/webdataset-moments-filtered`
    对图像进行预处理到潜在表示 `bash scripts/datasets/laion400m-convert-images-to-moments.sh --input-folder /datasets/laion-400m/webdataset-filtered --output-dir /datasets/laion-400m/webdataset-moments-filtered`

### COCO 2014


COCO 数据集是一个多功能资源，提供目标检测、分割和描述任务。该数据集包含一个庞大的验证集，拥有超过 41,000 张图像，以及超过 200,000 个标签。

对于我们的基准测试，我们采用随机选择的 30,000 张图像及其对应的标签，使用预设的种子 2023。由于我们的主要重点是计算 FID（Fréchet Inception Distance）分数，因此无需下载完整的数据集。确切的验证提示以及 FID 统计数据可以按照这里的说明[下载](https://github.com/mlcommons/training/tree/master/retired_benchmarks/stable_diffusion#coco-2014)。
我们通过以下步骤实现了这个子集：

1.  download coco-2014 validation dataset: `bash scripts/datasets/coco-2014-validation-download.sh --output-dir /datasets/coco2014`
    下载 coco-2014 验证数据集： `bash scripts/datasets/coco-2014-validation-download.sh --output-dir /datasets/coco2014`
2.  create the validation subset, and resize the images to 512x512: `bash scripts/datasets/coco-2014-validation-split-resize.sh --input-images-path /datasets/coco2014/val2014 --input-coco-captions /datasets/coco2014/annotations/captions_val2014.json --output-images-path /datasets/coco2014/val2014_512x512_30k --output-tsv-file /datasets/coco2014/val2014_30k.tsv`
    创建验证子集，并将图像大小调整为 512x512： `bash scripts/datasets/coco-2014-validation-split-resize.sh --input-images-path /datasets/coco2014/val2014 --input-coco-captions /datasets/coco2014/annotations/captions_val2014.json --output-images-path /datasets/coco2014/val2014_512x512_30k --output-tsv-file /datasets/coco2014/val2014_30k.tsv`
3.  generate the FID statistics: `bash scripts/datasets/generate-fid-statistics.sh --dataset-dir /datasets/coco2014/val2014_512x512_30k --output-file /datasets/coco2014/val2014_30k_stats.npz`
    生成 FID 统计数据： `bash scripts/datasets/generate-fid-statistics.sh --dataset-dir /datasets/coco2014/val2014_512x512_30k --output-file /datasets/coco2014/val2014_30k_stats.npz`

### 下载权重

您可以使用 MLCommons R2 Downloader 下载检查点。有关 MLCommons R2 Downloader 的更多信息，包括如何在 Windows 和专用容器镜像上运行它，请在此处查找。该基准在训练和验证过程中使用了多种网络架构：

1.   Stable Diffusion：该组件利用了 HuggingFace 上的 StabilityAI 的 512-base-ema.ckpt 检查点。虽然检查点包含了 UNet、VAE 和 OpenCLIP 文本嵌入器的权重，但在加载权重时 UNet 权重并未使用，而是被丢弃。该检查点可以通过以下命令下载：

```shell
bash <(curl -s https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh) -d checkpoints/sd https://training.mlcommons-storage.org/metadata/stable-diffusion-sd-checkpoint.uri
```

2.   Inception：在验证过程中使用 Inception 网络来计算 Fréchet Inception Distance（FID）分数。必要的权重可以通过以下命令下载：

```shell
bash <(curl -s https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh) -d checkpoints/inception https://training.mlcommons-storage.org/metadata/stable-diffusion-inception-checkpoint.uri
```

3.   OpenCLIP ViT-H-14 模型：该模型用于计算 CLIP 分数。所需的权重可以使用以下命令下载：

```shell
bash <(curl -s https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh) -d checkpoints/clip https://training.mlcommons-storage.org/metadata/stable-diffusion-clip-checkpoint.uri
```


上述脚本将处理检查点的下载和完整性验证。

### 单节点训练

```shell
bash ./train_adam.sh direct \
    -n 1 \
    -g 8 \
    -d npu \
    -c configs/train_01x08x08.yaml \
    -k checkpoints/sd/512-base-ema.ckpt
```

其他优化器的脚本同理，同时训练之前还需要在`configs/train_01x08x08.yaml`以及`train_adam.sh`中修改相关数据集、预训练权重存储位置、服务器MASTER_ADDR等，以免出现报错。
