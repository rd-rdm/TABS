# 🧪 Qwen3-0.6B 优化器性能评测报告
（基于华为 Ascend 910 NPU 平台）

## 📌 测试任务简介

本次实验围绕 **预训练 Qwen3-0.6B 模型**，在 **华为昇腾 NPU（Ascend 910）** 上系统对比多种主流优化器的训练效率与效果。Qwen3-0.6B 是基于解码式 Transformer 的通用语言模型，其预训练任务属于 自回归语言建模（autoregressive language modeling），核心目标是让模型在给定前文 token 的情况下预测下一个 token 的分布。该任务本质上属于 生成式任务（text generation） 的基础训练形式，并不直接解决分类、问答等下游任务，但通过在大规模文本上的预训练，模型能够习得通用的语言理解与生成能力，为后续的问答、文本补全、对话交互、信息抽取等各种任务提供统一的语言基础。在本实验中，通过在 C4 语料上进行语言模型训练，我们能够获得一个能够稳定建模中英文自然语言规律的基础模型，从而使优化器之间的性能差异可以在相同的语言建模目标下得到客观比较。
在此背景下，本次实验在华为昇腾 NPU 训练平台上开展系统性的优化器性能评测，核心目标是比较多种主流优化算法（如 SignSGD、AdamW、LAMB 以及 Muon）在昇腾架构上的训练效率与收敛效果。由于昇腾 NPU 在算力模式、算子实现、图融合策略以及内存体系结构上均与传统 GPU 不同，不同优化器在该平台上的实际收敛行为和数值稳定性可能存在显著差异。因此，通过在统一的预训练任务上对比优化器表现，可以为大模型在昇腾平台上的训练策略选择提供可靠的参考。
在整个测试过程中，我们保持所有优化器的实验条件完全一致，包括模型初始化方式、训练数据划分、batch size、序列长度、学习率调度、混合精度策略和训练步数。每种优化器均在独立的训练任务中运行，同时记录训练损失、显存/NPU 内存占用情况、吞吐率（tokens/s），并观察可能出现的数值不稳定、梯度震荡或收敛减速等问题。通过执行完整的预训练流程，可以全面评估不同优化器在昇腾平台上的收敛速度、稳定性和资源效率。
本测试任务涵盖从数据加载到性能统计的完整训练过程，包括：
（1）数据准备与预处理：对文本语料进行切分、分词、索引化和打包处理，生成适配Qwen3-0.6B的训练样本，并完成格式和完整性检查。
（2）模型训练流程：在昇腾NPU环境中启动Qwen3-0.6B的训练作业，保持所有优化器使用统一的batch size、序列长度、学习率调度策略、数据并行划分方式和随机种子设置，以确保对比公平性。
（3）loss 评估与收敛判定：训练过程中定期运行测试集评估，统计测试集 loss，并依据 loss 阈值判断是否收敛。同时记录各类训练过程指标，如训练loss、参数更新范数、学习率变化等。
（4）训练性能统计与分析：在模型达到目标测试集 loss 的前提下，对不同优化器的训练时间、吞吐率、NPU内存利用率、算子执行效率等关键指标进行汇总，用于评价昇腾平台在大模型训练场景下的综合表现。
![image1](images/image1.png)
评测的优化器包括：

- SignSGD
- AdamW
- LAMB
- Muon
- NormMuon
- Muon+LAMB（实验性）
- Dimo（自研方法，验证阶段）

Ascend NPU 与传统 GPU 在 **算力模式、算子支持、内存结构** 上均存在显著差异，因此在该平台上评测优化器具有重要意义。

我们在所有优化器之间保持**完全一致的训练配置**：

- 统一的模型初始化
- 统一的数据集（C4 中英文混合版）
- 统一的 batch size / seq length
- 相同的学习率调度策略
- 完全一致的训练步数（7000 steps）

整个实验过程中持续记录：

- LM Loss
- NPU 显存使用
- 吞吐率（TFLOPS）
- 梯度更新行为与稳定性

---

## 📚 数据集介绍：C4（Colossal Clean Crawled Corpus）

数据来源：  
https://huggingface.co/datasets/allenai/c4

本次测试使用的数据集来源于 HuggingFace 提供的 C4（Colossal Clean Crawled Corpus）语料库，是由 Allen Institute for AI 基于大规模网络抓取数据（Common Crawl）构建的高质量文本数据集。C4 是目前语言模型预训练中最常用的数据集之一，已被广泛用于T5、UL2、PaLM、LLaMA 等模型的预训练研究。本项目采用其中的中英文混合版本，以支持 Qwen3-0.6B 对双语场景的建模能力。
C4 在构建过程中进行了以下严格清洗步骤：

- 移除 HTML 噪声、乱码与模板化内容
- 清理广告、脚本、自动生成文本
- 剔除成人内容及重复度高的样本
- 针对中英文同时进行正则化与分词清洗

其语义质量高、噪声少、规模大，非常适合作为大模型预训练语料。数据格式示例如下：

```bash
{
  'url': 'https://klyq.com/beginners-bbq-class-taking-place-in-missoula/',
  'text': 'Beginners BBQ Class Taking Place in Missoula!\nDo you want to get better at making delicious BBQ? You will have the opportunity, put this on your calendar now. Thursday, September 22nd join World Class BBQ Champion, Tony Balay from Lonestar Smoke Rangers. He will be teaching a beginner level class for everyone who wants to get better with their culinary skills.\nHe will teach you everything you need to know to compete in a KCBS BBQ competition, including techniques, recipes, timelines, meat selection and trimming, plus smoker and fire information.\nThe cost to be in the class is $35 per person, and for spectators it is free. Included in the cost will be either a t-shirt or apron and you will be tasting samples of each meat that is prepared.',
  'timestamp': '2019-04-25T12:57:54Z'
}
```

---

## 📦 预训练数据集处理流程

https://gitee.com/ascend/MindSpeed-LLM/blob/2.1.0/docs/pytorch/solutions/pretrain/pretrain_dataset.md

数据由 MindSpeed-LLM 官方工具完成转换。

示例处理脚本（json.gz → mmap 格式）：

```bash
for file in /home/c4/c4-train.*.json.gz; do
    filename=$(basename "$file" .json.gz)
    python ./preprocess_data.py         --input "$file"         --tokenizer-name-or-path /home/qwen3_model         --tokenizer-type PretrainedFromHF         --handler-name GeneralPretrainHandler         --output-prefix "./dataset/${filename}"         --json-keys text         --workers 8         --dataset-impl mmap         --append-eod         --log-interval 1000
done
```
处理结果
1024个二进制文件（示例：c4-train.00000-of-01024_text_document.bin、c4-train.00000-of-01024_text_document.idx）。
约7000万samples。
---

## 🧠 模型架构介绍：Qwen3-0.6B

本次优化器评测统一采用 Qwen3-0.6B 作为基准模型。Qwen3-0.6B 属于 Qwen3 系列中的小参数量稠密模型，整体架构为经典的 Decoder-only Transformer，共有 28 层 Transformer Block，注意力头配置为 16 个 Query 头 / 8 个 KV 头，最大上下文长度为 32K，并采用与输出层共享权重的词嵌入矩阵，以在有限参数规模下最大化表示能力。

关键架构改进包括：

- Grouped Query Attention（GQA）: 将多个 Query 头共享同一组 Key/Value 头，在基本不牺牲建模能力的前提下显著降低 KV 缓存尺寸和显存带宽开销。对于在昇腾 NPU 上进行长上下文训练和多组优化器对比实验，可以在相同硬件资源下支持更大的 batch size 和更长的序列，有利于放大不同优化器在收敛速度与稳定性上的差异。
- RoPE 旋转位置编码: 采用 Rotary Positional Embedding 替代绝对位置编码，天然支持长上下文外推能力，并简化实现。对于本任务中 32K 上下文长度的预训练场景，可以避免因位置编码失效导致的长序列训练不稳定，从而确保不同优化器的性能对比主要来自优化算法本身，而非位置编码瓶颈。
- SwiGLU 前馈网络: 在每个 Transformer Block 中，前馈子层采用 SwiGLU 激活形式，在相近参数量的前提下比传统 ReLU/GeLU 提供更强的表示能力和更好的梯度行为，有助于在 0.6B 这一小规模模型上尽可能接近较大模型的非线性表达能力，使得 loss 曲线更能反映优化器本身的优劣。
- RMSNorm + Pre-norm: 整网采用 RMSNorm 且为 Pre-norm 设计（在注意力和前馈模块之前进行归一化），可显著提升深层 Transformer 在大步长训练时的数值稳定性，减弱不同优化器在 early stage 由于梯度爆炸/消失带来的干扰，使对比更关注在收敛速度和最终 test loss 水平上的差异。
- QK-Norm & 移除 QKV bias: 相较前一代模型，Qwen3 在注意力中引入 QK-Norm 并移除了 QKV bias，以改善注意力打分的数值特性，降低在不同优化器/不同学习率组合下出现训练发散的概率，使整个实验在昇腾 NPU 上长时间预训练时更加稳健。
- 多语言大词表 BBPE Tokenizer: 使用Qwen系列统一的字节级BPE分词器，词表规模约151k，兼顾中英文及多语言表示能力，对于本报告中采用的中英文 C4数据集，可在输入层就保证分词的一致性和高覆盖率，避免由于分词质量差而放大不同优化器之间的性能波动。

综合来看Qwen3-0.6B在保持参数规模适中的前提下，引入了GQA、SwiGLU、RoPE、RMSNorm与QK-Norm等一系列有利于 稳定训练与高效推理 的设计。一方面，这些设计保证了模型在华为昇腾NPU 上可以以较高吞吐率和较长序列长度运行，便于系统性地测试 SignSGD、AdamW、Muon、LAMB等优化器在相同硬件与模型架构下的收敛速度、最终测试集loss以及数值稳定性；另一方面，0.6B 规模又使得单机多卡可以同时跑多组实验，满足本次优化器评测任务对实验效率和可复现性的要求。

![image2](images/image3.png)
![image3](images/image4.png)
---

## 🎯 收敛判定标准

本次测试采用 语言模型损失（LM Loss） 作为核心收敛指标。由于 Qwen3-0.6B 在中英文 C4 语料上的训练目标为标准的自回归语言建模任务，其训练 loss 即为跨 token 的平均负对数似然（Negative Log-Likelihood），能够直接衡量模型对语料分布的拟合程度。因此，本次测试的优化器性能比较以 测试集 loss 的绝对值 作为最终评估标准，而非验证集趋势或困惑度等派生指标。
在训练过程中，我们每隔固定步数在测试集中运行一次评估，记录当前模型的 LM Loss。为了确保不同优化器的训练进度在统一的精度基准下进行比较，我们采用 **测试集 LM Loss ≤ 3.0** 作为收敛阈值。

原因包括：

1. 合理：0.6B 模型一般在此区间达到稳定
2. 敏感：能明显区分优化器性能差异
3. 公平：避免尾部长时间训练过度浪费资源

每当 loss ≤ 3.0，将记录：

- 所需训练步数
- 总训练耗时
- 吞吐率与 NPU 利用率

---

## 🖥️ 测试环境

### 🧩 Ascend 910 NPU × 8

- 每卡 64GB HBM
- 温度、功耗、AICore 正常
- 适合大模型全参数训练

### ⚙ 软件版本

| 组件 | 版本 |
|------|------|
| CANN | 8.0.rc3 |
| Python | 3.10 |
| PyTorch | 2.1.0 |
| Torch-NPU | 2.1.0.post8 |
| Transformers | 4.51.0 |
| MindSpeed-LLM | 主训练框架 |

---

## 📊 测试结果与分析

![image4](images/image5.png)
![image5](images/image6.png)

### 1️⃣ 收敛速度（前 1000 步）

- **最快：Muon / NormMuon**
- LAMB 速度稳定略慢
- SignSGD 稳定但不突出
- Adam 中规中矩
- Dimo 收敛缓慢

### 2️⃣ 最终收敛（7000 steps）

最优：

- 🥇 NormMuon / Muon  
次优：LAMB  
中等：SignSGD、Adam  
最差：Dimo（loss > 5.5）

### 3️⃣ 稳定性

- 最平滑：Muon、NormMuon
- 轻微波动：SignSGD
- 明显波动：Dimo

### 4️⃣ 收敛目标（loss ≤ 3.0）

- 最接近收敛：Muon / NormMuon
- 可收敛但较慢：LAMB、SignSGD
- 不收敛：Adam、Dimo

---

## 📌 总结

本次优化器评测得出：

- **Muon / NormMuon 综合表现最佳**
- **LAMB 稳定性强，是稳健选择**
- **SignSGD 表现尚可但非最佳**
- **Adam、Dimo 不适合此任务**

最终，我们推荐在 Ascend NPU 平台上使用 **Muon 系列优化器进行大模型预训练**。

---
