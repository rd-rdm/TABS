# 🧪 Qwen3-0.6B Optimizer Performance Evaluation Report
(Huawei Ascend 910 NPU Platform)

## 📌 Task Overview

This experiment systematically compares the training efficiency and effectiveness of multiple mainstream optimizers while pretraining **Qwen3-0.6B** on **Huawei Ascend 910 NPUs**. Qwen3-0.6B is a decoder-only Transformer whose pretraining objective is autoregressive language modeling—predicting the next token distribution given prior context tokens. Pretraining on the C4 corpus produces a base model capturing general bilingual (English/Chinese) language patterns so that differences across optimizers can be compared objectively under the same objective.

Because Ascend NPUs differ significantly from traditional GPUs in compute model, operator implementations, graph fusion strategies, and memory hierarchy, actual convergence behavior and numerical stability may vary considerably across optimizers. Keeping model initialization, data splits, batch size, sequence length, learning rate schedule, mixed-precision policy, and step count identical, we run each optimizer independently and record training loss, NPU memory usage, throughput (tokens/s / TFLOPS), and stability anomalies (e.g., gradient spikes, oscillations, or slowdowns).

The full pipeline covers:
1. **Data Preparation & Preprocessing**: Splitting, tokenizing, indexing, and packing raw text into Qwen3-0.6B training samples with format and integrity verification.
2. **Model Training**: Launching Qwen3-0.6B pretraining on Ascend NPUs with identical batch size, sequence length, LR schedule, data-parallel partitioning, and random seeds across all optimizers.
3. **Loss Evaluation & Convergence Tracking**: Periodically evaluating test LM Loss against the target threshold while recording training loss, update norms, and learning rate schedules.
4. **Performance Analysis**: Summarizing wall-clock training time, throughput, NPU memory utilization, and operator efficiency upon reaching the target loss.

![image1](images/image1.png)

Evaluated optimizers:
- SignSGD
- AdamW
- LAMB
- Muon
- NormMuon
- Muon+LAMB (experimental)
- Dimo (in-house, validation stage)

All optimizers share identical training settings:
- Identical model initialization
- Identical dataset (mixed Chinese/English C4)
- Identical batch size and sequence length
- Identical learning rate schedule
- Identical training budget (7,000 steps)

Continuously tracked metrics:
- LM Loss
- NPU HBM memory usage
- Throughput (TFLOPS)
- Gradient update behavior and stability

---

## 📚 Dataset: C4 (Colossal Clean Crawled Corpus)

Source: https://huggingface.co/datasets/allenai/c4

This benchmark uses the Hugging Face C4 corpus built by the Allen Institute for AI from Common Crawl. Widely used in pretraining T5, UL2, PaLM, and LLaMA, C4 applies rigorous filtering:
- Removes HTML noise, garbled text, and boilerplate templates
- Strips advertisements, scripts, and auto-generated text
- Filters adult content and near-duplicate samples
- Applies normalization and tokenization cleaning for both English and Chinese

Example record:

```json
{
  "url": "https://klyq.com/beginners-bbq-class-taking-place-in-missoula/",
  "text": "Beginners BBQ Class Taking Place in Missoula!\nDo you want to get better at making delicious BBQ? You will have the opportunity, put this on your calendar now. Thursday, September 22nd join World Class BBQ Champion, Tony Balay from Lonestar Smoke Rangers. He will be teaching a beginner level class for everyone who wants to get better with their culinary skills.\nHe will teach you everything you need to know to compete in a KCBS BBQ competition, including techniques, recipes, timelines, meat selection and trimming, plus smoker and fire information.\nThe cost to be in the class is $35 per person, and for spectators it is free. Included in the cost will be either a t-shirt or apron and you will be tasting samples of each meat that is prepared.",
  "timestamp": "2019-04-25T12:57:54Z"
}
```

---

## 📦 Pretraining Data Processing Pipeline

Reference: https://gitee.com/ascend/MindSpeed-LLM/blob/2.1.0/docs/pytorch/solutions/pretrain/pretrain_dataset.md

Data conversion uses the official MindSpeed-LLM preprocessing script (`json.gz` → `mmap` format):

```bash
for file in /home/c4/c4-train.*.json.gz; do
    filename=$(basename "$file" .json.gz)
    python ./preprocess_data.py \
        --input "$file" \
        --tokenizer-name-or-path /home/qwen3_model \
        --tokenizer-type PretrainedFromHF \
        --handler-name GeneralPretrainHandler \
        --output-prefix "./dataset/${filename}" \
        --json-keys text \
        --workers 8 \
        --dataset-impl mmap \
        --append-eod \
        --log-interval 1000
done
```

Output: 1,024 binary shard pairs (e.g., `c4-train.00000-of-01024_text_document.bin` and `c4-train.00000-of-01024_text_document.idx`), totaling approximately 70 million samples.

---

## 🧠 Model Architecture: Qwen3-0.6B

This evaluation standardizes on **Qwen3-0.6B**, a compact dense decoder-only Transformer with 28 layers, 16 query heads / 8 KV heads, 32K maximum context length, and tied input/output embeddings.

Key architectural features:
- **Grouped Query Attention (GQA)**: Multiple query heads share KV heads, substantially reducing KV-cache size and memory bandwidth overhead, enabling larger batch sizes and longer sequences on Ascend NPUs.
- **Rotary Positional Embedding (RoPE)**: Supports long-context extrapolation (up to 32K) and avoids position-encoding bottlenecks so optimizer comparisons isolate optimization behavior.
- **SwiGLU Feed-Forward Network**: Offers stronger representational capacity and gradient behavior than ReLU/GeLU at comparable parameter counts.
- **RMSNorm + Pre-norm**: Enhances numerical stability for large-step deep Transformer training and reduces early-stage gradient explosion/vanishing noise.
- **QK-Norm & No QKV Bias**: Improves attention-logit numerical stability and lowers divergence risk across diverse optimizer/learning-rate combinations during extended Ascend NPU runs.
- **Multilingual Byte-Level BPE Tokenizer (~151K vocab)**: Ensures consistent, high-coverage tokenization for bilingual English/Chinese C4 text.

![image2](images/image3.png)
![image3](images/image4.png)

---

## 🎯 Convergence Criterion

The core convergence metric is **LM Loss** (average negative log-likelihood per token). Optimizers are evaluated by the absolute test-set LM Loss evaluated at fixed step intervals, using **test LM Loss ≤ 3.0** as the convergence threshold because:

1. **Realistic**: 0.6B models typically stabilize in this range.
2. **Discriminative**: Clearly separates optimizer performance.
3. **Fair**: Avoids wasting excessive compute on flat long-tail training.

Whenever test loss ≤ 3.0 is reached, we record:
- Required training steps
- Total training time
- Throughput and NPU utilization

---

## 🖥️ Test Environment

### 🧩 Ascend 910 NPU × 8
- 64 GB HBM per NPU
- Normal thermal, power, and AICore operating metrics
- Suitable for full-parameter LLM pretraining

### ⚙ Software Stack

| Component | Version |
| --- | --- |
| CANN | 8.0.rc3 |
| Python | 3.10 |
| PyTorch | 2.1.0 |
| Torch-NPU | 2.1.0.post8 |
| Transformers | 4.51.0 |
| MindSpeed-LLM | Primary training framework |

---

## 📊 Test Results and Analysis

![image4](images/image5.png)
![image5](images/image6.png)

### 1️⃣ Convergence Speed (First 1,000 Steps)
- **Fastest: Muon / NormMuon**
- LAMB: steady, slightly slower
- SignSGD: stable, average speed
- Adam: moderate
- Dimo: slow convergence

### 2️⃣ Final Convergence (7,000 Steps)
- 🥇 **Best**: NormMuon / Muon
- **Runner-up**: LAMB
- **Middle**: SignSGD, Adam
- **Weakest**: Dimo (loss > 5.5)

### 3️⃣ Stability
- **Smoothest**: Muon, NormMuon
- **Minor fluctuation**: SignSGD
- **Noticeable fluctuation**: Dimo

### 4️⃣ Convergence Target (loss ≤ 3.0)
- **Closest / fastest to converge**: Muon / NormMuon
- **Converges slowly**: LAMB, SignSGD
- **Does not converge**: Adam, Dimo

---

## 📌 Summary

- **Muon / NormMuon deliver the best overall performance**
- **LAMB is strongly stable and a reliable alternative**
- **SignSGD is usable but suboptimal**
- **Adam and Dimo are poorly suited for this task under the tested setup**

Overall, we recommend the **Muon family of optimizers for LLM pretraining on Ascend NPU platforms**.

---
