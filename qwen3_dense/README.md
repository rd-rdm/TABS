# Qwen3-0.6B 稠密语言模型预训练

[← 返回 AI 训练算法测试基准首页](../README.md)

在昇腾 NPU 上使用 C4 语料进行自回归语言建模，比较不同优化器的收敛曲线和训练效率。模型结构、超参数、运行环境与原实验分析见[优化器性能评测报告](code/README.md)。

## 运行入口

1. 在 [code/](code/) 目录按报告中的环境版本准备 MindSpeed-LLM 和依赖。准备好 C4 文本与分词器，用 [preprocess_data.py](code/preprocess_data.py) 转换为训练可读的索引数据。
2. 检查 [0.6B 预训练示例](code/examples/mcore/qwen3/pretrain_qwen3_0point6b_4K_ptd.sh) 的数据前缀、分词器位置、并行配置和输出路径。该脚本默认序列长度为 4,096，训练 2,000 步，复现实验时需逐项核对原始配置。
3. 配置完成后，在仓库根目录执行以下命令。

```bash
cd qwen3_dense/code
bash examples/mcore/qwen3/pretrain_qwen3_0point6b_4K_ptd.sh
```

## 评测与记录

[评测报告](code/README.md)将测试集 LM Loss ≤ 3.0 设为目标。比较达标时间时，需有对应测试集的实际评估记录。训练损失和验证损失不能代替测试集指标。

[随仓库提供的日志](result/train_mcore_qwen3_0point6b_mbs40_gbs_1280_tp4pp2.log)记录至第 5,420 步，计划步数为 7,000 步。该文件可用于核对部分训练过程，单凭它无法复算报告中全部优化器的最终结果。
