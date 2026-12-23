# Qwen3-0.6B Dense Language Model Pretraining

[← Back to AI Training Algorithm Benchmark Home](../README.md)

Autoregressive language modeling on the C4 corpus using Huawei Ascend NPUs to compare the convergence curves and training efficiency of different optimization algorithms. See the [Optimizer Performance Evaluation Report](code/README.md) for architecture details, hyperparameters, environment setup, and analysis.

## How to Run

1. Under [code/](code/), install MindSpeed-LLM and dependencies matching the versions in the report. Prepare the C4 corpus and tokenizer, then convert them to indexed binary files using [preprocess_data.py](code/preprocess_data.py).
2. Review the data prefix, tokenizer path, parallelism settings, and output path in the [0.6B pretraining script](code/examples/mcore/qwen3/pretrain_qwen3_0point6b_4K_ptd.sh). By default it uses sequence length 4,096 for 2,000 steps; verify every setting against the original config when reproducing.
3. Once configured, run from the repository root:

```bash
cd qwen3_dense/code
bash examples/mcore/qwen3/pretrain_qwen3_0point6b_4K_ptd.sh
```

## Evaluation and Logs

The [evaluation report](code/README.md) sets test LM Loss ≤ 3.0 as the convergence target. Fair time-to-target comparisons require actual test-set evaluations—training loss and validation loss cannot substitute for test metrics.

The [included training log](result/train_mcore_qwen3_0point6b_mbs40_gbs_1280_tp4pp2.log) records progress up to step 5,420 of a planned 7,000-step run. It is useful for inspecting part of the training trajectory, but alone is insufficient to recompute all final optimizer metrics in the report.
