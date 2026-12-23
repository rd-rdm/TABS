# English-to-Chinese Machine Translation

[← Back to AI Training Algorithm Benchmark Home](../README.md)

This task trains a PyTorch Transformer model for English-to-Chinese translation on the WMT 2018 news corpus, comparing the training efficiency of **SGDM**, **NAG**, **AdamW**, and **NAdamW**.

The task design target is stable validation BLEU with a best score ≥ 26. The historical experiments under "Test Results" report the cumulative time to reach validation BLEU ≥ 25. Because the two thresholds measure different goals, timings in the table cannot be used directly to compare time to BLEU ≥ 26.

The [training script](train.py) evaluates validation BLEU with sacreBLEU at the end of each epoch and saves checkpoints / triggers early stopping based on BLEU improvement. The cumulative time recorded in CSV logs includes per-epoch validation.

Implementation notes reference the Zhihu tutorial: [Playing with PyTorch Transformer for English-to-Chinese Translation](https://zhuanlan.zhihu.com/p/347061440).

- **Data Preparation & Preprocessing**: Obtain training and validation splits from the WMT 2018 Chinese-English news dataset, apply BPE tokenization via SentencePiece, build vocabularies, convert sentences to token IDs, and pack batches with consistency checks.
- **Model Construction & Configuration**: Deploy the Transformer encoder-decoder architecture with adaptations for batched greedy decoding and PyTorch version compatibility.
- **Training & Optimization**: Execute training runs and evaluate hyperparameter settings.
- **Quality Evaluation & Convergence**: Periodically validate using sacreBLEU and judge convergence by BLEU stability and threshold attainment.
- **Performance Analysis**: Summarize training duration and BLEU scores across configurations to assess efficiency and translation quality.

## Dataset

Data is sourced from the [WMT 2018 Chinese-English track](https://www.statmt.org/wmt18/translation-task.html), stored as aligned English-Chinese sentence pairs:
- `['Some analysts argue that the negative effects of such an outcome would only last for "months."' ; '某些分析家认为军事行动的负面效果只会持续短短“几个月”。']`
- `['The Fed apparently could not stomach the sell-off in global financial markets in January and February, which was driven largely by concerns about further tightening.' ; '美联储显然无法消化1月和2月的全球金融市场抛售，而这一抛售潮主要是因为对美联储进一步紧缩的担忧导致的。']`

## Data Processing

- **Tool**: [SentencePiece](https://github.com/google/sentencepiece)
- **Extraction**: `./data/get_corpus.py` extracts bilingual sentence pairs from train, dev, and test splits into `corpus.en` and `corpus.ch` (one sentence per line).
- **Tokenizer Training**: `./tokenizer/tokenize.py` calls `sentencepiece.SentencePieceTrainer.Train()` on `corpus.en` and `corpus.ch`, producing `chn.model`, `chn.vocab`, `eng.model`, and `eng.vocab` inside `./tokenizer` (model files and corresponding vocabularies).

## Model

Based on Harvard's open-source [The Annotated Transformer (transformer-pytorch)](http://nlp.seas.harvard.edu/2018/04/03/attention.html) (Chinese walkthrough: [Zhihu reference](https://zhuanlan.zhihu.com/p/144825330)).

## Requirements

Tested on Python 3.10.18 and PyTorch 2.1.0. Packaged environment archive: [Trans_env.tar](https://pan.baidu.com/s/1yFaCoI-3I7lOJoPNatGcaA?pwd=2akj).

Core dependencies:
- `numpy`
- `tqdm`
- `pytorch >= 1.5.1`
- `sacrebleu >= 1.4.14`
- `sentencepiece >= 0.1.94`

From the repository root, enter the task directory and install dependencies. If tokenizer files are missing on the first run, run the last two commands using the relative paths expected by [get_corpus.py](data/get_corpus.py) and [tokenize.py](tokenizer/tokenize.py). Note that the original pipeline merges train, dev, and test text when fitting the tokenizer; be explicit about this when reproducing.

```bash
cd Translation
python -m pip install -r requirements.txt
(cd data && python get_corpus.py)
(cd tokenizer && python tokenize.py)
```

## Code Archive

Packaged code: [NMT](https://pan.baidu.com/s/1daUvr5PKm8-0Wl9cCRoRcQ?pwd=jwh2).

## How to Run

Model parameters are configured in `config.py`. The evaluated optimizers are **SGDM**, **NAG**, **AdamW**, and **NAdamW**.

| Optimizer | Momentum | Betas | Weight Decay |
| :---: | :---: | :---: | :---: |
| SGDM | 0.9 / 0.95 / 0.98 | No | No |
| NAG | 0.9 / 0.95 / 0.98 | No | No |
| AdamW | No | (0.9 / 0.95 / 0.98, 0.999) | 0.01 |
| NAdamW | No | (0.9 / 0.95 / 0.98, 0.999) | 0.01 |

On Huawei Ascend 910C, verify device visibility and data paths in [config.py](config.py) first. The example below runs inside `Translation/`; swap the script to `main_NadamW.py`, `main_SGDM.py`, or `main_NAG.py` to switch optimizers.

```bash
mkdir -p logs/batch-32 experiment
python main_AdamW.py
```

Before running, check `csv_path` in [train.py](train.py) so separate runs use distinct log files. The default log `experiment/train.log` is recreated on startup, so back up existing logs and checkpoints first. Evaluation records Loss and BLEU; the current evaluation function does not automatically write full translations to `experiment/output.txt`.

> Running on Huawei Ascend 910C takes roughly 3,000 seconds per epoch.

## Test Results

First, a special note: calling the standard PyTorch SGD optimizer directly failed to converge, as shown in Figure 1—validation loss for SGDM and NAG barely decreased.

![Figure 1](p1.png)

To work around this, we configured the Adam-based optimizer to emulate SGD-style updates. Figure 2 shows a representative comparison at `batch_size=32`, `lr=1e-4`, and `momentum=0.9`: the two Adam-type optimizers perform similarly and converge substantially better than the two SGD-based methods.

![Figure 2](p2.png)

Historical records indicate that compared with CloudBrain 2.5, CloudBrain 3 showed clear improvements for AdamW and NAdamW, slight improvement for SGDM, and a drop for NAG.

![Figure 3](p3.png)

The table below reports cumulative time (hours) to reach validation **BLEU ≥ 25** at learning rate `1e-4`. In the first column, the first value is momentum (for SGDM/NAG) or β₁ (for AdamW/NAdamW), and the second value is batch size. The fastest optimizer in each row is bolded.

| Momentum or β₁ + Batch Size | SGDM | NAG | AdamW | NAdamW |
| :---: | :---: | :---: | :---: | :---: |
| 0.9+32 | 6.21 | 6.40 | 4.66 | **4.62** |
| 0.95+32 | 6.09 | 7.50 | 5.24 | **4.18** |
| 0.98+32 | 7.39 | 7.17 | 5.81 | **4.67** |
| 0.9+50 | 6.24 | 6.08 | **4.53** | 4.90 |
| 0.95+50 | 6.14 | 6.15 | 5.10 | **4.99** |
| 0.98+50 | 7.89 | 7.03 | 5.59 | **4.81** |
| 0.9+64 | 6.34 | 7.29 | **5.12** | 5.41 |
| 0.95+64 | 6.62 | 6.17 | 5.52 | **4.87** |
| 0.98+64 | 8.70 | 8.66 | 5.82 | **5.15** |

- **Optimizer Comparison**: Across the 9 settings, arithmetic mean times are 4.84 h (NAdamW), 5.27 h (AdamW), 6.85 h (SGDM), and 6.94 h (NAG). NAdamW is fastest in 7 of 9 rows, and AdamW is fastest in the remaining 2.
- **Momentum & Batch Size**: Across all 9 runs, SGDM and NAG are slower at momentum 0.98 than at 0.9 for the same batch size. Averaged by batch size, SGDM and NAdamW are fastest at batch size 32, while NAG and AdamW are fastest at batch size 50.
- **Parameter Selection**: The original notes recommended NAdamW with β₁ = 0.9 and batch size 32 (4.62 h). The fastest single entry in the table is NAdamW with β₁ = 0.95 and batch size 32 (4.18 h).
- **Recommendation**: The original study recommends prioritizing NAdamW while avoiding overly high momentum and oversized batches. These conclusions apply specifically to the configurations above and the BLEU ≥ 25 threshold.

## Single-Sentence Translation Verification

Save a trained checkpoint to `config.model_path` (default `./experiment/model.pth`). Set the sample input sentence in `translate_example()` inside [main_AdamW.py](main_AdamW.py), then run from `Translation/`:

```bash
python -c "from main_AdamW import translate_example; translate_example()"
```

Example English input:

```text
The near-term policy remedies are clear: raise the minimum wage to a level that will keep a fully employed worker and his or her family out of poverty, and extend the earned-income tax credit to childless workers.
```

Dataset reference translation (Chinese):

```text
近期的政策对策很明确：把最低工资提升到足以一个全职工人及其家庭免于贫困的水平，扩大对无子女劳动者的工资所得税减免。
```

Model output with beam size = 3 (Chinese):

```text
短期政策方案很清楚:把最低工资提高到充分就业的水平,并扩大向无薪工人发放所得的税收信用。
```
