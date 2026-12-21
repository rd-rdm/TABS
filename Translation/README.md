# 英译中机器翻译

[← 返回 AI 训练算法测试基准首页](../README.md)

本任务使用 PyTorch Transformer 在 WMT 2018 英中新闻语料上训练英译中模型，比较 SGDM、NAG、AdamW 与 NAdamW 的训练效率。

任务设计目标为验证 BLEU 稳定且最优值 ≥ 26。“测试结果”节的历史实验统计达到验证 BLEU ≥ 25 的时间。两个阈值对应不同问题，表中耗时不能直接用于比较达到 26 的速度。

[训练程序](train.py)在每轮结束时用 sacreBLEU 计算验证集 BLEU，按 BLEU 改善情况保存模型和早停。CSV 中的累计时间包含该轮的验证。

项目说明参考知乎文章：[教你用PyTorch玩转Transformer英译中翻译模型！](https://zhuanlan.zhihu.com/p/347061440)

- 数据准备与预处理：从 WMT 2018 英中新闻数据集获取训练集与验证集，通过 sentencepiece 工具实现 BPE 分词，完成词表构建、句子 id 转换、batch 封装等格式处理与一致性检查；
- 模型搭建与配置：在测试系统上部署 Transformer 编解码器架构，遵循项目适配要求完成组件调整（批量贪心解码、PyTorch 版本兼容）；
- 模型训练与优化：执行模型训练作业，探索有效的模型结构及超参数配置；
- 质量评估与收敛判定：训练过程中定期对模型进行验证，通过 sacrebleu 工具计算译文 BLEU 值，依据验证集 BLEU 值的稳定性与达标情况判定是否收敛；
- 性能统计与分析：在模型收敛的前提下，对训练耗时、BLEU 值（不同组件 / 参数下）等指标进行汇总分析，用于评价测试系统在英译中机器翻译任务上的训练效率与翻译质量。



## 数据集介绍

数据集来自 [WMT 2018 Chinese-English track](https://www.statmt.org/wmt18/translation-task.html)。原始数据按英中句对存储。
- ['Some analysts argue that the negative effects of such an outcome would only last for “months.”'；   '某些分析家认为军事行动的负面效果只会持续短短“几个月”。'],
- ['The Fed apparently could not stomach the sell-off in global financial markets in January and February, which was driven largely by concerns about further tightening.'；   '美联储显然无法消化1月和2月的全球金融市场抛售，而这一抛售潮主要是因为对美联储进一步紧缩的担忧导致的。']

## 数据处理

- 工具：[sentencepiece](https://github.com/google/sentencepiece)
- 预处理：`./data/get_corpus.py`抽取train、dev和test中双语语料，分别保存到`corpus.en`和`corpus.ch`中，每行一个句子。
- 训练分词模型：`./tokenizer/tokenize.py`中调用了sentencepiece.SentencePieceTrainer.Train()方法，利用`corpus.en`和`corpus.ch`中的语料训练分词模型，训练完成后会在`./tokenizer`文件夹下生成`chn.model`，`chn.vocab`，`eng.model`和`eng.vocab`，其中`.model`和`.vocab`分别为模型文件和对应的词表。

## 模型

采用Harvard开源的 [transformer-pytorch](http://nlp.seas.harvard.edu/2018/04/03/attention.html) ，中文说明可参考 [传送门](https://zhuanlan.zhihu.com/p/144825330) 。

## 配置需求

此仓库在Python 3.10.18 和PyTorch 2.1.0 上进行了测试。详细环境已打包[Trans_env.tar](https://pan.baidu.com/s/1yFaCoI-3I7lOJoPNatGcaA?pwd=2akj)
主要要求是：

- numpy
- tqdm
- pytorch >= 1.5.1
- sacrebleu >= 1.4.14
- sentencepiece >= 0.1.94

从仓库根目录进入任务目录，安装依赖。首次运行若缺少分词模型，按[语料提取脚本](data/get_corpus.py)和[分词训练脚本](tokenizer/tokenize.py)的相对路径执行后两行。原流程合并了训练、验证和测试文本来拟合分词器，复现实验时需注明这一点。

```bash
cd Translation
python -m pip install -r requirements.txt
(cd data && python get_corpus.py)
(cd tokenizer && python tokenize.py)
```

## 代码打包
代码打包[NMT](https://pan.baidu.com/s/1daUvr5PKm8-0Wl9cCRoRcQ?pwd=jwh2)

## 运行

模型参数在`config.py`中设置。所测试的优化器为SGDM, NAG, AdamW, NAdamW。

| 优化器 | Momentum | Betas | Weight_decay |
| :--------: | :----------------: | :------------------------: | :--------: | 
|   SGDM     |   0.9/0.95/0.98    |       No                   |     No     |  
|   NAG      |   0.9/0.95/0.98    |       No                   |     No     | 
|   AdamW    |   No               |     (0.9/0.95/0.98, 0.999) |     0.01   |  
|   NAdamW   |   No               |     (0.9/0.95/0.98, 0.999) |     0.01   |


在昇腾 910C 环境中，先检查 [config.py](config.py) 的设备可见性和数据路径。以下示例在 `Translation/` 目录运行。切换优化器时可将脚本换为 `main_NadamW.py`、`main_SGDM.py` 或 `main_NAG.py`。

```bash
mkdir -p logs/batch-32 experiment
python main_AdamW.py
```

运行前核对 [train.py](train.py) 的 `csv_path`，不同实验应使用独立记录。默认日志 `experiment/train.log` 会在启动时重建，请备份旧日志和模型。测试阶段记录 Loss 和 BLEU，当前评估函数不会自动将完整译文写入 `experiment/output.txt`。

> 在华为昇腾910C上运行，每个epoch用时3000秒左右。


## 测试结果

首先给出一个特别说明。如果我们直接调用的SGD优化器无法实现收敛，如下图所示。可以看出使用SGD优化器的SGDM和NAG的loss在验证集上基本没有下降。

![图1](p1.png)


为了解决这个问题，我们使用Adam优化器通过设置参数退化至SGD类算法。我们给出一个常规的，有代表性的比较结果，如下图所示。在Batch size=32, Learning rate=1e-4,momentum=0.9时，两个Adam类型的优化器表现接近且相较于两类SGD算法收敛性能更好。

![图2](p2.png)

原实验记录显示，与云脑 2.5 相比，云脑 3 上 AdamW 和 NAdamW 的结果有明显改善，SGDM 略有改善，NAG 的表现有所下降。

![图3](p3.png)

下表给出学习率 1e-4 下达到验证 BLEU ≥ 25 的累计时间（小时）。首列中，第一项为 SGDM/NAG 的动量或 AdamW/NAdamW 的 β₁，第二项为批次大小。每行加粗该组最短耗时。

| 动量或 β₁ + 批次大小 | SGDM | NAG | AdamW | NAdamW |
| :---------: | :------: | :-----: | :-------: | :------: |
|   0.9+32    |   6.21   |   6.40  |    4.66   | **4.62** |
|   0.95+32   |   6.09   |   7.50  |    5.24   | **4.18** |
|   0.98+32   |   7.39   |   7.17  |    5.81   | **4.67** |
|   0.9+50    |   6.24   |   6.08  |  **4.53** |   4.90   |
|   0.95+50   |   6.14   |   6.15  |    5.10   | **4.99** |
|   0.98+50   |   7.89   |   7.03  |    5.59   | **4.81** |
|   0.9+64    |   6.34   |   7.29  |  **5.12** |   5.41   |
|   0.95+64   |   6.62   |   6.17  |    5.52   | **4.87** |
|   0.98+64   |   8.70   |   8.66  |    5.82   | **5.15** |

- 优化器对比。按上表 9 组数据取算术平均，NAdamW、AdamW、SGDM 和 NAG 分别为 4.84、5.27、6.85 和 6.94 小时。NAdamW 在 7 组中耗时最短，AdamW 在另 2 组中耗时最短。

- 动量与批次大小。在这 9 组实验中，SGDM 和 NAG 的耗时在动量为 0.98 时均高于相同批次下的 0.9 组。按批次分组取平均，SGDM、NAdamW 在批次大小 32 时用时最短，NAG 和 AdamW 在批次大小 50 时用时最短。

- 参数选择。原实验推荐 NAdamW、β₁ = 0.9、批次大小 32，该组为 4.62 小时。按表内记录，最短用时为 4.18 小时，对应 NAdamW、β₁ = 0.95、批次大小 32。

- 原实验建议在本任务中优先尝试 NAdamW，并避免过高的动量和过大的批次。上述比较限定在表中配置和 BLEU ≥ 25 的条件下。

## 单句翻译验证

将训练好的模型保存到 `config.model_path`（默认 `./experiment/model.pth`）。在 [main_AdamW.py](main_AdamW.py) 的 `translate_example()` 中设置示例句，然后在 `Translation/` 目录执行：

```bash
python -c "from main_AdamW import translate_example; translate_example()"
```

如英文输入单句为：

```
The near-term policy remedies are clear: raise the minimum wage to a level that will keep a fully employed worker and his or her family out of poverty, and extend the earned-income tax credit to childless workers.
```

数据集中的翻译对应为：

```
近期的政策对策很明确：把最低工资提升到足以一个全职工人及其家庭免于贫困的水平，扩大对无子女劳动者的工资所得税减免。
```

beam size = 3的翻译结果为：

```
短期政策方案很清楚:把最低工资提高到充分就业的水平,并扩大向无薪工人发放所得的税收信用。
```
