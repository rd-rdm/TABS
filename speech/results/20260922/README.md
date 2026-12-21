# Conformer-CTC 现有实验结果（2026-09-22）

本包为真实实验的公开数值导出，不是新训练，不是四算法×五种子的完整正式成绩。
共19条独立实验记录，包括中断和数值失败；各续训分支共享的父记录不能重复计为新的独立试验。

## 最新四算法对比图（2026-09-23 更新）

![四算法 seed 42 对比](comparisons/seed42_updated_adamw/seed42_comparison.png)

本图的 AdamW 使用已完成的 `adamw_hold498703` 分支，替代原1%峰值续训曲线；另外三算法不变。仅更新图表展示，没有新增训练或更改实验数值。
[SVG](comparisons/seed42_updated_adamw/seed42_comparison.svg) · [数据与分支说明](comparisons/seed42_updated_adamw/README.md)。旧图保留在 [historical_figures/500k_resume_1pct.png](historical_figures/500k_resume_1pct.png)。

## 本次 AdamW 非零步长续训

从500k父分支第498703步恢复，固定保持检查点实际学习率 `3.5261731702440425e-08`，没有先归零再抬升。
第584593步按验证平台规则正常结束，两节点退出0；最终16rank检查点存在，结果与结束事件一致。
累计纯训练115200.13611185201秒，续训新增16800.0222897951秒（约4小时40分钟）。
最后 Test WER 4.7348%、验证WER 8.3117%，CTC loss（测试／验证）0.148761／0.286733。
最佳验证检查点第547775步：验证WER 8.2956%，对应TestWER 4.7167%。
连续6次后续验证未相对有效改善基准降低至少0.0005 WER比例而停止；这是工程平台判据，不是数学收敛证明。

![本次续训](adamw_hold498703/overview.png)

[续训局部放大图](adamw_hold498703/continuation_zoom.png) · [SVG](adamw_hold498703/continuation_zoom.svg) · [放大图评估数据](adamw_hold498703/continuation_evaluations.csv)。局部图横轴为恢复后的新增纯训练小时，纵轴放大、不从零开始；包含恢复点和7个新完整评估点，无平滑。

## 文件和口径

- 每个分支含 `summary.json`、`configuration.json`、`evaluations.csv`、`training.csv`、`events.public.jsonl`、PNG/SVG。
- CSV/JSON 的WER是比例，图表及下表是百分数；时间是含对应父段的累计纯训练秒数，不含停机等待。
- `evaluations.csv` 为真实完整过滤后评估；训练batch loss与完整测试/验证CTC loss分开，不能互相替代。
- `events.public.jsonl` 是保留数值的公开派生日志，不是完整原始哈希链；原始日志和检查点仍保存在本地/原存储。
- 训练记录未出现的数值不补造；非有限诊断数值仅以字符串明确表示，不改成零。
- `configuration.json` 来自对应run manifest的实际训练配置。旧记录缺失的字段不猜测；公开训练入口并未因此增加全部历史续训能力。
- `best_validation` 按最低验证WER（同值最早）选点，`test_at_best_validation` 是同次测试结果；`last_*` 是最后完整评估。
- 历史 `algorithm_failure + max_training_seconds/max_steps` 表示旧预算内未达目标，不等同NaN、OOM或硬件故障。
- 用户停止与外部中断只报告最后完整评估，不伪造准确停止时刻的WER。
- 过滤口径：test-clean 2472条（原始2620）；dev-clean+dev-other 5348条（原始5567），不是原论文完整测试口径。
- 各算法/调度的dropout、正则化、停止规则和运行条件不同，只能描述结果，不能据此作优化器公式的因果排名或统计显著性结论。
- 历史无裁剪Nesterov失败、稳定化诊断等见 `historical_attempts.json`；诊断没有WER时明确保留为空。
- 这里只整理已发生的实验，未完成其余种子，不混合配置形成五种子成绩。
- 不上传账号、密码、SSH材料、内部节点地址、私有目录、数据集音频、转写文本或大型检查点。
- 下表各行是独立分支记录，有共享父段；不要将各行时间或评估次数求和解释为不重复的计算量。
- `historical_figures/` 保留此前四套对比图；图中的历史参考目标不代表当前平台停止条件。

## 分支结果

| 实验 | 停止原因／状态 | 最后评估步数 | 累计纯训练秒 | 最后Test WER | 最后验证WER | 最佳验证对应Test WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [nadamw_cosine500k](nadamw_cosine500k/summary.json) | test_target_reached | 443091 | 88800.060 | 4.5497% | 8.2083% | 4.5497% |
| [nadamw_inverse_sqrt](nadamw_inverse_sqrt/summary.json) | max_training_seconds | 505351 | 101780.087 | 5.5906% | 9.5952% | 5.6673% |
| [nadamw_cosine99999_floor1pct](nadamw_cosine99999_floor1pct/summary.json) | max_training_seconds | 506404 | 101780.185 | 5.0396% | 8.7952% | 4.8771% |
| [nadamw_500k_resume_floor1pct](nadamw_500k_resume_floor1pct/summary.json) | validation_plateau | 574307 | 115200.019 | 4.5361% | 8.0199% | 4.4593% |
| [nadamw_99999_resume_floor1pct](nadamw_99999_resume_floor1pct/summary.json) | validation_plateau | 191921 | 38400.008 | 4.9696% | 8.6121% | 4.9832% |
| [nadamw_original99999](nadamw_original99999/summary.json) | max_steps | 99999 | 20012.951 | 4.9832% | 8.4668% | 4.9832% |
| [adamw_cosine500k](adamw_cosine500k/summary.json) | max_training_seconds | 515821 | 101780.046 | 4.7190% | 8.3009% | 4.7167% |
| [adamw_inverse_sqrt](adamw_inverse_sqrt/summary.json) | max_training_seconds | 508029 | 101780.041 | 6.8595% | 11.5507% | 6.9543% |
| [adamw_cosine99999_floor1pct](adamw_cosine99999_floor1pct/summary.json) | max_training_seconds | 489260 | 101780.112 | 5.5002% | 9.4606% | 5.1277% |
| [adamw_500k_resume_floor1pct](adamw_500k_resume_floor1pct/summary.json) | validation_plateau | 595679 | 117600.104 | 5.2315% | 8.9707% | 4.7167% |
| [adamw_99999_resume_floor1pct](adamw_99999_resume_floor1pct/summary.json) | validation_plateau | 256217 | 50400.035 | 5.3648% | 9.3766% | 5.3919% |
| [adamw_original99999](adamw_original99999/summary.json) | max_steps | 99999 | 19673.255 | 5.4731% | 9.2905% | 5.4731% |
| [nadamw_legacy_cosine_continuation](nadamw_legacy_cosine_continuation/summary.json) | test_target_reached | 275554 | 55200.139 | 4.5610% | 7.9531% | 4.5610% |
| [adamw_legacy_cosine_user_stopped](adamw_legacy_cosine_user_stopped/summary.json) | stopped_by_user | 400130 | 79200.072 | 14.7373% | 21.8361% | 5.3332% |
| [nesterov_linear_clip1](nesterov_linear_clip1/summary.json) | max_training_seconds | 512355 | 101780.073 | 7.9297% | 13.0162% | 7.9072% |
| [heavy_ball_linear_continuation](heavy_ball_linear_continuation/summary.json) | stopped_by_user | 441634 | 86400.168 | 8.5168% | 13.7689% | 8.5168% |
| [adamw_hold498703](adamw_hold498703/summary.json) | validation_plateau | 584593 | 115200.136 | 4.7348% | 8.3117% | 4.7167% |
| [nadamw_seed1234_interrupted](nadamw_seed1234_interrupted/summary.json) | interrupted | 35731 | 7200.053 | 9.5735% | 14.7767% | 9.5735% |
| [nesterov_original_failed](nesterov_original_failed/summary.json) | failed | — | — | 无完整评估 | 无完整评估 | 无完整评估 |
