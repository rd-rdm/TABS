# 四算法 seed 42 对比：更新 AdamW 非零学习率续训分支

图表发布于2026-09-23，实验记录截至2026-09-22。该图与用户指定的本地最新四算法对比图一致。

![四算法对比](seed42_comparison.png)

[SVG](seed42_comparison.svg) · [绘图数据与结果摘要](seed42_comparison_results.json)

| 曲线 | 实际分支 | 完整测试评估点 | 最后 Test WER |
| --- | --- | ---: | ---: |
| NadamW | [500k＋1%峰值下限续训](../../nadamw_500k_resume_floor1pct/summary.json) | 48 | 4.5361% |
| AdamW | [498703步恢复并保持原非零学习率](../../adamw_hold498703/summary.json) | 48 | 4.7348% |
| Nesterov | [线性衰减 row11＋clip1](../../nesterov_linear_clip1/summary.json) | 43 | 7.9297% |
| Heavy Ball | [原线性衰减续训](../../heavy_ball_linear_continuation/summary.json) | 37 | 8.5168% |

只替换 AdamW；另外三算法的所有曲线数据与此前图一致。AdamW 在父运行第498703步恢复，之后固定保持实际学习率 `3.5261731702440425e-08`，不是先降为零再升至1%峰值的续训分支。父数据只保留至该恢复点，再接本次7个完整评估点。

横轴为累计纯训练小时，WER 为百分数；JSON中的WER为比例。虚线是相应算法的续训边界。全部点均为真实完整筛选后 test-clean 评估；无平滑，不补造评估，不重复加父段时间。各算法观测终点和配置不同，不能据此作五种子统计排名。

图表元数据中的 `sources` 指向同一公开结果包的CSV和摘要，未包含私有集群或本地日志路径。原1%峰值版本保留在 [历史对比图](../../historical_figures/500k_resume_1pct.png)，原分支数据也未删除。

AdamW [局部放大图](../../adamw_hold498703/continuation_zoom.png) 的横轴改用恢复后的新增纯训练小时，纵轴放大。其最佳验证检查点为547775步，Test WER为4.7167%；最终584593步的Test WER为4.7348%，两者分开报告。
