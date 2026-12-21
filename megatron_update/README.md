# Megatron Muon ZeRO Integration

<!-- Author : Da Chang -->

> 作者：Da Chang

This repository is an integrated workspace for Muon ZeRO experiments across
Megatron-LM, MindSpeed, and MindSpeed-LLM.

本文档合并了仓库入口说明和 Muon ZeRO 技术说明，记录 muon_zero_v2 owner routing 与
muon_zero_v3 owner-aligned layout 的设计、配置、诊断字段和验收结果。

## Contents

| Path | Purpose |
|---|---|
| `Megatron-LM/` | Megatron-LM reference checkout. |
| `MindSpeed/` | MindSpeed runtime and optimizer integration changes. |
| `MindSpeed-LLM/` | MindSpeed-LLM training and the optimized Megatron runtime used on NPU. |
| `scripts/` | Launch and training scripts for Muon ZeRO comparisons. |
| `figures/` | Result figures and source metrics embedded in this README; PNG is used for web rendering and SVG is kept as source. |

## Muon ZeRO Overview

- muon_zero_v2 保留当前 element-wise ZeRO buffer/layout，只消除 DP 维度的重复 Muon 计算；不引入 layer-wise layout，也不增加 TP distributed Newton-Schulz。
- muon_zero_v3 保留 muon_zero_v2 的 NVIDIA stable-LPT DP owner 选择，把 Muon 数据运输从 element-wise P2P routing 改为 parameter-aligned DDP ReduceScatter/AllGather。
- 两个阶段都要求 `--optimizer muon --use-distributed-optimizer --muon-zeropower-mode ns --muon-ns-steps 5`。
- muon_zero_v2 使用 `--muon-owner-route`，muon_zero_v3 使用 `--use-layer-wise-distributed-optimizer`；两个开关互斥。

## muon_zero_v2: Muon Element-Wise ZeRO Owner Routing

muon_zero_v2 保留当前 element-wise ZeRO buffer/layout，只消除 DP 维度的重复 Muon 计算；这里没有引入 layer-wise layout，也没有增加 TP distributed Newton-Schulz。

### 接口映射

| muon_zero_v2 职责 | MindSpeed-LLM 现有接口 | NVIDIA 金标准接口/语义 | muon_zero_v2 决策 |
|---|---|---|---|
| Muon optimizer 构造 | `get_megatron_optimizer`、`_get_megatron_optimizer_based_on_param_groups` | optimizer factory + emerging optimizer registry | 保留现有构造入口，只增加默认关闭的 `muon_owner_route` 配置 |
| DP element-wise layout | `DistributedOptimizer.gbuf_ranges`、`model_param_gbuf_map`、`Range` | `DistributedOptimizer` byte-level layout | 直接复用，不修改 bucket 或 DDP ReduceScatter 布局 |
| 完整矩阵 Muon step | `compute_muon_update_and_lr` | `TensorParallelMuon.orthogonalize` | 直接复用现有实现，保留 momentum、Nesterov、split-QKV、LR scaling |
| TP blockwise | `muon._apply_muon_zeropower_with_tp` 的 local 路径 | `TensorParallelMuon(tp_mode="blockwise")` | 保持原语义；每个 TP-local shard 只在相同 DP owner index 上执行一次 |
| TP duplicated | `_get_muon_tp_info` + TP `all_gather` + local slice | `newton_schulz_tp(..., tp_mode="duplicated")` | 保持原 TP AllGather/重复计算语义，不再额外乘 DP 重复因子 |
| owner assignment | 当前代码缺失 | `LayerWiseDistributedOptimizer` bucket 内 stable greedy LPT | 移植相同的 size-LPT 规则为内部 helper，不新增 public planner 类 |
| muon_zero_v2 transport | 当前 full-gradient/full-momentum DP AllGather | NVIDIA 无对应中间方案 | 使用 grouped/batched DP P2P：所有 gradient shards 一次 launch 到各 compute owner，所有 update shards 一次 launch 返回 ZeRO owners |
| owner-local state | 当前 element-wise momentum shards | LayerWise owner 持有完整 momentum | 训练态仅 compute owner 持有完整 TP-local FP32 momentum |
| checkpoint | `state_dict`、DP-zero parameter state、torch-dist sharded state | owner state 带可识别布局/版本 | 增加 `muon_owner_route_extra_state.version=1`；保存时临时转换为兼容旧格式的 element-wise momentum shards，恢复后首次 step 重建当前 owner state |
| 参数身份 | DDP `param_to_name` 输入 | layout 使用稳定参数顺序和 metadata | buffer 保留 `param_to_name`，plan digest 覆盖名字、shape、offset、TP metadata 和 owner |
| profiler/counter | Megatron timers + `record_function` | shape/模式诊断 | 增加 baseline AllGather、owner routing、orthogonalization timers，并分别记录 invocation 和 NS inner iteration |

参考代码只读来源：

- `NVIDIA-Megatron-LM/megatron/core/optimizer/layer_wise_optimizer.py`
- `NVIDIA-Megatron-LM/megatron/core/optimizer/param_layout.py`
- `NVIDIA-Megatron-LM/megatron/core/optimizer/emerging_optimizers.py`
- `Emerging-Optimizers/emerging_optimizers/orthogonalized_optimizers/muon_utils.py`

### 数据与状态流

每个现有 DDP bucket 内，Muon 参数按 NVIDIA stable greedy LPT 分配 DP compute owner。同一个全局逻辑参数的 TP shards 由相同参数身份、global shape 和排序得到相同 DP owner index；初始化时 plan digest 分别在 DP group 和既有 TP group 内校验，不一致立即报错。

每 step 按同一全局参数顺序执行：

1. 每个 ZeRO shard owner 准备自己持有的 FP32 gradient slice；所有参数合并到一次 `batch_isend_irecv`，只有各自 compute owner 分配完整矩阵。
2. 第一次 step 或 checkpoint 恢复后的第一次 step，把旧 element-wise momentum shards 一次性迁移到 compute owner。
3. compute owner 调用现有 `compute_muon_update_and_lr`。TP=1/blockwise 只由一个 DP owner执行；duplicated 模式下，相同 DP owner index 的 TP ranks 进入原 TP AllGather 路径。
4. compute owner 按原 ZeRO parameter offsets 准备 orthogonalized update slices，再用一次 grouped P2P 发回所有 shard owners。
5. shard owners 在自己的 FP32 master parameter shard 上应用 weight decay、LR 和 update；之后仍复用标准 parameter AllGather。

训练 step 中不再做 full-momentum DP AllGather，也不会在非 owner rank 保留完整 momentum。checkpoint 保存的 momentum tensor key 保持原含义，因此旧 checkpoint 可由 ownerroute 加载，新的 ownerroute checkpoint 也可由旧 element-wise 模式读取；新增 extra-state 只负责版本和 plan 识别。

### muon_zero_v2 配置

muon_zero_v2 唯一新增入口：

```text
--muon-owner-route
```

它要求同时设置：

```text
--optimizer muon
--use-distributed-optimizer
--muon-zeropower-mode ns
--muon-ns-steps 5
```

默认不启用，因此现有 Muon、AdamW、普通 DistributedOptimizer、`tpblock/tpdup` 的调用和行为不变。

TP=1 split-QKV 主实验在 muon_zero_v1 的完整命令上追加/确认：

```bash
--optimizer muon \
--use-distributed-optimizer \
--muon-owner-route \
--no-muon-ns-fused-qkv \
--muon-zeropower-mode ns \
--muon-ns-steps 5 \
--muon-tp-mode blockwise \
--muon-log-shape-stats
```

实验名固定为：

```text
muon_splitqkv_tpna_zero_ownerroute
```

TP 兼容性命令只改变 TP size 和现有 TP mode：

```text
muon_splitqkv_tpblock_zero_ownerroute_tp2  -> --tensor-model-parallel-size 2 --muon-tp-mode blockwise
muon_splitqkv_tpdup_zero_ownerroute_tp2    -> --tensor-model-parallel-size 2 --muon-tp-mode duplicated
```

### muon_zero_v2 诊断字段

开启 `--muon-log-shape-stats` 后，第一个 optimizer step 会按 rank 打印：

```text
orthogonalization_invocations_per_logical_matrix
ns_inner_iterations_per_invocation = 5
total_ns_inner_iterations_per_logical_matrix
gradient_bytes / gradient_messages
update_bytes / update_messages
momentum_init_bytes / momentum_init_messages
full_gradient_allgather_calls / full_gradient_allgather_bytes
full_momentum_allgather_calls / full_momentum_allgather_bytes
```

前三项保存在日志的 `per_logical_matrix` 字典中，另打印跨本 rank 所有 logical matrix 的 invocation/inner-iteration 总数，避免把总数误写成单矩阵计数。

`muon_ns:<logical-tag>:shape=<rows>x<cols>:...` profiler range 直接包围实际 NS 调用，用于按 logical shape 汇总实测延迟；split-QKV 分别产生 Q/K/V range。最后四个 `full_*` 字段只由未启用 ownerroute 的 baseline 路径产生。

owner plan 在初始化时由每个 DP group 的 rank 0 打印每个 owner 的参数数、逻辑矩阵数、numel、估算 NS cost 和最大单参数 cost。Profiler/timer 名称为：

```text
muon-full-gradient-all-gather
muon-full-momentum-all-gather
muon-orthogonalization
muon-ownerroute-gradient
muon-ownerroute-update
```

其中前两个 timer 只应出现在未启用 ownerroute 的 baseline 路径。

### muon_zero_v2 验证

用户后续已明确授权在 108/123 节点运行，因此已执行：

```bash
pytest -q tests/ut/optimizer/test_muon_owner_route.py
pytest -q tests/ut/optimizer/test_muon_owner_route_distributed.py
```

纯单测 18/18 通过；4-NPU HCCL 下 DP owner routing、TP=2 blockwise、TP=2 duplicated、split-QKV 与 batched P2P 数值测试通过。108/123 两节点、DP=16、TP=1 的 8-step 对照中，muon_zero_v1 与 muon_zero_v2 的 loss/grad norm 逐 step 一致；排除前两轮后，muon_zero_v2 的 `optimizer-inner-step` 中位数为 33.845 ms，muon_zero_v1 为 243.56 ms，端到端中位数分别为 193.6 ms 和 411.9 ms。

四节点 DP=32 正式验收随后在 109/111/115/119 上完成：TP=1、12B tokens、seq=4096、MBS=4、GBS=512、WSD、split-QKV、Muon lr=1e-3。5723 step 全部完成，各节点退出码均为 0，无 NaN/跳步。三个稳态窗口的 step 中位数分别为 2673.2/2673.0/2672.8 ms，`optimizer-inner-step` 分别为 24.04/23.98/23.81 ms；相对冻结 muon_zero_v1 的稳态中位数，端到端加速 1.065x，optimizer-inner 加速 8.139x。tail loss 中位数为 2.851269，muon_zero_v1 为 2.851452；framework/external HBM 峰值分别为 39738/45875 MB，与 muon_zero_v1 基本持平。正式报告位于 `muon_zero/experiments/muon_zero_acceptance_20260731T200658/formal_acceptance_report.md`。

## muon_zero_v3: NVIDIA-Style Owner-Aligned Muon ZeRO

muon_zero_v3 保留 muon_zero_v2 的 NVIDIA stable-LPT DP owner 选择，只把 Muon 数据运输从 element-wise P2P routing 改为 parameter-aligned DDP ReduceScatter/AllGather。完整 TP-local Muon 参数永远不会跨 DP optimizer shard；owner 直接持有完整 FP32 master parameter、gradient 和 momentum。非 Muon 参数继续使用普通 element-wise `DistributedOptimizer`/AdamW。

### NVIDIA 金标准适配表

| 语义 | NVIDIA 参考 | MindSpeed-LLM 适配 |
|---|---|---|
| layout metadata | `optimizer/param_layout.py` | 移植必要的 `PerBufferParamLayout`、64-element param alignment 和 bucket divisor，保留 NVIDIA 版权/来源说明 |
| owner-aligned planner | `LayerWiseDistributedOptimizer._compute_per_buffer_param_layout` | 原样保持反向传播 chunk、0.9 padding floor、stable size-LPT、最低 rank tie-break、shared embedding 隔离和等长 DP shards |
| DDP buffer grouping | `BufferKey.is_managed_by_layer_wise_optimizer` | 当前分支没有 optimizer-driven `FullParamLayout` API，因此在 DDP key 中增加 `is_muon_layer_wise`，同 dtype 的 Muon/Adam 分配到不同 buffer |
| layout 接入 | optimizer 预计算 full layout 后交给 DDP | `_ParamAndGradBuffer` 只在 muon_zero_v3 开关下消费预计算 layout；普通 buffer 和现有 DistribMuon 路径保持不变 |
| optimizer wrapper | NVIDIA `LayerWiseDistributedOptimizer` chained wrapper | 当前分支已由 `MuonDistributedOptimizer` 承担 TP blockwise/duplicated、split-QKV 和 mixed-optimizer 逻辑，因此 factory 以 adapter 方式把 owner-aligned buffer 交给它，而 Adam wrapper 只接收 byte-level buffer |
| gradient transport | 标准 DDP ReduceScatter | 直接复用 `_ParamAndGradBucketGroup.start_grad_sync`，没有 muon_zero_v2 gradient P2P |
| parameter transport | 标准 parameter-buffer AllGather | 直接复用 DDP `start_param_sync`/overlap hook，没有 muon_zero_v2 update P2P |
| owner state | 完整 parameter/momentum 只在 owner | base `DistributedOptimizer` 在 owner shard 上产生 `[0, param.numel())` 的完整 main param；Muon momentum 复用现有 FP32 state |
| checkpoint | model-space sharded optimizer state | 复用 base torch_dist save/load/reshard，增加 versioned `muon_layer_wise_extra_state` 和 plan digest 校验 |

参考只读代码：

- `NVIDIA-Megatron-LM/megatron/core/optimizer/layer_wise_optimizer.py`
- `NVIDIA-Megatron-LM/megatron/core/optimizer/param_layout.py`
- `NVIDIA-Megatron-LM/megatron/core/optimizer/__init__.py`
- `NVIDIA-Megatron-LM/megatron/core/optimizer/emerging_optimizers.py`

### 不变量与失败检查

- muon_zero_v2 和 muon_zero_v3 调用同一个 `_compute_muon_layer_wise_layout` 生成 owner map，保证 `ownerroute -> layerwise` 只改变 transport/layout。
- 每个 bucket 大小可被 DP world size 整除，每个 param start 为 64-element aligned，`(start, end)` 必须完整落在一个 owner shard 内。
- 同一逻辑参数的所有 TP coordinate 在 TP group 中校验 plan digest；TP group、`partition_dim`、local/global shape 不一致立即失败。
- owner 的实际 optimizer range 必须严格等于 `[0, param.numel())`，非 owner 不得出现 optimizer mapping。
- muon_zero_v3 路径先于 muon_zero_v2 dispatch，且不调用 `_route_shard_to_owner` 或 `_route_full_from_owner`。
- `--muon-owner-route` 和 `--use-layer-wise-distributed-optimizer` 互斥；muon_zero_v3 只允许 `--optimizer muon --use-distributed-optimizer --muon-zeropower-mode ns --muon-ns-steps 5`。
- 当前版本没有增加 TP `distributed` NS；只复用现有 `blockwise/duplicated`，没有扩展到后续 distributed-NS 设计。

### muon_zero_v3 启动

训练脚本和两节点 launcher 均在要求目录：

```text
scripts/train_muon_zero.sh
scripts/launch_2nodes_muon_zero.sh
```

复现需要两台已配置 CANN/NNAL ATB 的 Linux NPU 服务器，准备 C4 索引数据和
Qwen3-0.6B tokenizer，并确保 SSH 非交互会话也已加载 Ascend 运行库。
环境包 `megatron_update/py310.tar.gz` 随仓库一起获取。
脚本直接解压到每节点本地 `/tmp/py310`，运行 `conda-unpack` 后复用。
Python 导入检查与训练均使用包内的解释器。

两节点需可免密 SSH，并通过相同绝对路径读取工程、环境包、数据和 tokenizer。
从服务器上的工程目录启动：

```bash
MUON_ZERO_NODES="node1 node2" MASTER_ADDR=node1 \
DATA_PREFIX=/path/to/c4-train/c4-train \
TOKENIZER_PATH=/path/to/qwen3-06B-base \
bash scripts/launch_2nodes_muon_zero.sh
```

`ENV_TAR` 可覆盖压缩包位置，`ENV_DIR` 可覆盖节点本地解压目录；更换包时使用新的
`ENV_DIR`。每节点默认 8 卡，可用 `NPUS_PER_NODE` 覆盖；需要指定通信网卡时设置
`HCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME`。NPU 训练入口为
`MindSpeed-LLM/pretrain_gpt.py`，Muon 优化器使用同目录下的 `MindSpeed-LLM/megatron/`。

muon_zero_v3 在 muon_zero_v1 命令上增加：

```text
--use-layer-wise-distributed-optimizer
```

launcher 的 `MUON_ZERO_CASES="muon_zero_v1 muon_zero_v2 muon_zero_v3"` 可运行严格同配置消融；`TP`、`TP_MODE`、`OVERLAP_GRAD`、`OVERLAP_PARAM` 可独立设置。Megatron 本身要求 parameter overlap 只能在 gradient overlap 已开启时使用，脚本会提前拒绝无效组合。

### muon_zero_v3 两节点预验收

108/123 节点各 8 张 Ascend 910，模型 Qwen3-0.6B，split-QKV，BF16 DDP grad，FP32 master/state，5 轮 BF16 NS。DP=16、TP=1、8-step、前两轮 warmup 排除后的结果：

| 模式 | optimizer-inner-step max 中位数 | 端到端 step 中位数 | 相对 muon_zero_v1 |
|---|---:|---:|---:|
| muon_zero_v1 elementwise ZeRO | 243.56 ms | 411.90 ms | 1.00x |
| muon_zero_v2 batched ownerroute | 33.845 ms | 193.60 ms | optimizer 7.20x；端到端 2.13x |
| muon_zero_v3 owner-aligned | 20.205 ms | 168.45 ms | optimizer 12.05x；端到端 2.45x |

muon_zero_v3 相对 muon_zero_v2 的 optimizer/端到端中位数再下降 40.3%/13.0%。三组均无 NaN/Inf；muon_zero_v1 与 muon_zero_v2 loss 完全相同，muon_zero_v3 因 BF16 ReduceScatter 的 buffer 顺序改变，loss/grad norm 出现约 `1e-5` 到 `1e-4` 的归约舍入差。

额外通过项：

- 纯 layout/config 单测和 muon_zero_v2 单测合计 18/18。
- 4-NPU HCCL：muon_zero_v3 RS -> owner update -> AG，以及 checkpoint 后下一 step 连续性。
- TP=2 blockwise 与 duplicated 两节点短测；两个 TP coordinate 的 owner digest 一致。
- overlap 全关、只开 grad、grad+param 三个有效组合。
- 6.2 GB torch_dist mixed Muon+Adam checkpoint 在 iteration 2 保存，恢复后继续完成 iteration 3/4。

### muon_zero_v3 四节点 DP=32 正式验收

109/111/115/119 上的 12B-token 正式任务已完成，配置与冻结 muon_zero_v1 相同：TP=1、seq=4096、MBS=4、GBS=512、WSD、split-QKV、Muon lr=1e-3。5723 step 全部完成，各节点退出码均为 0，无 NaN/跳步。三个稳态窗口的 step 中位数为 2666.0/2665.5/2665.2 ms，`optimizer-inner-step` 为 10.16/10.24/10.18 ms。相对 muon_zero_v1，端到端加速 1.068x，optimizer-inner 加速 19.129x；相对 muon_zero_v2，optimizer-inner 再加速 2.350x。

tail loss 中位数为 2.851303，muon_zero_v1 为 2.851452，绝对差 0.000149；framework HBM 峰值为 40418 MB，相对 muon_zero_v1 增加 682 MB，主要对应完整参数 DP-shard 对齐产生的 BF16 padding，但仍比 Muon no-ZeRO 少约 5998 MB。

## 结果图与指标汇总

下列图表由 `figures/plot_metrics.csv` 和 `figures/plot_metrics.json` 汇总生成，覆盖 AdamW no-ZeRO、Adam ZeRO、Muon element-wise ZeRO、muon_zero_v2 ownerroute 和 muon_zero_v3 owner-aligned 五组 12B-token 任务。

| 训练曲线 | 结果图 |
|---|---|
| train loss vs. time | ![Train loss vs time](figures/01_train_loss_vs_time.png) |
| train loss vs. step | ![Train loss vs step](figures/02_train_loss_vs_step.png) |

| 性能与显存 | 结果图 |
|---|---|
| steady step time / optimizer-inner-step | ![Time comparison](figures/03_time_comparison.png) |
| framework / external HBM peak | ![Memory comparison](figures/04_memory_comparison.png) |

| 模式 | tail loss 中位数 | steady step | optimizer-inner | TFLOPS | framework HBM 峰值 | external HBM 峰值 |
|---|---:|---:|---:|---:|---:|---:|
| AdamW no-ZeRO | 2.956949 | 2706.2 ms | 17.14 ms | 120.7 | 46416 MB | 53084 MB |
| Adam ZeRO | 2.953026 | 2647.8 ms | 1.95 ms | 123.4 | 39808 MB | - |
| Muon element-wise ZeRO | 2.851452 | 2846.9 ms | 194.93 ms | 114.8 | 39737 MB | 45875 MB |
| muon_zero_v2 ownerroute | 2.851269 | 2673.0 ms | 23.95 ms | 122.2 | 39738 MB | 45875 MB |
| muon_zero_v3 owner-aligned | 2.851303 | 2665.5 ms | 10.19 ms | 122.6 | 40418 MB | 46531 MB |

## Repository Policy

Large local datasets, checkpoints, model weights, logs, and cache files are not
tracked in this repository. They should be regenerated or provided separately.

The integrated source tree preserves the upstream license files in each
component directory:

- `Megatron-LM/LICENSE`
- `MindSpeed/LICENSE`
- `MindSpeed-LLM/LICENSE`

## TODO

后续工作按收益和工程风险分层推进，优先保证当前 muon_zero_v2/v3 路径稳定可复现，再扩展到更激进的通信和计算融合。

- `muon_zero_v4`: 设计 TP distributed Newton-Schulz，使一个 TP-local 逻辑矩阵的正交化计算可以继续在 TP group 内分摊，而不是仅复用当前 blockwise/duplicated 路径。
- `muon_zero_v4`: 将 owner-aligned layout 与 distributed NS 的矩阵分块规则统一，保证 DP owner、TP shard、Q/K/V split 和 checkpoint state 使用同一份可校验 plan digest。
- `muon_zero_v4`: 探索 optimizer step 与 parameter AllGather 的 overlap，把 owner-local Muon update、ZeRO shard 写回和下一轮参数同步尽量流水化。
- `muon_zero_v4`: 增加自动 fallback 策略，当某些 shape、TP mode 或通信拓扑不适合 distributed NS 时，自动退回 muon_zero_v3 owner-aligned 路径。
- checkpoint: 完善 owner-aligned 与未来 distributed-NS state 的 torch_dist save/load/reshard 覆盖，特别是 DP/TP world size 改变后的恢复一致性。
- mixed optimizer: 扩展 Muon+AdamW 混合参数组的测试矩阵，覆盖 MoE expert、shared embedding、LoRA/QLoRA 和低精度 optimizer state。
- autotune: 增加 owner assignment cost model，把 NS cost、P2P/RS/AG 通信代价、padding 和 HBM 峰值纳入自动选择。
- diagnostics: 将 `muon-log-shape-stats` 输出结构化为 JSONL 或 rank 汇总文件，便于自动生成性能图和回归对比。
- validation: 增加更长 token 预算、更多 TP/PP/EP 组合、开启 overlap 的正式验收，并记录 loss 差异的可接受阈值。
- packaging: 整理最小复现实验脚本和依赖说明，区分必须上传的源码、可复现配置、外部数据集和 checkpoint。
