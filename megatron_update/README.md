# Megatron Muon ZeRO Integration

<!-- Author : Da Chang -->

> Author: Da Chang

This repository is an integrated workspace for Muon ZeRO experiments across Megatron-LM, MindSpeed, and MindSpeed-LLM.

This document consolidates the repository entry guide and the technical design for Muon ZeRO, covering the architecture, configuration, diagnostics, and acceptance results of `muon_zero_v2` (owner routing) and `muon_zero_v3` (owner-aligned layout).

## Contents

| Path | Purpose |
| --- | --- |
| `Megatron-LM/` | Megatron-LM reference checkout. |
| `MindSpeed/` | MindSpeed runtime and optimizer integration changes. |
| `MindSpeed-LLM/` | MindSpeed-LLM training and the optimized Megatron runtime used on NPU. |
| `scripts/` | Launch and training scripts for Muon ZeRO comparisons. |
| `figures/` | Result figures and source metrics embedded in this README; PNG is used for web rendering and SVG is kept as source. |

## Muon ZeRO Overview

- `muon_zero_v2` keeps the existing element-wise ZeRO buffer/layout and eliminates redundant Muon computation across DP ranks; it does not introduce a layer-wise layout or TP-distributed Newton-Schulz.
- `muon_zero_v3` retains `muon_zero_v2`'s NVIDIA stable-LPT DP owner assignment while replacing element-wise P2P routing with parameter-aligned DDP ReduceScatter/AllGather.
- Both stages require `--optimizer muon --use-distributed-optimizer --muon-zeropower-mode ns --muon-ns-steps 5`.
- `muon_zero_v2` is enabled via `--muon-owner-route`, and `muon_zero_v3` via `--use-layer-wise-distributed-optimizer`; the two flags are mutually exclusive.

## `muon_zero_v2`: Muon Element-Wise ZeRO Owner Routing

`muon_zero_v2` preserves the existing element-wise ZeRO buffer/layout and removes redundant Muon computation along the DP dimension without introducing a layer-wise layout or TP-distributed Newton-Schulz.

### Interface Mapping

| `muon_zero_v2` Responsibility | Existing MindSpeed-LLM Interface | NVIDIA Reference Interface / Semantics | `muon_zero_v2` Decision |
| --- | --- | --- | --- |
| Muon optimizer construction | `get_megatron_optimizer`, `_get_megatron_optimizer_based_on_param_groups` | Optimizer factory + emerging optimizer registry | Keep existing entry point; add off-by-default `muon_owner_route` option |
| DP element-wise layout | `DistributedOptimizer.gbuf_ranges`, `model_param_gbuf_map`, `Range` | `DistributedOptimizer` byte-level layout | Reuse directly without changing bucket or DDP ReduceScatter layout |
| Full-matrix Muon step | `compute_muon_update_and_lr` | `TensorParallelMuon.orthogonalize` | Reuse existing implementation (momentum, Nesterov, split-QKV, LR scaling) |
| TP blockwise | Local path of `muon._apply_muon_zeropower_with_tp` | `TensorParallelMuon(tp_mode="blockwise")` | Preserve semantics; each TP-local shard executes once on its DP owner index |
| TP duplicated | `_get_muon_tp_info` + TP `all_gather` + local slice | `newton_schulz_tp(..., tp_mode="duplicated")` | Keep TP AllGather / duplicated semantics without multiplying by DP redundancy |
| Owner assignment | Missing in current code | Stable greedy LPT within `LayerWiseDistributedOptimizer` bucket | Port the same size-LPT rule as an internal helper (no new public planner class) |
| `muon_zero_v2` transport | Full-gradient / full-momentum DP AllGather | No intermediate equivalent in NVIDIA | Grouped/batched DP P2P: one launch sends gradient shards to compute owners; one launch returns update shards to ZeRO owners |
| Owner-local state | Element-wise momentum shards | LayerWise owner holds full momentum | In training state, only the compute owner holds full TP-local FP32 momentum |
| Checkpoint | `state_dict`, DP-zero param state, torch-dist sharded state | Owner state carries layout/version metadata | Add `muon_owner_route_extra_state.version=1`; convert temporarily on save to legacy-compatible element-wise shards, and rebuild owner state on the first step after resume |
| Parameter identity | DDP `param_to_name` input | Layout relies on stable parameter order and metadata | Keep `param_to_name` in buffer; plan digest covers name, shape, offset, TP metadata, and owner |
| Profiler / counters | Megatron timers + `record_function` | Shape/mode diagnostics | Add baseline AllGather, owner routing, and orthogonalization timers, tracking invocations and NS inner iterations separately |

Read-only reference sources:
- `NVIDIA-Megatron-LM/megatron/core/optimizer/layer_wise_optimizer.py`
- `NVIDIA-Megatron-LM/megatron/core/optimizer/param_layout.py`
- `NVIDIA-Megatron-LM/megatron/core/optimizer/emerging_optimizers.py`
- `Emerging-Optimizers/emerging_optimizers/orthogonalized_optimizers/muon_utils.py`

### Data and State Flow

Inside each existing DDP bucket, Muon parameters are assigned a DP compute owner using NVIDIA's stable greedy LPT rule. TP shards belonging to the same global logical parameter derive the same DP owner index from shared parameter identity, global shape, and ordering; at initialization, plan digests are verified across both the DP group and existing TP group (failing immediately on mismatch).

Each step executes in identical global parameter order:
1. Each ZeRO shard owner prepares its FP32 gradient slice; all parameters are batched into a single `batch_isend_irecv`, with only compute owners allocating full matrices.
2. On the first step (or first step after checkpoint resumption), legacy element-wise momentum shards are migrated once to compute owners.
3. Compute owners call `compute_muon_update_and_lr`. Under TP=1 / blockwise, a single DP owner executes; under duplicated mode, matching DP owner indices across TP ranks take the existing TP AllGather path.
4. Compute owners slice orthogonalized updates according to original ZeRO parameter offsets and return them in a single grouped P2P launch.
5. Shard owners apply weight decay, LR, and updates to their FP32 master parameter shards, reusing standard parameter AllGather thereafter.

Full-momentum DP AllGather is eliminated during training, and non-owner ranks never hold full momentum. Because checkpoint tensor keys retain their original meaning, legacy checkpoints load in owner-route mode and vice versa; `extra_state` tracks only version and plan identity.

### `muon_zero_v2` Configuration

The sole added flag is:

```text
--muon-owner-route
```

It requires:

```text
--optimizer muon
--use-distributed-optimizer
--muon-zeropower-mode ns
--muon-ns-steps 5
```

Off by default, leaving existing Muon, AdamW, standard `DistributedOptimizer`, and `tpblock`/`tpdup` behavior unchanged.

For the main TP=1 split-QKV experiment, add/confirm the following flags on top of `muon_zero_v1`:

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

Fixed experiment name:

```text
muon_splitqkv_tpna_zero_ownerroute
```

TP compatibility variants change only TP size and TP mode:

```text
muon_splitqkv_tpblock_zero_ownerroute_tp2  -> --tensor-model-parallel-size 2 --muon-tp-mode blockwise
muon_splitqkv_tpdup_zero_ownerroute_tp2    -> --tensor-model-parallel-size 2 --muon-tp-mode duplicated
```

### `muon_zero_v2` Diagnostics

With `--muon-log-shape-stats` enabled, the first optimizer step logs per rank:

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

The first three entries appear inside `per_logical_matrix`, alongside rank-wide totals to avoid confusing aggregate counts with per-matrix counts.

`muon_ns:<logical-tag>:shape=<rows>x<cols>:...` profiler ranges directly wrap NS invocations (producing separate Q/K/V ranges under split-QKV). The last four `full_*` fields appear only on the baseline path without owner routing.

At initialization, rank 0 of each DP group prints parameter count, logical matrix count, numel, estimated NS cost, and max single-parameter cost per owner. Profiler/timer names:

```text
muon-full-gradient-all-gather
muon-full-momentum-all-gather
muon-orthogonalization
muon-ownerroute-gradient
muon-ownerroute-update
```

The first two timers appear only on the baseline path without owner routing.

### `muon_zero_v2` Validation

Unit and distributed tests run on nodes 108/123:

```bash
pytest -q tests/ut/optimizer/test_muon_owner_route.py
pytest -q tests/ut/optimizer/test_muon_owner_route_distributed.py
```

All 18/18 pure unit tests passed, along with 4-NPU HCCL numerical tests covering DP owner routing, TP=2 blockwise, TP=2 duplicated, split-QKV, and batched P2P. In a 2-node (108/123) DP=16, TP=1, 8-step comparison, `muon_zero_v1` and `muon_zero_v2` produced identical step-by-step loss and grad norm; excluding the first two warmup steps, median `optimizer-inner-step` dropped from `243.56 ms` to `33.845 ms`, and median end-to-end step dropped from `411.9 ms` to `193.6 ms`.

Formal 4-node DP=32 acceptance ran on nodes 109/111/115/119: TP=1, 12B tokens, seq=4096, MBS=4, GBS=512, WSD, split-QKV, Muon `lr=1e-3`. All 5,723 steps finished cleanly (exit code 0 on every node, zero NaN/skipped steps). Across three steady-state windows, median step times were `2673.2 / 2673.0 / 2672.8 ms` and `optimizer-inner-step` medians were `24.04 / 23.98 / 23.81 ms`—a **1.065×** end-to-end speedup and **8.139×** optimizer-inner speedup over frozen `muon_zero_v1`. Median tail loss was `2.851269` (vs. `2.851452` for `muon_zero_v1`), and framework/external HBM peaks were `39738 / 45875 MB` (virtually identical to `muon_zero_v1`). Formal report path: `muon_zero/experiments/muon_zero_acceptance_20260731T200658/formal_acceptance_report.md`.

## `muon_zero_v3`: NVIDIA-Style Owner-Aligned Muon ZeRO

`muon_zero_v3` keeps `muon_zero_v2`'s NVIDIA stable-LPT DP owner assignment while replacing element-wise P2P routing with parameter-aligned DDP ReduceScatter/AllGather. Complete TP-local Muon parameters are never split across DP optimizer shards; owners directly hold the full FP32 master parameter, gradient, and momentum. Non-Muon parameters continue using standard element-wise `DistributedOptimizer`/AdamW.

### NVIDIA Reference Adaptation Table

| Semantics | NVIDIA Reference | MindSpeed-LLM Adaptation |
| --- | --- | --- |
| Layout metadata | `optimizer/param_layout.py` | Port required `PerBufferParamLayout`, 64-element param alignment, and bucket divisor while preserving NVIDIA license headers |
| Owner-aligned planner | `LayerWiseDistributedOptimizer._compute_per_buffer_param_layout` | Preserve backward chunks, 0.9 padding floor, stable size-LPT, lowest-rank tie-breaking, shared embedding isolation, and equal-length DP shards |
| DDP buffer grouping | `BufferKey.is_managed_by_layer_wise_optimizer` | Add `is_muon_layer_wise` to the DDP buffer key so Muon and Adam parameters of the same dtype use separate buffers |
| Layout injection | Optimizer precomputes full layout for DDP | `_ParamAndGradBuffer` consumes precomputed layout only when `muon_zero_v3` is enabled; standard buffers remain unchanged |
| Optimizer wrapper | Chained `LayerWiseDistributedOptimizer` wrapper | Factory adapts the owner-aligned buffer to `MuonDistributedOptimizer` (preserving TP blockwise/duplicated, split-QKV, and mixed-optimizer logic), while Adam receives byte-level buffers |
| Gradient transport | Standard DDP ReduceScatter | Reuse `_ParamAndGradBucketGroup.start_grad_sync` directly (no `muon_zero_v2` gradient P2P) |
| Parameter transport | Standard parameter-buffer AllGather | Reuse DDP `start_param_sync`/overlap hook directly (no `muon_zero_v2` update P2P) |
| Owner state | Full parameter/momentum on owner only | Base `DistributedOptimizer` creates full `[0, param.numel())` main param on owner shard; Muon reuses existing FP32 momentum state |
| Checkpoint | Model-space sharded optimizer state | Reuse base `torch_dist` save/load/reshard with versioned `muon_layer_wise_extra_state` and plan digest validation |

Read-only reference sources:
- `NVIDIA-Megatron-LM/megatron/core/optimizer/layer_wise_optimizer.py`
- `NVIDIA-Megatron-LM/megatron/core/optimizer/param_layout.py`
- `NVIDIA-Megatron-LM/megatron/core/optimizer/__init__.py`
- `NVIDIA-Megatron-LM/megatron/core/optimizer/emerging_optimizers.py`

### Invariants and Failure Checks

- `muon_zero_v2` and `muon_zero_v3` share the same `_compute_muon_layer_wise_layout` owner-map generator so `ownerroute -> layerwise` changes only transport and layout.
- Every bucket size is divisible by DP world size, every parameter start is 64-element aligned, and every `(start, end)` falls strictly inside one owner shard.
- All TP coordinates of a logical parameter verify identical plan digests across the TP group; mismatches in TP group, `partition_dim`, or local/global shape fail immediately.
- Owner optimizer ranges must strictly equal `[0, param.numel())`, and non-owners must have no optimizer mapping.
- `muon_zero_v3` dispatches before `muon_zero_v2` and never calls `_route_shard_to_owner` or `_route_full_from_owner`.
- `--muon-owner-route` and `--use-layer-wise-distributed-optimizer` are mutually exclusive; `muon_zero_v3` requires `--optimizer muon --use-distributed-optimizer --muon-zeropower-mode ns --muon-ns-steps 5`.
- TP `distributed` NS is not implemented in this version (reuses existing `blockwise`/`duplicated` only).

### Launching `muon_zero_v3`

Training and 2-node launcher scripts:

```text
scripts/train_muon_zero.sh
scripts/launch_2nodes_muon_zero.sh
```

Reproduction requires two Linux NPU servers configured with CANN/NNAL ATB, C4 indexed data, and the Qwen3-0.6B tokenizer, with Ascend runtime libraries loaded in non-interactive SSH sessions as well. The environment archive `megatron_update/py310.tar.gz` (not bundled in this GitHub repository due to file size limits; obtain separately) is extracted to `/tmp/py310` on each node, unpacked with `conda-unpack`, and reused thereafter.

Both nodes must allow passwordless SSH and see the project, environment archive, data, and tokenizer at identical absolute paths. Launch from the project directory:

```bash
MUON_ZERO_NODES="node1 node2" MASTER_ADDR=node1 \
DATA_PREFIX=/path/to/c4-train/c4-train \
TOKENIZER_PATH=/path/to/qwen3-06B-base \
bash scripts/launch_2nodes_muon_zero.sh
```

Override archive/extract locations with `ENV_TAR` and `ENV_DIR` (use a fresh `ENV_DIR` when replacing the archive). Default is 8 NPUs/node (`NPUS_PER_NODE`); specify NICs with `HCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME`. Training invokes `MindSpeed-LLM/pretrain_gpt.py` using `MindSpeed-LLM/megatron/`.

`muon_zero_v3` adds the following flag on top of `muon_zero_v1`:

```text
--use-layer-wise-distributed-optimizer
```

Set `MUON_ZERO_CASES="muon_zero_v1 muon_zero_v2 muon_zero_v3"` for matched-config ablations; `TP`, `TP_MODE`, `OVERLAP_GRAD`, and `OVERLAP_PARAM` are independently configurable (Megatron requires gradient overlap whenever parameter overlap is enabled).

### `muon_zero_v3` 2-Node Pre-Acceptance

Nodes 108/123 (8× Ascend 910 each), Qwen3-0.6B, split-QKV, BF16 DDP grad, FP32 master/state, 5-step BF16 NS. DP=16, TP=1, 8 steps (first 2 warmup steps excluded):

| Mode | Median `optimizer-inner-step` max | Median End-to-End Step | Speedup vs. `muon_zero_v1` |
| --- | ---: | ---: | --- |
| `muon_zero_v1` elementwise ZeRO | 243.56 ms | 411.90 ms | 1.00× |
| `muon_zero_v2` batched ownerroute | 33.845 ms | 193.60 ms | optimizer 7.20×; end-to-end 2.13× |
| `muon_zero_v3` owner-aligned | 20.205 ms | 168.45 ms | optimizer 12.05×; end-to-end 2.45× |

`muon_zero_v3` further reduces optimizer / end-to-end medians by **40.3% / 13.0%** relative to `muon_zero_v2`. All three modes had zero NaN/Inf. `muon_zero_v1` and `muon_zero_v2` matched loss exactly, while `muon_zero_v3` showed `~1e-5` to `1e-4` reduction rounding differences due to altered BF16 ReduceScatter buffer order.

Additional checks passed:
- 18/18 pure layout/config and `muon_zero_v2` unit tests.
- 4-NPU HCCL: `muon_zero_v3` RS → owner update → AG, plus post-checkpoint step continuity.
- 2-node short runs for TP=2 blockwise and duplicated (identical owner digests across TP coordinates).
- All three valid overlap modes (none, grad only, grad+param).
- 6.2 GB `torch_dist` mixed Muon+Adam checkpoint saved at iteration 2, resumed cleanly through iterations 3–4.

### `muon_zero_v3` 4-Node DP=32 Formal Acceptance

Formal 12B-token run on nodes 109/111/115/119 matching frozen `muon_zero_v1`: TP=1, seq=4096, MBS=4, GBS=512, WSD, split-QKV, Muon `lr=1e-3`. All 5,723 steps completed cleanly (exit code 0, zero NaN/skipped steps). Steady-state window medians: step time `2666.0 / 2665.5 / 2665.2 ms`, `optimizer-inner-step` `10.16 / 10.24 / 10.18 ms`—**1.068×** end-to-end speedup and **19.129×** optimizer-inner speedup over `muon_zero_v1` (**2.350×** faster optimizer-inner than `muon_zero_v2`).

Median tail loss was `2.851303` vs. `2.851452` for `muon_zero_v1` (absolute diff `0.000149`). Peak framework HBM was `40418 MB` (+682 MB over `muon_zero_v1` due to BF16 alignment padding for full-parameter DP shards, yet ~5,998 MB lower than Muon no-ZeRO).

## Result Figures and Metrics Summary

Figures below are generated from `figures/plot_metrics.csv` and `figures/plot_metrics.json`, covering five 12B-token runs: AdamW no-ZeRO, Adam ZeRO, Muon element-wise ZeRO, `muon_zero_v2` ownerroute, and `muon_zero_v3` owner-aligned.

| Training Curves | Figure |
| --- | --- |
| train loss vs. time | ![Train loss vs time](figures/01_train_loss_vs_time.png) |
| train loss vs. step | ![Train loss vs step](figures/02_train_loss_vs_step.png) |

| Performance & Memory | Figure |
| --- | --- |
| steady step time / optimizer-inner-step | ![Time comparison](figures/03_time_comparison.png) |
| framework / external HBM peak | ![Memory comparison](figures/04_memory_comparison.png) |

| Mode | Median Tail Loss | Steady Step | Optimizer Inner | TFLOPS | Framework HBM Peak | External HBM Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AdamW no-ZeRO | 2.956949 | 2706.2 ms | 17.14 ms | 120.7 | 46416 MB | 53084 MB |
| Adam ZeRO | 2.953026 | 2647.8 ms | 1.95 ms | 123.4 | 39808 MB | - |
| Muon element-wise ZeRO | 2.851452 | 2846.9 ms | 194.93 ms | 114.8 | 39737 MB | 45875 MB |
| `muon_zero_v2` ownerroute | 2.851269 | 2673.0 ms | 23.95 ms | 122.2 | 39738 MB | 45875 MB |
| `muon_zero_v3` owner-aligned | 2.851303 | 2665.5 ms | 10.19 ms | 122.6 | 40418 MB | 46531 MB |

## Repository Policy

Large local datasets, checkpoints, model weights, logs, and cache files are not tracked in this repository. They should be regenerated or provided separately.

The integrated source tree preserves the upstream license files in each component directory:
- `Megatron-LM/LICENSE`
- `MindSpeed/LICENSE`
- `MindSpeed-LLM/LICENSE`

## TODO

Planned follow-up work prioritized by payoff and engineering risk:
- `muon_zero_v4`: Design TP-distributed Newton-Schulz to shard orthogonalization of a TP-local logical matrix across the TP group instead of only reusing `blockwise`/`duplicated`.
- `muon_zero_v4`: Unify owner-aligned layout and distributed-NS tiling rules under a single verifiable plan digest across DP owner, TP shard, Q/K/V split, and checkpoint state.
- `muon_zero_v4`: Explore overlapping optimizer steps with parameter AllGather to pipeline owner-local Muon updates, ZeRO shard write-backs, and next-step parameter sync.
- `muon_zero_v4`: Add automatic fallback to `muon_zero_v3` when shapes, TP modes, or topologies are unsuitable for distributed NS.
- Checkpoint: Expand `torch_dist` save/load/reshard test coverage for owner-aligned and future distributed-NS states, especially across changed DP/TP world sizes.
- Mixed optimizer: Expand Muon+AdamW test matrices to MoE experts, shared embeddings, LoRA/QLoRA, and low-precision optimizer states.
- Autotune: Add an owner-assignment cost model incorporating NS cost, P2P/RS/AG communication, padding, and HBM peak.
- Diagnostics: Export `muon-log-shape-stats` as structured JSONL or per-rank summary files for automated plotting and regression checks.
- Validation: Add longer token budgets, additional TP/PP/EP combinations, and formal overlap acceptance runs with explicit loss-tolerance thresholds.
- Packaging: Consolidate minimal reproduction scripts and dependency docs separating required source, configs, external datasets, and checkpoints.
