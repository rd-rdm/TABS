# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import torch
import torch.distributed as dist

from megatron.core.distributed.param_and_grad_buffer import (
    dist_all_gather_func,
    dist_reduce_scatter_func,
)
from megatron.core.optimizer.muon import apply_muon_update, compute_muon_update_and_lr
from megatron.core.optimizer.muon_layer_wise import (
    _compute_muon_layer_wise_layout,
    _get_muon_layer_wise_owner_map,
)
from tests.test_tools.dist_test import DistributedTest


def _accelerator_device():
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu", torch.npu.current_device())
    return torch.device("cuda", torch.cuda.current_device())


class TestMuonLayerWiseDP(DistributedTest):
    world_size = 4

    def test_reduce_scatter_owner_step_all_gather_and_checkpoint_continuity(self):
        device = _accelerator_device()
        dp_size = dist.get_world_size()
        dp_rank = dist.get_rank()
        params = [
            torch.nn.Parameter(torch.zeros(6, 4, device=device)),
            torch.nn.Parameter(torch.zeros(5, 4, device=device)),
            torch.nn.Parameter(torch.zeros(4, 4, device=device)),
            torch.nn.Parameter(torch.zeros(3, 4, device=device)),
        ]
        layout = _compute_muon_layer_wise_layout(
            params,
            bucket_size=None,
            data_parallel_world_size=dp_size,
            pad_for_high_nccl_busbw=False,
        )
        owners = _get_muon_layer_wise_owner_map(layout)
        assert len(layout.bucket_indices) == 1
        bucket_start, bucket_end = layout.bucket_indices[0]
        assert bucket_start == 0
        shard_size = (bucket_end - bucket_start) // dp_size

        full_param_buffer = torch.zeros(bucket_end, dtype=torch.float32, device=device)
        reference_params = {}
        reference_momenta = {}
        owner_momenta = {}
        for param_idx, param in enumerate(params):
            start, end, _ = layout.param_index_map[param]
            initial = torch.linspace(
                -0.5 + param_idx,
                0.5 + param_idx,
                param.numel(),
                dtype=torch.float32,
                device=device,
            ).view_as(param)
            full_param_buffer[start:end].copy_(initial.reshape(-1))
            reference_params[param] = initial.clone()
            reference_momenta[param] = torch.zeros_like(initial)

        for step in range(2):
            full_grad_buffer = torch.zeros_like(full_param_buffer)
            reference_updates = {}
            reference_lrs = {}
            for param_idx, param in enumerate(params):
                start, end, _ = layout.param_index_map[param]
                grad = (
                    torch.arange(1, param.numel() + 1, device=device, dtype=torch.float32)
                    .view_as(param)
                    .mul_(0.1 + step)
                    .add_(param_idx)
                )
                full_grad_buffer[start:end].copy_(grad.reshape(-1) / dp_size)
                update, adjusted_lr = compute_muon_update_and_lr(
                    grad,
                    reference_momenta[param],
                    param,
                    momentum=0.95,
                    nesterov=True,
                    ns_steps=5,
                    ns_fused_qkv=True,
                    tp_mode="blockwise",
                    lr=1.0e-3,
                )
                reference_updates[param] = update
                reference_lrs[param] = adjusted_lr

            local_grad_shard = torch.empty(
                shard_size, dtype=torch.float32, device=device
            )
            dist_reduce_scatter_func(
                local_grad_shard,
                full_grad_buffer,
                op=dist.ReduceOp.SUM,
                group=dist.group.WORLD,
            )
            local_param_shard = full_param_buffer[
                dp_rank * shard_size : (dp_rank + 1) * shard_size
            ].clone()

            for param in params:
                if owners[param] != dp_rank:
                    continue
                start, end, _ = layout.param_index_map[param]
                local_start = start - dp_rank * shard_size
                local_end = end - dp_rank * shard_size
                assert local_end - local_start == param.numel()
                grad = local_grad_shard[local_start:local_end].view_as(param)
                momentum = owner_momenta.setdefault(param, torch.zeros_like(grad))
                update, adjusted_lr = compute_muon_update_and_lr(
                    grad,
                    momentum,
                    param,
                    momentum=0.95,
                    nesterov=True,
                    ns_steps=5,
                    ns_fused_qkv=True,
                    tp_mode="blockwise",
                    lr=1.0e-3,
                )
                torch.testing.assert_close(update, reference_updates[param], rtol=0, atol=0)
                assert adjusted_lr == reference_lrs[param]
                apply_muon_update(
                    local_param_shard[local_start:local_end],
                    update.reshape(-1),
                    lr=1.0e-3,
                    weight_decay=0.1,
                    adjusted_lr=adjusted_lr,
                )

            for param in params:
                apply_muon_update(
                    reference_params[param],
                    reference_updates[param],
                    lr=1.0e-3,
                    weight_decay=0.1,
                    adjusted_lr=reference_lrs[param],
                )

            dist_all_gather_func(
                full_param_buffer,
                local_param_shard,
                group=dist.group.WORLD,
            )
            for param in params:
                start, end, _ = layout.param_index_map[param]
                torch.testing.assert_close(
                    full_param_buffer[start:end].view_as(param),
                    reference_params[param],
                    rtol=0,
                    atol=0,
                )

            if step == 0:
                # Model-space fully-sharded checkpoints persist this complete
                # owner-local momentum. Recreate it to exercise restart
                # continuity before the second step.
                owner_momenta = {
                    param: momentum.clone()
                    for param, momentum in owner_momenta.items()
                }
