"""Historical pre-evaluation state averaging for DDP runs."""

from __future__ import annotations

import torch
import torch.distributed as dist


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


@torch.no_grad()
def average_model_state(model: torch.nn.Module) -> None:
    if not dist.is_available() or not dist.is_initialized():
        return
    world_size = dist.get_world_size()
    module = unwrap_model(model)
    for value in module.state_dict().values():
        if not torch.is_tensor(value):
            continue
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        if value.is_floating_point() or value.is_complex():
            value.div_(world_size)
        else:
            value.div_(world_size, rounding_mode="floor")
