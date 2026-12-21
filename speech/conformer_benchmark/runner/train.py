"""Core training step shared by smoke, preflight and formal runs."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..model.ctc import historical_ctc_loss
from ..optim.factory import OptimizerBundle
from ..runtime.device import DeviceRuntime
from ..runtime.distributed import distributed_normalized_loss


@dataclass(frozen=True)
class TrainingStepResult:
    loss: float
    global_loss_sum: float
    global_target_tokens: int
    learning_rate: float
    gradient_norm_before_clip: float | None = None
    learning_rate_used: float | None = None


def train_step(
    *,
    model: torch.nn.Module,
    batch: dict[str, tuple[torch.Tensor, torch.Tensor]],
    optimizer_bundle: OptimizerBundle,
    runtime: DeviceRuntime,
    scaler=None,
    gradient_clip_norm: float | None = None,
    blank_id: int = 0,
) -> TrainingStepResult:
    model.train()
    optimizer = optimizer_bundle.optimizer
    learning_rate_used = float(optimizer.param_groups[0]["lr"])
    optimizer.zero_grad(set_to_none=True)
    gradient_norm = None
    inputs, input_paddings = batch["inputs"]
    targets, target_paddings = batch["targets"]
    inputs = inputs.to(runtime.device, non_blocking=True)
    input_paddings = input_paddings.to(runtime.device, non_blocking=True)
    targets = targets.to(runtime.device, non_blocking=True)
    target_paddings = target_paddings.to(runtime.device, non_blocking=True)
    with runtime.autocast():
        logits, logit_paddings = model(inputs, input_paddings)
    ctc = historical_ctc_loss(
        targets,
        target_paddings,
        logits.float(),
        logit_paddings,
        blank_id=blank_id,
    )
    loss, global_sum, global_denominator = distributed_normalized_loss(
        ctc.summed, ctc.n_valid_examples
    )
    if scaler is None:
        loss.backward()
        if gradient_clip_norm is not None:
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), gradient_clip_norm, error_if_nonfinite=True, foreach=False
            )
        optimizer.step()
    else:
        scaler.scale(loss).backward()
        if gradient_clip_norm is not None:
            scaler.unscale_(optimizer)
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), gradient_clip_norm, error_if_nonfinite=True, foreach=False
            )
        scaler.step(optimizer)
        scaler.update()
    optimizer_bundle.scheduler.step()
    return TrainingStepResult(
        loss=float((global_sum / global_denominator).item()),
        global_loss_sum=float(global_sum.item()),
        global_target_tokens=int(global_denominator.item()),
        learning_rate=float(optimizer.param_groups[0]["lr"]),
        gradient_norm_before_clip=None if gradient_norm is None else float(gradient_norm.item()),
        learning_rate_used=learning_rate_used,
    )
