#!/usr/bin/env python3
"""Hybrid Muon/AdamW optimizer with custom-FSDP shard support."""

import math
import os

import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newton_schulz5(gradient, steps=5, eps=1.0e-7):
    """Approximate the nearest semi-orthogonal matrix with quintic NS steps."""
    if gradient.ndim != 2:
        raise ValueError(
            f"Muon requires a matrix gradient, got shape={tuple(gradient.shape)}"
        )

    compute_dtype = torch.float32 if gradient.device.type == "cpu" else torch.bfloat16
    x = gradient.to(dtype=compute_dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.transpose(0, 1)
    x = x / (x.norm() + eps)

    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = x @ x.transpose(0, 1)
        correction = b * gram + c * (gram @ gram)
        x = a * x + correction @ x

    if transposed:
        x = x.transpose(0, 1)
    return x.to(dtype=gradient.dtype)


class HybridMuonAdamW(Optimizer):
    """Muon for matrices and AdamW for the remaining parameter shards.

    Custom FSDP stores one flattened interval of each original parameter on a
    DP rank. Muon is not valid on that 1D interval alone. For marked sharded
    matrices, this optimizer reconstructs the full momentum update across the
    DP group, applies Newton-Schulz to the original matrix, and writes only the
    owning interval back to the local parameter shard.
    """

    def __init__(
        self,
        params,
        lr=1.0e-5,
        weight_decay=0.01,
        momentum=0.95,
        muon_process_group=None,
        **_ignored,
    ):
        muon_lr_mult = float(os.environ.get("MUON_LR_MULT", "200"))
        muon_scope = os.environ.get("MUON_SCOPE", "all").lower()
        adam_beta1 = float(os.environ.get("MUON_ADAM_BETA1", "0.9"))
        adam_beta2 = float(os.environ.get("MUON_ADAM_BETA2", "0.999"))
        adam_eps = float(os.environ.get("MUON_ADAM_EPS", "1e-8"))
        ns_steps = int(os.environ.get("MUON_NS_STEPS", "5"))
        nesterov = os.environ.get("MUON_NESTEROV", "1") == "1"
        muon_weight_decay = float(
            os.environ.get("MUON_WEIGHT_DECAY", str(weight_decay))
        )
        if not math.isfinite(muon_weight_decay) or muon_weight_decay < 0.0:
            raise ValueError(
                "MUON_WEIGHT_DECAY must be finite and nonnegative, "
                f"got {muon_weight_decay}"
            )
        if weight_decay == 0.0:
            if muon_weight_decay != 0.0:
                raise ValueError(
                    "MUON_WEIGHT_DECAY cannot be nonzero when the base "
                    "weight decay is zero"
                )
            muon_wd_ratio = 1.0
        else:
            muon_wd_ratio = muon_weight_decay / weight_decay

        source_groups = list(params)
        if source_groups and not isinstance(source_groups[0], dict):
            source_groups = [{"params": source_groups}]

        split_groups = []
        muon_numel = 0
        adam_numel = 0
        muon_local_numel = 0
        muon_tensors = 0
        adam_tensors = 0
        sharded_muon_tensors = 0
        for source_group in source_groups:
            for use_muon in (True, False):
                selected = [
                    parameter
                    for parameter in source_group["params"]
                    if bool(getattr(parameter, "_muon_eligible", False))
                    == use_muon
                ]
                if not selected:
                    continue
                group = dict(source_group)
                group["params"] = selected
                group["use_muon"] = use_muon
                group["muon_step"] = 0
                if use_muon:
                    group["lr_mult"] = group.get("lr_mult", 1.0) * muon_lr_mult
                    source_wd_mult = float(group.get("wd_mult", 1.0))
                    group["wd_mult"] = source_wd_mult * muon_wd_ratio
                    group["weight_decay"] = muon_weight_decay * source_wd_mult
                    for parameter in selected:
                        full_shape = getattr(parameter, "_muon_full_shape", None)
                        shard_range = getattr(parameter, "_muon_shard_range", None)
                        if (full_shape is None) != (shard_range is None):
                            raise ValueError(
                                "incomplete Muon FSDP shard metadata on parameter"
                            )
                        if full_shape is not None:
                            full_shape = tuple(int(value) for value in full_shape)
                            shard_range = tuple(int(value) for value in shard_range)
                            if len(full_shape) != 2:
                                raise ValueError(
                                    f"Muon full shape must be 2D, got {full_shape}"
                                )
                            full_numel = math.prod(full_shape)
                            start, end = shard_range
                            if not (0 <= start <= end <= full_numel):
                                raise ValueError(
                                    f"invalid Muon shard range {shard_range} for "
                                    f"shape {full_shape}"
                                )
                            if parameter.numel() != end - start:
                                raise ValueError(
                                    f"Muon shard has {parameter.numel()} values but "
                                    f"range {shard_range} has {end - start}"
                                )
                            muon_numel += full_numel
                            sharded_muon_tensors += 1
                        else:
                            if parameter.ndim != 2:
                                raise ValueError(
                                    "unsharded Muon parameter must be a matrix, "
                                    f"got {tuple(parameter.shape)}"
                                )
                            muon_numel += parameter.numel()
                        muon_local_numel += parameter.numel()
                    muon_tensors += len(selected)
                else:
                    adam_numel += sum(parameter.numel() for parameter in selected)
                    adam_tensors += len(selected)
                split_groups.append(group)

        if sharded_muon_tensors:
            if not torch.distributed.is_initialized():
                raise RuntimeError("FSDP Muon requires initialized torch.distributed")
            if sharded_muon_tensors != muon_tensors:
                raise RuntimeError("cannot mix sharded and unsharded Muon parameters")

        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "betas": (adam_beta1, adam_beta2),
            "eps": adam_eps,
            "ns_steps": ns_steps,
            "nesterov": nesterov,
            "muon_step": 0,
        }
        super().__init__(split_groups, defaults)
        self._muon_process_group = muon_process_group
        self._step_count = 0
        self._decay_audit_printed = False
        self._zero_decay_audit_printed = False

        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(
                "hybrid Muon optimizer audit: "
                f"muon={muon_numel:,}/{muon_tensors} tensors, "
                f"muon_local={muon_local_numel:,}, "
                f"fsdp_sharded={sharded_muon_tensors}, "
                f"adamw_local={adam_numel:,}/{adam_tensors} tensors, "
                f"muon_scope={muon_scope}, "
                f"muon_lr_mult={muon_lr_mult:g}, ns_steps={ns_steps}, "
                f"momentum={momentum:g}, nesterov={nesterov}, "
                f"base_weight_decay={weight_decay:g}, "
                f"muon_weight_decay={muon_weight_decay:g}, "
                f"muon_wd_ratio={muon_wd_ratio:g}",
                flush=True,
            )

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)

        def as_int(value):
            return int(value.item()) if isinstance(value, torch.Tensor) else int(value)

        group_step = max(
            (as_int(group.get("muon_step", 0)) for group in self.param_groups),
            default=0,
        )
        state_step = max(
            (as_int(state.get("step", 0)) for state in self.state.values()),
            default=0,
        )
        self._step_count = max(group_step, state_step)
        self._decay_audit_printed = False
        self._zero_decay_audit_printed = False

    def _print_decay_audit(self):
        has_nonzero_lr = any(float(group["lr"]) != 0.0 for group in self.param_groups)
        if has_nonzero_lr and self._decay_audit_printed:
            return
        if not has_nonzero_lr and self._zero_decay_audit_printed:
            return
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            self._decay_audit_printed = True
            self._zero_decay_audit_printed = True
            return

        def summarize(use_muon):
            values = {
                (
                    float(group["lr"]),
                    float(group["weight_decay"]),
                    float(group["lr"]) * float(group["weight_decay"]),
                    float(group.get("wd_mult", 1.0)),
                )
                for group in self.param_groups
                if bool(group.get("use_muon", False)) == use_muon
            }
            return "[" + ", ".join(
                f"(lr={lr:.9g}, wd={wd:.9g}, lr_x_wd={product:.9g}, "
                f"wd_mult={wd_mult:.9g})"
                for lr, wd, product, wd_mult in sorted(values)
            ) + "]"

        print(
            "hybrid Muon decay audit "
            f"({'nonzero_lr' if has_nonzero_lr else 'initial_zero_lr'}): "
            f"muon_groups={summarize(True)}, adamw_groups={summarize(False)}",
            flush=True,
        )
        if has_nonzero_lr:
            self._decay_audit_printed = True
        else:
            self._zero_decay_audit_printed = True

    def _full_muon_update(self, parameter, local_update):
        full_shape = tuple(parameter._muon_full_shape)
        start, end = parameter._muon_shard_range
        full_update = torch.zeros(
            math.prod(full_shape),
            dtype=local_update.dtype,
            device=local_update.device,
        )
        if end > start:
            full_update[start:end].copy_(local_update.reshape(-1))
        torch.distributed.all_reduce(
            full_update,
            op=torch.distributed.ReduceOp.SUM,
            group=self._muon_process_group,
        )
        return full_update.view(full_shape), (start, end)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._print_decay_audit()
        self._step_count += 1
        for group in self.param_groups:
            group["muon_step"] = self._step_count
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            use_muon = group.get("use_muon", False)
            for parameter in group["params"]:
                gradient = parameter.grad
                sharded_muon = use_muon and hasattr(parameter, "_muon_full_shape")
                if gradient is None:
                    if not sharded_muon:
                        continue
                    if parameter.numel() != 0:
                        raise RuntimeError(
                            "nonempty FSDP Muon shard is missing its gradient"
                        )
                    gradient = torch.zeros_like(parameter)
                if gradient.is_sparse:
                    raise RuntimeError("HybridMuonAdamW does not support sparse gradients")

                if weight_decay:
                    parameter.mul_(1.0 - lr * weight_decay)

                state = self.state[parameter]
                state["step"] = self._step_count
                if use_muon:
                    momentum_buffer = state.get("momentum_buffer")
                    if momentum_buffer is None:
                        momentum_buffer = state["momentum_buffer"] = torch.zeros_like(
                            parameter
                        )
                    momentum = group["momentum"]
                    momentum_buffer.lerp_(gradient, 1.0 - momentum)
                    update = (
                        gradient.lerp(momentum_buffer, momentum)
                        if group["nesterov"]
                        else momentum_buffer
                    )
                    if sharded_muon:
                        update, shard_range = self._full_muon_update(parameter, update)
                        full_shape = tuple(parameter._muon_full_shape)
                    else:
                        shard_range = None
                        full_shape = tuple(parameter.shape)
                    update = zeropower_via_newton_schulz5(
                        update, group["ns_steps"]
                    )
                    shape_scale = math.sqrt(
                        max(1.0, full_shape[0] / full_shape[1])
                    )
                    if shard_range is not None:
                        start, end = shard_range
                        update = update.reshape(-1)[start:end]
                    parameter.add_(update, alpha=-lr * shape_scale)
                    continue

                beta1, beta2 = group["betas"]
                exp_avg = state.get("exp_avg")
                exp_avg_sq = state.get("exp_avg_sq")
                if exp_avg is None:
                    exp_avg = state["exp_avg"] = torch.zeros_like(parameter)
                    exp_avg_sq = state["exp_avg_sq"] = torch.zeros_like(parameter)
                exp_avg.lerp_(gradient, 1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(
                    gradient, gradient, value=1.0 - beta2
                )
                bias_correction1 = 1.0 - beta1**self._step_count
                bias_correction2 = 1.0 - beta2**self._step_count
                denominator = exp_avg_sq.sqrt().div_(math.sqrt(bias_correction2))
                denominator.add_(group["eps"])
                parameter.addcdiv_(
                    exp_avg,
                    denominator,
                    value=-lr / bias_correction1,
                )
        return loss
