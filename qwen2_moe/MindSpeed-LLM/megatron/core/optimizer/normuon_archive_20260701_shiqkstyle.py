from typing import Iterable, MutableMapping, Optional

import torch


@torch.no_grad()
def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int) -> torch.Tensor:
    """Newton-Schulz zeropower from the archived Muon prototype."""
    if g.ndim < 2:
        raise ValueError(f"NorMuon expects at least 2D updates. Got shape {tuple(g.shape)}.")

    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.bfloat16()
    transposed = g.size(-2) > g.size(-1)
    if transposed:
        x = x.mT

    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        quintic = b * gram + c * gram @ gram
        x = a * x + quintic @ x

    if transposed:
        x = x.mT
    return x


def get_or_create_fp32_momentum_buffer(
    state: MutableMapping[str, torch.Tensor], reference: torch.Tensor
) -> torch.Tensor:
    momentum_buffer = state.get("momentum_buffer")
    if momentum_buffer is None:
        momentum_buffer = torch.zeros_like(
            reference,
            dtype=torch.float32,
            memory_format=torch.contiguous_format,
        )
    else:
        if momentum_buffer.shape != reference.shape:
            raise ValueError(
                "NorMuon momentum buffer shape mismatch: "
                f"expected {tuple(reference.shape)}, got {tuple(momentum_buffer.shape)}."
            )
        if momentum_buffer.dtype != torch.float32 or momentum_buffer.device != reference.device:
            momentum_buffer = momentum_buffer.to(
                device=reference.device,
                dtype=torch.float32,
            )
        if not momentum_buffer.is_contiguous():
            momentum_buffer = momentum_buffer.contiguous()

    state["momentum_buffer"] = momentum_buffer
    return momentum_buffer


def get_or_create_fp32_second_momentum_buffer(
    state: MutableMapping[str, torch.Tensor], reference: torch.Tensor
) -> torch.Tensor:
    if reference.ndim != 2:
        raise ValueError(f"NorMuon only supports 2D params. Got shape {tuple(reference.shape)}.")

    expected_shape = (int(reference.shape[0]), 1)
    second_momentum_buffer = state.get("second_momentum_buffer")
    if second_momentum_buffer is None:
        second_momentum_buffer = torch.zeros(
            expected_shape,
            device=reference.device,
            dtype=torch.float32,
        )
    else:
        if tuple(second_momentum_buffer.shape) != expected_shape:
            raise ValueError(
                "NorMuon second momentum buffer shape mismatch: "
                f"expected {expected_shape}, got {tuple(second_momentum_buffer.shape)}."
            )
        if (
            second_momentum_buffer.dtype != torch.float32
            or second_momentum_buffer.device != reference.device
        ):
            second_momentum_buffer = second_momentum_buffer.to(
                device=reference.device,
                dtype=torch.float32,
            )
        if not second_momentum_buffer.is_contiguous():
            second_momentum_buffer = second_momentum_buffer.contiguous()

    state["second_momentum_buffer"] = second_momentum_buffer
    return second_momentum_buffer


@torch.no_grad()
def normuon_update(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    second_momentum_buffer: torch.Tensor,
    *,
    beta: float = 0.95,
    beta2: float = 0.95,
    ns_steps: int = 5,
    nesterov: bool = True,
    eps: float = 1e-10,
) -> torch.Tensor:
    """NorMuon update ported from shiqk's Muon/NorMuon implementation."""
    grad_fp32 = grad if grad.dtype == torch.float32 else grad.float()

    momentum_buffer.lerp_(grad_fp32, 1.0 - beta)
    update = grad_fp32.lerp(momentum_buffer, beta) if nesterov else momentum_buffer
    original_shape = tuple(update.shape)
    if update.ndim == 4:
        update = update.view(len(update), -1)
    if update.ndim != 2:
        raise ValueError(f"NorMuon only supports 2D updates. Got shape {original_shape}.")

    update = zeropower_via_newtonschulz5(update, ns_steps)

    update_norm = update.norm(dim=(-2, -1), keepdim=True)
    row_mean_square = torch.mean(update * update, dim=-1, keepdim=True).float()
    second_momentum_buffer.lerp_(row_mean_square, 1.0 - beta2)

    step_size = 1.0 / second_momentum_buffer.sqrt().add(eps)
    update.mul_(step_size)
    normalized_norm = update.norm(dim=(-2, -1), keepdim=True)
    update.mul_(update_norm / normalized_norm.add(eps))

    update *= max(1.0, grad_fp32.size(-2) / grad_fp32.size(-1)) ** 0.5
    return update.reshape(original_shape)


@torch.no_grad()
def compute_normuon_update_and_lr(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    momentum: float,
    nesterov: bool,
    ns_steps: int,
    lr: float,
    beta2: float = 0.95,
    eps: float = 1e-10,
    zeropower_mode: str = "ns",
    ns_compute_dtype: str = "bf16",
    ns_fused_qkv: bool = True,
    tp_mode: str = "blockwise",
    use_global_tp_shape: bool = False,
    param_state: MutableMapping[str, torch.Tensor],
    dump_ns_input_dir: str = "",
    dump_ns_input_steps=None,
) -> tuple[torch.Tensor, float]:
    del (
        zeropower_mode,
        ns_compute_dtype,
        ns_fused_qkv,
        tp_mode,
        use_global_tp_shape,
        dump_ns_input_dir,
        dump_ns_input_steps,
    )
    second_momentum_buffer = get_or_create_fp32_second_momentum_buffer(
        param_state,
        metadata_param,
    )
    update = normuon_update(
        grad,
        momentum_buffer,
        second_momentum_buffer,
        beta=momentum,
        beta2=beta2,
        ns_steps=ns_steps,
        nesterov=nesterov,
        eps=eps,
    )
    return update, lr


class NormMuon(torch.optim.Optimizer):
    """NorMuon implemented from the archived Muon prototype style."""

    state_keys = ["momentum_buffer", "second_momentum_buffer"]

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        beta2: float = 0.95,
        eps: float = 1e-10,
        use_global_tp_shape: bool = False,
        zeropower_mode: str = "ns",
        ns_compute_dtype: str = "bf16",
        ns_fused_qkv: bool = True,
        tp_mode: str = "blockwise",
        dump_ns_input_dir: str = "",
        dump_ns_input_steps=None,
    ):
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if ns_steps < 0:
            raise ValueError(f"Invalid ns_steps value: {ns_steps}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"Invalid beta2 value: {beta2}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps value: {eps}")

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            beta2=beta2,
            eps=eps,
            use_global_tp_shape=use_global_tp_shape,
            zeropower_mode=zeropower_mode,
            ns_compute_dtype=ns_compute_dtype,
            ns_fused_qkv=ns_fused_qkv,
            tp_mode=tp_mode,
            dump_ns_input_dir=dump_ns_input_dir,
            dump_ns_input_steps=dump_ns_input_steps,
        )
        super().__init__(params, defaults)

        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"NorMuon only supports 2D params. Got shape {tuple(p.shape)}."
                    )

    @torch.no_grad()
    def step(self, closure: Optional[callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue

                state = self.state[p]
                update, adjusted_lr = compute_normuon_update_and_lr(
                    grad,
                    get_or_create_fp32_momentum_buffer(state, p),
                    p,
                    momentum=group["momentum"],
                    nesterov=group["nesterov"],
                    ns_steps=group["ns_steps"],
                    beta2=group["beta2"],
                    eps=group["eps"],
                    zeropower_mode=group.get("zeropower_mode", "ns"),
                    ns_compute_dtype=group.get("ns_compute_dtype", "bf16"),
                    ns_fused_qkv=group.get("ns_fused_qkv", True),
                    tp_mode=group.get("tp_mode", "blockwise"),
                    lr=lr,
                    use_global_tp_shape=group.get("use_global_tp_shape", False),
                    param_state=state,
                    dump_ns_input_dir=group.get("dump_ns_input_dir", ""),
                    dump_ns_input_steps=group.get("dump_ns_input_steps", None),
                )
                if weight_decay != 0.0:
                    p.mul_(1 - lr * weight_decay)
                p.add_(update.reshape_as(p), alpha=-adjusted_lr)

        return loss


NorMuon = NormMuon
