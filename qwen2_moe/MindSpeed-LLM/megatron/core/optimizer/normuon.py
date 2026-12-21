from typing import Iterable, MutableMapping, Optional

import torch


@torch.no_grad()
def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Muon-style Newton-Schulz zeropower from shiqk/normuon_reconstructed.py."""
    if g.ndim < 2:
        raise ValueError(f"NorMuon expects at least 2D updates. Got shape {tuple(g.shape)}.")

    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.bfloat16()
    transposed = g.size(-2) > g.size(-1)
    if transposed:
        x = x.mT

    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(int(steps)):
        gram = x @ x.mT
        quintic = b * gram + c * (gram @ gram)
        x = a * x + quintic @ x

    if transposed:
        x = x.mT
    return x


def _matrix_view(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 4:
        return x.view(x.size(0), -1)
    if x.ndim > 2:
        return x.reshape(x.size(0), -1)
    return x


def _norm_red_dim(x_mat: torch.Tensor) -> int:
    return -1 if x_mat.size(-2) >= x_mat.size(-1) else -2


def _second_moment_shape(x_mat: torch.Tensor) -> tuple[int, ...]:
    shape = list(x_mat.shape)
    if _norm_red_dim(x_mat) == -1:
        shape[-1] = 1
    else:
        shape[-2] = 1
    return tuple(int(dim) for dim in shape)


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
    state: MutableMapping[str, torch.Tensor], update_matrix: torch.Tensor
) -> torch.Tensor:
    if update_matrix.ndim != 2:
        raise ValueError(
            f"NorMuon second moment expects a 2D update matrix. Got {tuple(update_matrix.shape)}."
        )

    expected_shape = _second_moment_shape(update_matrix)
    second_momentum_buffer = state.get("second_momentum_buffer")
    if second_momentum_buffer is None:
        second_momentum_buffer = torch.zeros(
            expected_shape,
            device=update_matrix.device,
            dtype=torch.float32,
        )
    else:
        if tuple(second_momentum_buffer.shape) != expected_shape:
            second_momentum_buffer = torch.zeros(
                expected_shape,
                device=update_matrix.device,
                dtype=torch.float32,
            )
        elif (
            second_momentum_buffer.dtype != torch.float32
            or second_momentum_buffer.device != update_matrix.device
        ):
            second_momentum_buffer = second_momentum_buffer.to(
                device=update_matrix.device,
                dtype=torch.float32,
            )
        if not second_momentum_buffer.is_contiguous():
            second_momentum_buffer = second_momentum_buffer.contiguous()

    state["second_momentum_buffer"] = second_momentum_buffer
    return second_momentum_buffer


@torch.no_grad()
def apply_normuon_variance_reduction(
    update_matrix: torch.Tensor,
    second_momentum_buffer: torch.Tensor,
    *,
    beta2: float = 0.95,
    eps: float = 1e-10,
) -> torch.Tensor:
    red_dim = _norm_red_dim(update_matrix)
    v_mean = update_matrix.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = update_matrix.size(red_dim)

    update_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True).mul(red_dim_size)
    update_norm = update_norm_sq.sqrt()

    second_momentum_buffer.lerp_(v_mean.to(second_momentum_buffer.dtype), 1.0 - beta2)
    step_size = second_momentum_buffer.clamp_min(eps).rsqrt()

    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    normalized_norm = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (update_norm / normalized_norm.clamp_min(eps))
    return update_matrix.mul(final_scale.to(update_matrix.dtype))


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
    """Compute a NorMuon update using shiqk/normuon_reconstructed.py logic."""
    grad_fp32 = grad if grad.dtype == torch.float32 else grad.float()
    momentum_matrix = _matrix_view(momentum_buffer)
    grad_matrix = _matrix_view(grad_fp32)
    if grad_matrix.ndim != 2:
        raise ValueError(f"NorMuon only supports matrix-like grads. Got {tuple(grad.shape)}.")

    momentum_matrix.lerp_(grad_matrix, 1.0 - beta)
    update_matrix = grad_matrix.lerp(momentum_matrix, beta) if nesterov else momentum_matrix
    update_matrix = zeropower_via_newtonschulz5(update_matrix, steps=ns_steps)
    update_matrix = apply_normuon_variance_reduction(
        update_matrix,
        second_momentum_buffer,
        beta2=beta2,
        eps=eps,
    )
    update_matrix = update_matrix * (
        max(1.0, grad_matrix.size(-2) / grad_matrix.size(-1)) ** 0.5
    )
    return update_matrix.reshape_as(grad)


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
        metadata_param,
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
        _matrix_view(grad),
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
    """NorMuon optimizer adapted from shiqk/normuon_reconstructed.py."""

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
                if p.grad is None:
                    continue

                state = self.state[p]
                update, adjusted_lr = compute_normuon_update_and_lr(
                    p.grad,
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
                    p.mul_(1.0 - lr * weight_decay)
                p.add_(update.reshape_as(p), alpha=-adjusted_lr)

        return loss


NorMuon = NormMuon
