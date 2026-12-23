from typing import Iterable, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from .muon import adjust_lr_for_muon


POLAR_EXPRESS_COEFFICIENTS: Tuple[Tuple[float, float, float], ...] = (
    (8.28721201814563 / 1.05, -23.595886519098837 / (1.05**3), 17.300387312530933 / (1.05**5)),
    (4.107059111542203 / 1.05, -2.9478499167379106 / (1.05**3), 0.5448431082926601 / (1.05**5)),
    (3.9486908534822946 / 1.05, -2.908902115962949 / (1.05**3), 0.5518191394370137 / (1.05**5)),
    (3.3184196573706015 / 1.05, -2.488488024314874 / (1.05**3), 0.51004894012372 / (1.05**5)),
    (2.300652019954817 / 1.05, -1.6689039845747493 / (1.05**3), 0.4188073119525673 / (1.05**5)),
)

DEFAULT_MUONPL_C2 = 1e-7
MUONPL_REFRESH_STAGES = (1, 2)
MUONPL_SUFFIX_STAGES = (3, 4, 5)
MUONPL_OFFSTEP_SCHEDULES = {
    "345": (3, 4, 5),
    "135": (1, 3, 5),
}


def muonpl_lr_scaling_uses_global_tp_shape(refresh_now: bool) -> bool:
    """MuonPL LR scaling follows the matrix shape that enters the current path.

    Refresh rebuilds the logical full TP matrix before the shared left-factor
    Gram-NS path, so refresh steps must use the global TP shape. Off-steps stay
    on the TP-local logical block, so off-step scaling must remain local.
    """
    return bool(refresh_now)


def _canonicalize_matrix(matrix: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    if matrix.ndim != 2:
        raise ValueError(f"MuonPL expects 2D tensors, got ndim={matrix.ndim}")
    transposed = matrix.size(0) > matrix.size(1)
    if transposed:
        matrix = matrix.transpose(0, 1)
    return matrix, transposed


def _get_low_precision_compute_dtype(tensor: torch.Tensor) -> torch.dtype:
    if tensor.device.type == "cpu":
        return tensor.dtype
    if tensor.dtype in (torch.float16, torch.bfloat16):
        return tensor.dtype
    if tensor.device.type == "cuda":
        is_bf16_supported = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(is_bf16_supported) and not is_bf16_supported():
            return torch.float16
    return torch.bfloat16


def _normalize_offstep_schedule(
    offstep_schedule: Sequence[int] | str,
) -> Tuple[str, Tuple[int, int, int]]:
    if isinstance(offstep_schedule, str):
        normalized = offstep_schedule.strip()
    else:
        normalized = "".join(str(int(stage)) for stage in offstep_schedule)
    if normalized not in MUONPL_OFFSTEP_SCHEDULES:
        raise ValueError(
            "MuonPL off-step schedule must be one of: "
            f"{', '.join(sorted(MUONPL_OFFSTEP_SCHEDULES))}"
        )
    return normalized, MUONPL_OFFSTEP_SCHEDULES[normalized]


def _symmetrize(matrix: torch.Tensor) -> torch.Tensor:
    return 0.5 * (matrix + matrix.transpose(-2, -1))


def _batched_eye(batch_size: int, size: int, *, device, dtype) -> torch.Tensor:
    return torch.eye(size, device=device, dtype=dtype).expand(batch_size, -1, -1).clone()


def _all_reduce_if_needed(
    tensor: torch.Tensor, group: Optional[dist.ProcessGroup]
) -> torch.Tensor:
    if group is None:
        return tensor
    if not dist.is_available() or not dist.is_initialized():
        return tensor
    if dist.get_world_size(group=group) <= 1:
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
    return tensor


@torch.no_grad()
def _run_gram_ns_sequence_from_gram(
    gram: torch.Tensor,
    stage_indices: Sequence[int],
    *,
    coefficients: Sequence[Tuple[float, float, float]] = POLAR_EXPRESS_COEFFICIENTS,
    return_terminal_gram: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]] | torch.Tensor:
    stage_indices = tuple(int(stage) for stage in stage_indices)
    if not stage_indices:
        eye = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
        if return_terminal_gram:
            return eye, gram
        return eye

    gram = _symmetrize(gram.float())
    q = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
    current_gram = gram
    terminal_gram = gram

    for idx, stage in enumerate(stage_indices):
        a_t, b_t, c_t = coefficients[stage - 1]
        z_t = b_t * current_gram + c_t * (current_gram @ current_gram)
        q = a_t * q + q @ z_t
        if idx < len(stage_indices) - 1 or return_terminal_gram:
            rz_t = a_t * current_gram + current_gram @ z_t
            terminal_gram = _symmetrize(a_t * rz_t + z_t @ rz_t)
            if idx < len(stage_indices) - 1:
                current_gram = terminal_gram

    if return_terminal_gram:
        return q, terminal_gram
    return q


@torch.no_grad()
def _run_gram_ns_sequence_from_gram_batched(
    gram: torch.Tensor,
    stage_indices: Sequence[int],
    *,
    coefficients: Sequence[Tuple[float, float, float]] = POLAR_EXPRESS_COEFFICIENTS,
    return_terminal_gram: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]] | torch.Tensor:
    if gram.ndim != 3 or gram.size(-1) != gram.size(-2):
        raise ValueError(f"Expected batched square Gram matrices, got shape={tuple(gram.shape)}")

    stage_indices = tuple(int(stage) for stage in stage_indices)
    batch_size, size, _ = gram.shape
    if not stage_indices:
        eye = _batched_eye(batch_size, size, device=gram.device, dtype=gram.dtype)
        if return_terminal_gram:
            return eye, gram
        return eye

    gram = _symmetrize(gram.float())
    q = _batched_eye(batch_size, size, device=gram.device, dtype=gram.dtype)
    current_gram = gram
    terminal_gram = gram

    for idx, stage in enumerate(stage_indices):
        a_t, b_t, c_t = coefficients[stage - 1]
        z_t = b_t * current_gram + c_t * torch.bmm(current_gram, current_gram)
        q = a_t * q + torch.bmm(q, z_t)
        if idx < len(stage_indices) - 1 or return_terminal_gram:
            rz_t = a_t * current_gram + torch.bmm(current_gram, z_t)
            terminal_gram = _symmetrize(a_t * rz_t + torch.bmm(z_t, rz_t))
            if idx < len(stage_indices) - 1:
                current_gram = terminal_gram

    if return_terminal_gram:
        return q, terminal_gram
    return q


def muonpl_offstep_uses_deferred_apply(logical_shape: Sequence[int]) -> bool:
    if len(logical_shape) != 2:
        raise ValueError(f"Expected a 2D logical shape, got {tuple(logical_shape)}")
    rows, cols = (int(logical_shape[0]), int(logical_shape[1]))
    return rows <= cols


@torch.no_grad()
def gram_ns_stage(
    x: torch.Tensor,
    *,
    start: int,
    end: int,
    coefficients: Sequence[Tuple[float, float, float]] = POLAR_EXPRESS_COEFFICIENTS,
    tp_group: Optional[dist.ProcessGroup] = None,
    tp_sharded: bool = False,
    return_used_transpose: bool = False,
):
    x_hat = x.float()
    used_transpose = False

    if not tp_sharded and x_hat.size(0) > x_hat.size(1):
        x_hat = x_hat.transpose(0, 1)
        used_transpose = True

    gram = x_hat @ x_hat.transpose(0, 1)
    if tp_sharded:
        _all_reduce_if_needed(gram, tp_group)
    q = _run_gram_ns_sequence_from_gram(gram, tuple(range(start, end + 1)), coefficients=coefficients)
    if return_used_transpose:
        return q, used_transpose
    return q


@torch.no_grad()
def refresh_shared_left_factor_from_gram0(
    gram0: torch.Tensor,
    *,
    c2: float = DEFAULT_MUONPL_C2,
    coefficients: Sequence[Tuple[float, float, float]] = POLAR_EXPRESS_COEFFICIENTS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if gram0.ndim != 2 or gram0.size(0) != gram0.size(1):
        raise ValueError(f"Expected a square Gram matrix, got shape={tuple(gram0.shape)}")

    q_batch, rho_batch = refresh_shared_left_factor_from_gram0_batched(
        gram0.unsqueeze(0),
        c2=c2,
        coefficients=coefficients,
    )
    return q_batch[0], rho_batch[0]


@torch.no_grad()
def refresh_shared_left_factor_from_gram0_batched(
    gram0: torch.Tensor,
    *,
    c2: float = DEFAULT_MUONPL_C2,
    coefficients: Sequence[Tuple[float, float, float]] = POLAR_EXPRESS_COEFFICIENTS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if gram0.ndim != 3 or gram0.size(-1) != gram0.size(-2):
        raise ValueError(f"Expected batched square Gram matrices, got shape={tuple(gram0.shape)}")

    gram0 = _symmetrize(gram0.float())
    rho = gram0.diagonal(dim1=-2, dim2=-1).sum(-1).sqrt().add_(float(c2))
    gram = gram0 / rho.square().unsqueeze(-1).unsqueeze(-1)
    q_12, gram_after_stage2 = _run_gram_ns_sequence_from_gram_batched(
        gram,
        MUONPL_REFRESH_STAGES,
        coefficients=coefficients,
        return_terminal_gram=True,
    )
    q_35 = _run_gram_ns_sequence_from_gram_batched(
        gram_after_stage2,
        MUONPL_SUFFIX_STAGES,
        coefficients=coefficients,
    )
    return torch.bmm(q_35, q_12).to(torch.float32), rho.to(torch.float32)


@torch.no_grad()
def refresh_shared_left_factor(
    m_tilde_local: torch.Tensor,
    *,
    dp_group: Optional[dist.ProcessGroup] = None,
    tp_group: Optional[dist.ProcessGroup] = None,
    c2: float = DEFAULT_MUONPL_C2,
    coefficients: Sequence[Tuple[float, float, float]] = POLAR_EXPRESS_COEFFICIENTS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    gram0 = m_tilde_local.float() @ m_tilde_local.float().transpose(0, 1)
    _all_reduce_if_needed(gram0, dp_group)
    _all_reduce_if_needed(gram0, tp_group)
    return refresh_shared_left_factor_from_gram0(gram0, c2=c2, coefficients=coefficients)


@torch.no_grad()
def offstep_tp_suffix(
    m_tilde_local: torch.Tensor,
    *,
    q_cache: torch.Tensor,
    tp_world_size: int = 1,
    c2: float = DEFAULT_MUONPL_C2,
    coefficients: Sequence[Tuple[float, float, float]] = POLAR_EXPRESS_COEFFICIENTS,
    stage_indices: Sequence[int] = MUONPL_SUFFIX_STAGES,
) -> torch.Tensor:
    stage_indices = tuple(int(stage) for stage in stage_indices)
    if stage_indices not in MUONPL_OFFSTEP_SCHEDULES.values():
        raise ValueError(f"Unsupported MuonPL off-step stage sequence: {stage_indices}")

    x_local = (q_cache.float() @ m_tilde_local.float()).to(torch.float32)
    return offstep_tp_suffix_from_x(
        x_local,
        tp_world_size=tp_world_size,
        c2=c2,
        coefficients=coefficients,
        stage_indices=stage_indices,
    )


@torch.no_grad()
def offstep_tp_suffix_from_x(
    x_local: torch.Tensor,
    *,
    tp_world_size: int = 1,
    c2: float = DEFAULT_MUONPL_C2,
    coefficients: Sequence[Tuple[float, float, float]] = POLAR_EXPRESS_COEFFICIENTS,
    stage_indices: Sequence[int] = MUONPL_SUFFIX_STAGES,
) -> torch.Tensor:
    stage_indices = tuple(int(stage) for stage in stage_indices)
    if stage_indices not in MUONPL_OFFSTEP_SCHEDULES.values():
        raise ValueError(f"Unsupported MuonPL off-step stage sequence: {stage_indices}")

    x_local = x_local.float()
    x_local = x_local / (x_local.norm(p="fro") + float(c2))

    x_hat = x_local
    used_transpose = False
    if x_hat.size(0) > x_hat.size(1):
        x_hat = x_hat.transpose(0, 1)
        used_transpose = True

    gram = x_hat @ x_hat.transpose(0, 1)
    q_e_local = _run_gram_ns_sequence_from_gram(
        gram,
        stage_indices,
        coefficients=coefficients,
    )
    scale = float(tp_world_size) ** -0.5
    if used_transpose:
        return scale * (q_e_local @ x_local.transpose(0, 1)).transpose(0, 1)
    return scale * (q_e_local @ x_local)


@torch.no_grad()
def offstep_tp_suffix_deferred_factor_from_gram(
    gram_m: torch.Tensor,
    *,
    q_cache: torch.Tensor,
    tp_world_size: int = 1,
    c2: float = DEFAULT_MUONPL_C2,
    coefficients: Sequence[Tuple[float, float, float]] = POLAR_EXPRESS_COEFFICIENTS,
    stage_indices: Sequence[int] = MUONPL_SUFFIX_STAGES,
) -> torch.Tensor:
    stage_indices = tuple(int(stage) for stage in stage_indices)
    if stage_indices not in MUONPL_OFFSTEP_SCHEDULES.values():
        raise ValueError(f"Unsupported MuonPL off-step stage sequence: {stage_indices}")

    factors = offstep_tp_suffix_deferred_factor_from_gram_batched(
        gram_m.unsqueeze(0),
        q_cache=q_cache.unsqueeze(0),
        tp_world_size=tp_world_size,
        c2=c2,
        coefficients=coefficients,
        stage_indices=stage_indices,
    )
    return factors[0]


@torch.no_grad()
def offstep_tp_suffix_deferred_factor_from_gram_batched(
    gram_m: torch.Tensor,
    *,
    q_cache: torch.Tensor,
    tp_world_size: int = 1,
    c2: float = DEFAULT_MUONPL_C2,
    coefficients: Sequence[Tuple[float, float, float]] = POLAR_EXPRESS_COEFFICIENTS,
    stage_indices: Sequence[int] = MUONPL_SUFFIX_STAGES,
) -> torch.Tensor:
    if gram_m.ndim != 3 or gram_m.size(-1) != gram_m.size(-2):
        raise ValueError(f"Expected batched square Gram matrices, got shape={tuple(gram_m.shape)}")
    if q_cache.ndim != 3 or q_cache.shape != gram_m.shape:
        raise ValueError(
            "Expected q_cache to match batched Gram shape, "
            f"got gram_m={tuple(gram_m.shape)} and q_cache={tuple(q_cache.shape)}"
        )

    stage_indices = tuple(int(stage) for stage in stage_indices)
    if stage_indices not in MUONPL_OFFSTEP_SCHEDULES.values():
        raise ValueError(f"Unsupported MuonPL off-step stage sequence: {stage_indices}")

    q_cache = q_cache.float()
    gram_m = _symmetrize(gram_m.float())
    gram_x = _symmetrize(torch.bmm(torch.bmm(q_cache, gram_m), q_cache.transpose(-2, -1)))
    rho = gram_x.diagonal(dim1=-2, dim2=-1).sum(-1).sqrt().add_(float(c2))
    gram = gram_x / rho.square().unsqueeze(-1).unsqueeze(-1)
    q_e = _run_gram_ns_sequence_from_gram_batched(
        gram,
        stage_indices,
        coefficients=coefficients,
    )
    scale = float(tp_world_size) ** -0.5
    return (scale * torch.bmm(q_e, q_cache) / rho.unsqueeze(-1).unsqueeze(-1)).to(torch.float32)


class MuonPL(torch.optim.Optimizer):
    """
    Periodic restarted-Gram-NS MuonPL reference implementation.

    This local optimizer keeps q_cache out of checkpoints and forces a refresh
    after any load or shape change, matching the first-pass resumability
    semantics from muonpl_plan.md.
    """

    state_keys = ["momentum_buffer"]
    _USE_MUON_ATTR = "_muonpl_use_muon"

    def __init__(
        self,
        params: Optional[Iterable[torch.nn.Parameter]] = None,
        lr: float = 1e-3,
        wd: float = 0.1,
        muon_params=None,
        momentum: float = 0.95,
        nesterov: bool = True,
        refresh_period: int = 1,
        c2: float = DEFAULT_MUONPL_C2,
        offstep_schedule: str | Sequence[int] = "345",
        use_distributed_q: bool = False,
        adamw_params=None,
        adamw_betas=(0.95, 0.95),
        adamw_eps: float = 1e-8,
        use_global_tp_shape: bool = False,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum parameter: {momentum}")
        if refresh_period <= 0:
            raise ValueError(f"refresh_period must be positive, got {refresh_period}")
        if c2 < 0.0:
            raise ValueError(f"c2 must be non-negative, got {c2}")

        normalized_schedule, stage_indices = _normalize_offstep_schedule(offstep_schedule)
        defaults = dict(
            lr=lr,
            wd=wd,
            weight_decay=wd,
            momentum=momentum,
            nesterov=nesterov,
            refresh_period=refresh_period,
            c2=c2,
            offstep_schedule=normalized_schedule,
            offstep_stage_indices=stage_indices,
            use_distributed_q=use_distributed_q,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            use_global_tp_shape=use_global_tp_shape,
        )

        if params is not None and (muon_params is not None or adamw_params is not None):
            raise ValueError("Provide either params or muon_params/adamw_params, not both.")

        if params is not None:
            super().__init__(params, defaults)
            for group in self.param_groups:
                for p in group["params"]:
                    if p.ndim != 2:
                        raise ValueError(
                            "MuonPL primary groups only support dense 2D params. "
                            f"Got shape={tuple(p.shape)}."
                        )
                    setattr(p, self._USE_MUON_ATTR, True)
        else:
            muon_params = list(muon_params) if muon_params is not None else []
            adamw_params = list(adamw_params) if adamw_params is not None else []
            params = list(muon_params)
            params.extend(adamw_params)
            super().__init__(params, defaults)
            for p in muon_params:
                if p.ndim != 2:
                    raise ValueError(
                        "MuonPL primary groups only support dense 2D params. "
                        f"Got shape={tuple(p.shape)}."
                    )
                setattr(p, self._USE_MUON_ATTR, True)
            for p in adamw_params:
                setattr(p, self._USE_MUON_ATTR, False)

    @classmethod
    def _uses_muon(cls, param: torch.nn.Parameter) -> bool:
        flag = getattr(param, cls._USE_MUON_ATTR, None)
        if flag is None:
            return param.ndim == 2
        return bool(flag)

    @staticmethod
    def _state_dtype(dtype: torch.dtype) -> torch.dtype:
        if dtype in (torch.float16, torch.bfloat16):
            return torch.float32
        return dtype

    def state_dict(self):
        state_dict = super().state_dict()
        for state in state_dict.get("state", {}).values():
            if isinstance(state, dict):
                state.pop("q_cache", None)
                state.pop("q_meta", None)
        return state_dict

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for state in self.state.values():
            if isinstance(state, dict):
                state.pop("q_meta", None)
                state["q_cache"] = None

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["wd"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            refresh_period = int(group["refresh_period"])
            c2 = float(group["c2"])
            offstep_stage_indices = tuple(group["offstep_stage_indices"])

            muon_params = [p for p in group["params"] if self._uses_muon(p)]
            for p in muon_params:
                grad = p.grad
                if grad is None:
                    continue

                grad_canonical, transposed = _canonicalize_matrix(grad)
                state = self.state[p]
                state_dtype = self._state_dtype(grad_canonical.dtype)

                if "step" not in state:
                    state["step"] = 0
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(
                        grad_canonical, dtype=state_dtype
                    )
                if "q_cache" not in state:
                    state["q_cache"] = None

                if (
                    state["momentum_buffer"].shape != grad_canonical.shape
                    or state["momentum_buffer"].dtype != state_dtype
                ):
                    state["momentum_buffer"] = torch.zeros_like(
                        grad_canonical, dtype=state_dtype
                    )
                    state["q_cache"] = None

                step_idx = int(state["step"])
                momentum_buffer = state["momentum_buffer"]
                grad_state = grad_canonical.to(state_dtype)
                momentum_buffer.mul_(momentum).add_(grad_state)

                if nesterov:
                    m_tilde = grad_state.add(momentum_buffer, alpha=momentum)
                else:
                    m_tilde = momentum_buffer

                q_cache = state.get("q_cache")
                refresh_now = q_cache is None or (step_idx % refresh_period == 0)
                if refresh_now:
                    q_cache, rho = refresh_shared_left_factor(
                        m_tilde,
                        c2=c2,
                    )
                    update = q_cache @ (m_tilde.float() / rho)
                    state["q_cache"] = q_cache
                else:
                    update = offstep_tp_suffix(
                        m_tilde,
                        q_cache=q_cache,
                        tp_world_size=1,
                        c2=c2,
                        stage_indices=offstep_stage_indices,
                    )

                if transposed:
                    update = update.transpose(0, 1)

                adjusted_lr = adjust_lr_for_muon(
                    lr,
                    p,
                    use_global_tp_shape=muonpl_lr_scaling_uses_global_tp_shape(refresh_now),
                )
                if wd != 0.0:
                    p.data.mul_(1 - lr * wd)
                p.data.add_(update.to(dtype=p.dtype), alpha=-adjusted_lr)
                state["step"] = step_idx + 1

            adamw_params = [p for p in group["params"] if not self._uses_muon(p)]
            beta1, beta2 = group["adamw_betas"]
            eps = group["adamw_eps"]
            for p in adamw_params:
                grad = p.grad
                if grad is None:
                    continue

                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["moment1"] = torch.zeros_like(grad)
                    state["moment2"] = torch.zeros_like(grad)

                state["step"] += 1
                step = state["step"]
                moment1 = state["moment1"]
                moment2 = state["moment2"]
                moment1.lerp_(grad, 1 - beta1)
                moment2.lerp_(grad.square(), 1 - beta2)

                update = moment1 / (eps + moment2.sqrt())
                bias_correction1 = 1 - beta1**step
                bias_correction2 = 1 - beta2**step
                scale = bias_correction1 / bias_correction2**0.5

                if wd != 0.0:
                    p.data.mul_(1 - lr * wd)
                p.data.add_(update, alpha=-lr / scale)

        return loss


MuonPl = MuonPL