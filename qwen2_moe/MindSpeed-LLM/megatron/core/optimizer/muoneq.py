from typing import Callable, Iterable, Optional

import torch
from torch.optim.optimizer import Optimizer

from .muon import (
    adjust_lr_for_muon,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)


@torch.no_grad()
def zeropower_via_newtonschulz5_spc(
    G: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Exact J=2 spectral-proxy calibration + Newton-Schulz zeropower."""
    assert G.ndim == 2, f"Expected 2D tensor, got {G.shape}"
    a, b, c = 3.4445, -4.7750, 2.0315

    X = G.bfloat16()
    m, n = X.shape
    left = m <= n

    def gram(x: torch.Tensor) -> torch.Tensor:
        return x @ x.T if left else x.T @ x

    A = gram(X)
    A2 = A @ A

    inv_s = (A2.float().norm() + 1e-7).pow(-0.25)
    X = X * inv_s

    if steps == 0:
        return X

    s2 = inv_s * inv_s
    s4 = s2 * s2

    A.mul_(s2)
    B = A2.mul_(c)
    B.mul_(s4)
    B.add_(A, alpha=b)

    if left:
        X = a * X + B @ X
    else:
        X = a * X + X @ B

    for _ in range(steps - 1):
        A = gram(X)
        B = A @ A
        B.mul_(c).add_(A, alpha=b)

        if left:
            X = a * X + B @ X
        else:
            X = a * X + X @ B

    return X


@torch.no_grad()
def zeropower_via_newtonschulz5_spc_batched(
    G: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Batched exact J=2 spectral-proxy calibration + Newton-Schulz zeropower."""
    assert G.ndim == 3, f"Expected 3D tensor (B, M, N), got {G.shape}"
    a, b, c = 3.4445, -4.7750, 2.0315

    X = G.bfloat16()
    m, n = X.shape[-2:]
    left = m <= n

    def gram(x: torch.Tensor) -> torch.Tensor:
        if left:
            return torch.bmm(x, x.transpose(-2, -1))
        return torch.bmm(x.transpose(-2, -1), x)

    A = gram(X)
    A2 = torch.bmm(A, A)

    inv_s = (A2.float().flatten(1).norm(dim=1) + 1e-7).pow(-0.25).view(-1, 1, 1)
    X = X * inv_s

    if steps == 0:
        return X

    s2 = inv_s * inv_s
    s4 = s2 * s2

    A.mul_(s2)
    B = A2.mul_(c)
    B.mul_(s4)
    B.add_(A, alpha=b)

    if left:
        X = a * X + torch.bmm(B, X)
    else:
        X = a * X + torch.bmm(X, B)

    for _ in range(steps - 1):
        A = gram(X)
        B = torch.bmm(A, A)
        B.mul_(c).add_(A, alpha=b)

        if left:
            X = a * X + torch.bmm(B, X)
        else:
            X = a * X + torch.bmm(X, B)

    return X


class MuonEq(Optimizer):
    r"""MuonEq optimizer.

    MuonEq applies a lightweight normalization transform to the Muon update
    before the Newton-Schulz orthogonalization step.
    """

    state_keys = ["momentum_buffer"]

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        use_global_tp_shape: bool = False,
        rowcol_scale_exponent: float = -0.5,
        rowcol_eps: float = 1e-8,
        rowcol_clip: Optional[float] = None,
        normalize_mode: str = "row",
        zeropower_mode: str = "native",
        phase: Optional[int] = None,
    ):
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if ns_steps < 1:
            raise ValueError(f"Invalid ns_steps value: {ns_steps}")
        if rowcol_clip is not None and rowcol_clip <= 0.0:
            raise ValueError(f"rowcol_clip must be > 0, got {rowcol_clip}")
        if phase is not None and phase < 0:
            raise ValueError(f"phase must be >= 0, got {phase}")

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            use_global_tp_shape=use_global_tp_shape,
            rowcol_scale_exponent=rowcol_scale_exponent,
            rowcol_eps=rowcol_eps,
            rowcol_clip=rowcol_clip,
            normalize_mode=self._canonicalize_normalize_mode(normalize_mode),
            zeropower_mode=self._canonicalize_zeropower_mode(zeropower_mode),
            phase=phase,
        )
        super().__init__(params, defaults)

        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"MuonEq only supports 2D params. Got shape {tuple(p.shape)}."
                    )

    @staticmethod
    def _canonicalize_normalize_mode(normalize_mode: str) -> str:
        aliases = {
            "rowcol": "rowcol",
            "row-col": "rowcol",
            "row_col": "rowcol",
            "row": "row",
            "col": "col",
            "column": "col",
        }
        canonical_mode = aliases.get(str(normalize_mode).lower())
        if canonical_mode is None:
            raise ValueError(
                f"Unsupported MuonEq normalize_mode={normalize_mode!r}. "
                "Expected one of: rowcol, row, col."
            )
        return canonical_mode

    @staticmethod
    def _canonicalize_zeropower_mode(zeropower_mode: str) -> str:
        aliases = {
            "native": "native",
            "spc": "spc",
            "spectral_proxy": "spc",
            "spectral-proxy": "spc",
            "spectral_proxy_calibration": "spc",
            "spectral-proxy-calibration": "spc",
        }
        canonical_mode = aliases.get(str(zeropower_mode).lower())
        if canonical_mode is None:
            raise ValueError(
                f"Unsupported MuonEq zeropower_mode={zeropower_mode!r}. "
                "Expected one of: native, spc."
            )
        return canonical_mode

    @staticmethod
    def _get_or_create_step(state) -> torch.Tensor:
        step = state.get("step")
        if step is None:
            step = torch.zeros((), dtype=torch.float32)
            state["step"] = step
        elif not torch.is_tensor(step):
            step = torch.tensor(float(step), dtype=torch.float32)
            state["step"] = step
        return step

    @staticmethod
    @torch.no_grad()
    def _apply_scale_exponent_(scale: torch.Tensor, scale_exp: float, eps: float):
        scale.add_(eps)
        if scale_exp == -0.25:
            scale.rsqrt_().sqrt_()
        elif scale_exp == -0.5:
            scale.rsqrt_()
        else:
            scale.pow_(scale_exp)

    @staticmethod
    @torch.no_grad()
    def _clamp_scale_(scale: torch.Tensor, clip: Optional[float]):
        if clip is None:
            return
        inv_clip = 1.0 / clip
        scale.clamp_(min=inv_clip, max=clip)

    @classmethod
    @torch.no_grad()
    def _parallel_rowcol_normalize(cls, g: torch.Tensor, group) -> torch.Tensor:
        clip = group["rowcol_clip"]
        scale_exp = float(group["rowcol_scale_exponent"])
        row_scale = g.square().sum(dim=-1)
        col_scale = g.square().sum(dim=-2)
        cls._apply_scale_exponent_(row_scale, scale_exp, group["rowcol_eps"])
        cls._apply_scale_exponent_(col_scale, scale_exp, group["rowcol_eps"])
        cls._clamp_scale_(row_scale, clip)
        cls._clamp_scale_(col_scale, clip)

        g_tilde = g * row_scale.unsqueeze(-1)
        g_tilde.mul_(col_scale.unsqueeze(-2))
        return g_tilde

    @classmethod
    @torch.no_grad()
    def _row_normalize(cls, g: torch.Tensor, group) -> torch.Tensor:
        scale_exp = float(group["rowcol_scale_exponent"])
        row_scale = g.square().sum(dim=-1)
        cls._apply_scale_exponent_(row_scale, scale_exp, group["rowcol_eps"])
        cls._clamp_scale_(row_scale, group["rowcol_clip"])
        return g * row_scale.unsqueeze(-1)

    @classmethod
    @torch.no_grad()
    def _col_normalize(cls, g: torch.Tensor, group) -> torch.Tensor:
        scale_exp = float(group["rowcol_scale_exponent"])
        col_scale = g.square().sum(dim=-2)
        cls._apply_scale_exponent_(col_scale, scale_exp, group["rowcol_eps"])
        cls._clamp_scale_(col_scale, group["rowcol_clip"])
        return g * col_scale.unsqueeze(-2)

    @classmethod
    @torch.no_grad()
    def _resolve_normalize_mode(cls, group, step: int) -> str:
        normalize_mode = cls._canonicalize_normalize_mode(group.get("normalize_mode", "row"))
        phase = group.get("phase")
        if phase is not None and normalize_mode == "rowcol" and step >= phase:
            return "row"
        return normalize_mode

    @classmethod
    @torch.no_grad()
    def _resolve_normalize_mode_for_param(cls, group, step: int, param) -> str:
        normalize_mode = cls._resolve_normalize_mode(group, step)
        if getattr(param, "muoneq_swap_rowcol_semantics", False):
            if normalize_mode == "row":
                return "col"
            if normalize_mode == "col":
                return "row"
        return normalize_mode

    @classmethod
    @torch.no_grad()
    def _normalize_muoneq_update(
        cls,
        g: torch.Tensor,
        group,
        step: int,
        normalize_mode: Optional[str] = None,
    ) -> torch.Tensor:
        if normalize_mode is None:
            normalize_mode = cls._resolve_normalize_mode(group, step)
        if normalize_mode == "row":
            return cls._row_normalize(g, group)
        if normalize_mode == "col":
            return cls._col_normalize(g, group)
        return cls._parallel_rowcol_normalize(g, group)

    @classmethod
    @torch.no_grad()
    def _zeropower(cls, g: torch.Tensor, group, steps: int) -> torch.Tensor:
        zeropower_mode = cls._canonicalize_zeropower_mode(
            group.get("zeropower_mode", "native")
        )
        if zeropower_mode == "spc":
            return zeropower_via_newtonschulz5_spc(g, steps=steps)
        return zeropower_via_newtonschulz5(g, steps=steps)

    @classmethod
    @torch.no_grad()
    def _zeropower_batched(cls, g: torch.Tensor, group, steps: int) -> torch.Tensor:
        zeropower_mode = cls._canonicalize_zeropower_mode(
            group.get("zeropower_mode", "native")
        )
        if zeropower_mode == "spc":
            return zeropower_via_newtonschulz5_spc_batched(g, steps=steps)
        return zeropower_via_newtonschulz5_batched(g, steps=steps)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            use_global_tp_shape = group.get("use_global_tp_shape", False)

            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.ndim != 2:
                    raise ValueError(
                        f"MuonEq only supports 2D grads. Got shape {tuple(grad.shape)}."
                    )

                state = self.state[p]
                step = int(self._get_or_create_step(state).add_(1).item())

                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(
                        grad, memory_format=torch.preserve_format
                    )

                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad)
                update = grad.add(buf, alpha=momentum) if nesterov else buf

                num_local_experts = getattr(p, "num_local_experts", 0)
                normalize_mode = self._resolve_normalize_mode_for_param(group, step, p)
                if num_local_experts > 1:
                    expert_inner_shape = getattr(p, "expert_inner_shape")
                    update_3d = update.reshape(num_local_experts, *expert_inner_shape)
                    normalized = self._normalize_muoneq_update(
                        update_3d, group, step, normalize_mode=normalize_mode
                    )
                    u = self._zeropower_batched(normalized, group, ns_steps).reshape_as(update)
                else:
                    normalized = self._normalize_muoneq_update(
                        update, group, step, normalize_mode=normalize_mode
                    )
                    u = self._zeropower(normalized, group, ns_steps)

                adjusted_lr = adjust_lr_for_muon(
                    lr, p, use_global_tp_shape=use_global_tp_shape
                )
                if weight_decay != 0.0:
                    p.mul_(1 - lr * weight_decay)
                p.add_(u, alpha=-adjusted_lr)

        return loss
