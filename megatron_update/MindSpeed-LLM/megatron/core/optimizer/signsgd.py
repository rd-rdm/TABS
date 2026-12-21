from typing import Callable, Iterable, Optional

import torch
from torch.optim.optimizer import Optimizer


class SignSGD(Optimizer):
    """Sign SGD optimizer.

    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining parameter groups
        lr (float, optional): learning rate (default: 1e-3)
        momentum (float, optional): momentum factor (default: 0)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
    """

    state_keys = ["momentum_buffer"]

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        momentum_type: str = "sign",
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if momentum_type not in {"sign", "signum"}:
            raise ValueError(f"Invalid momentum_type: {momentum_type}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            momentum_type=momentum_type,
        )
        super().__init__(params, defaults)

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

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            momentum_type = group["momentum_type"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                param_state = self.state[p]

                if "momentum_buffer" not in param_state:
                    param_state["momentum_buffer"] = torch.zeros_like(
                        p, memory_format=torch.preserve_format
                    )
                self._get_or_create_step(param_state).add_(1)

                buf = param_state["momentum_buffer"]

                p.mul_(1 - lr * weight_decay)

                if momentum_type == "signum":
                    if momentum > 0:
                        buf.mul_(momentum).add_(grad, alpha=1 - momentum)
                        update = torch.sign(buf)
                    else:
                        update = torch.sign(grad)
                else:
                    sign_grad = torch.sign(grad)
                    if momentum > 0:
                        buf.mul_(momentum).add_(sign_grad)
                        update = buf
                    else:
                        update = sign_grad

                p.add_(update, alpha=-lr)

        return loss