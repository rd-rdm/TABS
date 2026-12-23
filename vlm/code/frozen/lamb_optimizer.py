"""LAMB with per-original-parameter trust ratios under custom FSDP."""

import math
import os

import torch
from torch.optim import Optimizer


class ShardedLamb(Optimizer):
    def __init__(self, params, lr=1e-5, weight_decay=0.01,
                 process_group=None, **_ignored):
        beta1 = float(os.environ.get("LAMB_BETA1", "0.9"))
        beta2 = float(os.environ.get("LAMB_BETA2", "0.999"))
        eps = float(os.environ.get("LAMB_EPS", "1e-6"))
        clip = float(os.environ.get("LAMB_TRUST_CLIP", "10"))
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1):
            raise ValueError("invalid LAMB betas")
        if not math.isfinite(eps) or eps <= 0 or not math.isfinite(clip) or clip < 1:
            raise ValueError("invalid LAMB epsilon/trust clip")
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay,
                         betas=(beta1, beta2), eps=eps, trust_clip=clip,
                         bias_correction=os.environ.get("LAMB_BIAS_CORRECTION", "1") == "1"))
        self.process_group = process_group
        active = [p for g in self.param_groups if g.get("lr_mult", 1) != 0
                  for p in g["params"]]
        self.sharded = any(hasattr(p, "_lamb_shard_range") for p in active)
        if self.sharded:
            if not torch.distributed.is_initialized():
                raise RuntimeError("sharded LAMB requires distributed initialization")
            if not all(hasattr(p, "_lamb_shard_range") for p in active):
                raise RuntimeError("mixed sharded/unsharded LAMB parameters")
            self._validate_partition(active)
        print(f"LAMB audit: tensors={len(active)}, sharded={self.sharded}, "
              f"betas=({beta1},{beta2}), eps={eps}, trust_clip={clip}", flush=True)

    def _validate_partition(self, params):
        device = params[0].device
        world = torch.distributed.get_world_size(self.process_group)
        count = torch.tensor([len(params)], device=device, dtype=torch.int64)
        counts = [torch.empty_like(count) for _ in range(world)]
        torch.distributed.all_gather(counts, count, group=self.process_group)
        if len({int(x.item()) for x in counts}) != 1:
            raise RuntimeError("LAMB rank parameter counts differ")
        rows = []
        for p in params:
            start, end = p._lamb_shard_range
            rows.append([p._lamb_full_numel, start, end, p.numel()])
        local = torch.tensor(rows, device=device, dtype=torch.int64)
        gathered = [torch.empty_like(local) for _ in range(world)]
        torch.distributed.all_gather(gathered, local, group=self.process_group)
        shards = [x.cpu().tolist() for x in gathered]
        for index in range(len(params)):
            parts = [rank[index] for rank in shards]
            if len({row[0] for row in parts}) != 1:
                raise RuntimeError("LAMB original parameter sizes differ across ranks")
            intervals = []
            for size, start, end, count in parts:
                if not (0 <= start <= end <= size and end - start == count):
                    raise RuntimeError("invalid LAMB shard range")
                if end > start:
                    intervals.append((start, end))
            cursor = 0
            for start, end in sorted(intervals):
                if start != cursor:
                    raise RuntimeError("overlapping or missing LAMB shards")
                cursor = end
            if cursor != parts[0][0]:
                raise RuntimeError("LAMB partition does not cover original parameter")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        pending = []
        squares = []
        for group in self.param_groups:
            if group.get("lr_mult", 1) == 0:
                continue
            b1, b2 = group["betas"]
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    if not self.sharded:
                        continue
                    if p.numel():
                        raise RuntimeError("nonempty LAMB shard has no gradient")
                    grad = torch.zeros_like(p)
                if grad.is_sparse:
                    raise RuntimeError("LAMB does not support sparse gradients")
                state = self.state[p]
                state["step"] = int(state.get("step", 0)) + 1
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                m, v = state["exp_avg"], state["exp_avg_sq"]
                m.lerp_(grad, 1 - b1)
                v.mul_(b2).addcmul_(grad, grad, value=1 - b2)
                c1 = 1 - b1 ** state["step"] if group["bias_correction"] else 1
                c2 = 1 - b2 ** state["step"] if group["bias_correction"] else 1
                update = (m / c1) / ((v / c2).sqrt() + group["eps"])
                update.add_(p, alpha=group["weight_decay"])
                squares.append(torch.stack((p.float().square().sum(),
                                            update.float().square().sum())))
                pending.append((p, update, group))
        if not pending:
            return loss
        # One collective combines all tensor norms; never normalize each shard alone.
        norms = torch.stack(squares)
        if self.sharded:
            torch.distributed.all_reduce(norms, group=self.process_group)
        norms.sqrt_()
        for (p, update, group), (pnorm, unorm) in zip(pending, norms):
            ratio = torch.where((pnorm > 0) & (unorm > 0),
                                pnorm / unorm.clamp_min(1e-30), torch.ones_like(pnorm))
            ratio.clamp_(max=group["trust_clip"])
            p.add_(update * ratio, alpha=-group["lr"])
        return loss
