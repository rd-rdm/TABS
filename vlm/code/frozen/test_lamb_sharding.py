"""Run with torchrun --standalone --nproc-per-node=2 on CPU."""
import copy
import torch
import torch.distributed as dist
from lamb_optimizer import ShardedLamb


def main():
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    full = [torch.linspace(-1, 2, 7), torch.tensor([0.0]), torch.zeros(3)]
    ranges = [(0, 2) if rank == 0 else (2, 7),
              (0, 1) if rank == 0 else (1, 1),
              (0, 1) if rank == 0 else (1, 3)]
    shards = []
    for tensor, (start, end) in zip(full, ranges):
        p = torch.nn.Parameter(tensor[start:end].clone())
        p._lamb_full_numel = tensor.numel()
        p._lamb_shard_range = (start, end)
        shards.append(p)
    frozen = torch.nn.Parameter(torch.tensor([3.0]))
    opt = ShardedLamb([{"params": shards}, {"params": [frozen], "lr_mult": 0}], lr=0.01)
    m, v = [torch.zeros_like(x) for x in full], [torch.zeros_like(x) for x in full]
    for step in range(1, 9):
        for i, (p, tensor, (start, end)) in enumerate(zip(shards, full, ranges)):
            grad = torch.cos(torch.arange(tensor.numel()).float() + step + i)
            if i == 2:
                grad.zero_()
            p.grad = grad[start:end].clone() if end > start else None
            m[i] = 0.9 * m[i] + 0.1 * grad
            v[i] = 0.999 * v[i] + 0.001 * grad.square()
            update = (m[i] / (1 - 0.9**step)) / ((v[i] / (1 - 0.999**step)).sqrt() + 1e-6)
            update += 0.01 * tensor
            ratio = min(10.0, (tensor.norm() / update.norm()).item()) if tensor.norm() > 0 and update.norm() > 0 else 1.0
            tensor.add_(update, alpha=-0.01 * ratio)
        opt.step()
        for p, tensor, (start, end) in zip(shards, full, ranges):
            torch.testing.assert_close(p, tensor[start:end], atol=2e-6, rtol=2e-6)
        assert frozen.item() == 3.0
        if step == 4:
            state = copy.deepcopy(opt.state_dict())
            opt = ShardedLamb([{"params": shards}, {"params": [frozen], "lr_mult": 0}], lr=0.01)
            opt.load_state_dict(state)
    if rank == 0:
        print("LAMB_SHARD_EQUIVALENCE_AND_RESUME_PASS", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
