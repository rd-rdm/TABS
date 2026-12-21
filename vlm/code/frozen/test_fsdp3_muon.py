#!/usr/bin/env python3
"""Two-rank equivalence test for custom-FSDP Muon matrix shards."""

import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from muon_optimizer import HybridMuonAdamW


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _new_optimizer(parameter, process_group=None):
    return HybridMuonAdamW(
        [{"params": [parameter], "lr": 2.0e-2, "weight_decay": 0.01}],
        lr=2.0e-2,
        weight_decay=0.01,
        momentum=0.9,
        muon_process_group=process_group,
    )


def _worker(rank, world_size, port):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    os.environ["MUON_LR_MULT"] = "1"
    os.environ["MUON_NS_STEPS"] = "3"
    os.environ["MUON_NESTEROV"] = "1"
    os.environ["MUON_WEIGHT_DECAY"] = "0.01"

    full_shape = (6, 4)
    full_numel = full_shape[0] * full_shape[1]
    shard_numel = full_numel // world_size
    start = rank * shard_numel
    end = start + shard_numel
    initial = torch.linspace(-0.8, 0.9, full_numel).view(full_shape)

    reference = torch.nn.Parameter(initial.clone())
    reference._muon_eligible = True
    reference_optimizer = _new_optimizer(reference)

    shard = torch.nn.Parameter(initial.reshape(-1)[start:end].clone())
    shard._muon_eligible = True
    shard._muon_full_shape = full_shape
    shard._muon_shard_range = (start, end)
    shard_optimizer = _new_optimizer(shard, dist.group.WORLD)

    for step in range(2):
        gradient = torch.linspace(0.1 + step, 1.3 + step, full_numel).view(
            full_shape
        )
        reference.grad = gradient.clone()
        shard.grad = gradient.reshape(-1)[start:end].clone()
        reference_optimizer.step()
        shard_optimizer.step()

        gathered = [torch.empty_like(shard) for _ in range(world_size)]
        dist.all_gather(gathered, shard)
        reconstructed = torch.cat(gathered).view(full_shape)
        torch.testing.assert_close(reconstructed, reference, rtol=1.0e-6, atol=1.0e-7)

        if step == 0:
            saved_state = shard_optimizer.state_dict()
            resumed_shard = torch.nn.Parameter(shard.detach().clone())
            resumed_shard._muon_eligible = True
            resumed_shard._muon_full_shape = full_shape
            resumed_shard._muon_shard_range = (start, end)
            resumed_optimizer = _new_optimizer(resumed_shard, dist.group.WORLD)
            resumed_optimizer.load_state_dict(saved_state)
            assert resumed_optimizer._step_count == 1
            shard = resumed_shard
            shard_optimizer = resumed_optimizer

    if rank == 0:
        print("FSDP3 Muon two-rank equivalence and resume test: PASS", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(_worker, args=(2, _free_port()), nprocs=2, join=True)
