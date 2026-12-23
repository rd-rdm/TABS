#!/usr/bin/env python3
"""Fail-fast HCCL all-reduce and rank/device mapping smoke test."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch
import torch.distributed as dist

from conformer_benchmark.reproducibility import write_json_exclusive
from conformer_benchmark.runtime.device import device_evidence, resolve_device
from conformer_benchmark.runtime.distributed import (
    RankInfo,
    barrier,
    broadcast_primary_decision,
    destroy_distributed,
    initialize_distributed,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-world-size", type=int, default=16)
    parser.add_argument("--timeout-seconds", type=int, default=600)
    args = parser.parse_args()
    rank = RankInfo.from_environment()
    if rank.world_size != args.expected_world_size:
        raise ValueError(
            f"expected world size {args.expected_world_size}, got {rank.world_size}"
        )
    runtime = resolve_device("npu", local_rank=rank.local_rank, precision="fp32")
    try:
        initialize_distributed(runtime, rank, timeout_seconds=args.timeout_seconds)
        value = torch.tensor(
            [float(rank.rank + 1), float(rank.local_rank), 1.0],
            dtype=torch.float32,
            device=runtime.device,
        )
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        runtime.synchronize()
        expected_rank_sum = rank.world_size * (rank.world_size + 1) / 2
        expected_local_sum = (
            rank.world_size // rank.local_world_size
        ) * rank.local_world_size * (rank.local_world_size - 1) / 2
        observed = value.cpu().tolist()
        if observed != [expected_rank_sum, expected_local_sum, float(rank.world_size)]:
            raise RuntimeError(
                f"HCCL all-reduce mismatch: observed={observed}"
            )
        # Exercise the same integer control broadcast used for timed evaluation.
        primary_decision = broadcast_primary_decision(
            3 if rank.is_primary else rank.rank + 100, runtime
        )
        if primary_decision != 3:
            raise RuntimeError("HCCL primary control broadcast mismatch")
        barrier()
        if rank.is_primary:
            result = {
                "schema_version": 1,
                "kind": "hccl_smoke_observation",
                "status": "passed",
                "rank_topology": asdict(rank),
                "device": device_evidence(runtime),
                "primary_control_broadcast": primary_decision,
                "all_reduce": {
                    "observed": observed,
                    "expected": [
                        expected_rank_sum,
                        expected_local_sum,
                        float(rank.world_size),
                    ],
                },
            }
            write_json_exclusive(args.output.resolve(), result)
            print(json.dumps(result, sort_keys=True, ensure_ascii=False))
        barrier()
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()
