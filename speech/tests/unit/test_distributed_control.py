"""Regress clock-skew control without relying on synchronized host clocks."""

from datetime import timedelta
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from conformer_benchmark.runtime.device import resolve_device
from conformer_benchmark.runtime.distributed import broadcast_primary_decision


def test_primary_decision_single_process_keeps_stop_reason() -> None:
    runtime = resolve_device("cpu")
    assert broadcast_primary_decision(0, runtime) == 0
    assert broadcast_primary_decision(2, runtime) == 2


@pytest.mark.parametrize("primary_value,local_value", [(0, 1), (1, 0), (2, 0), (3, 0)])
def test_worker_decision_is_replaced_by_primary(
    monkeypatch, primary_value: int, local_value: int
) -> None:
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    calls = []

    def receive_primary(tensor, src):
        calls.append((src, tensor.dtype, tensor.device.type))
        tensor.fill_(primary_value)

    monkeypatch.setattr(dist, "broadcast", receive_primary)
    assert broadcast_primary_decision(local_value, resolve_device("cpu")) == primary_value
    assert calls == [(0, torch.int32, "cpu")]


def _clock_skew_worker(rank: int, init_method: str) -> None:
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=init_method,
        timeout=timedelta(seconds=20),
    )
    try:
        runtime = resolve_device("cpu")
        # The worker clock crosses the evaluation boundary one step before
        # rank zero. It must still perform training collectives on that step.
        local_times = [2399.0, 2401.0] if rank == 0 else [2401.0, 2403.0]
        observed = []
        for elapsed in local_times:
            due = broadcast_primary_decision(int(elapsed >= 2400), runtime)
            observed.append(due)
            # Different shapes model different training/evaluation collective
            # sequences. A split branch would fail or time out here.
            totals = torch.ones(2 if due else 1)
            dist.all_reduce(totals)
            assert torch.equal(totals, torch.full_like(totals, 2))
        assert observed == [0, 1]
        # The same authority applies to all terminal reasons and to a worker
        # that thinks the time limit was reached before the primary does.
        assert broadcast_primary_decision(0 if rank == 0 else 2, runtime) == 0
        for terminal_reason in (1, 2, 3):
            assert broadcast_primary_decision(
                terminal_reason if rank == 0 else 0, runtime
            ) == terminal_reason
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    sys.platform == "win32" or not dist.is_available() or not dist.is_gloo_available(),
    reason="Requires Linux CPU Gloo; the Windows build cannot create a Gloo device",
)
def test_gloo_clock_skew_uses_primary_evaluation_and_stop_decisions(tmp_path) -> None:
    rendezvous = (tmp_path / "control-rendezvous").resolve().as_uri()
    mp.spawn(_clock_skew_worker, args=(rendezvous,), nprocs=2, join=True)
