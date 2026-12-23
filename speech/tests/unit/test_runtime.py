import random

import numpy as np
import pytest
import torch

from conformer_benchmark.runtime.device import DeviceError, resolve_device, seed_everything
from conformer_benchmark.runtime.distributed import (
    DistributedEvalSampler,
    RankInfo,
    distributed_normalized_loss,
)


def test_cpu_runtime_is_explicit_fp32_reference() -> None:
    runtime = resolve_device("cpu")
    assert runtime.device == torch.device("cpu")
    assert runtime.precision == "fp32"
    with runtime.autocast():
        assert torch.ones(1).dtype == torch.float32
    with pytest.raises(DeviceError, match="CPU mode"):
        resolve_device("cpu", precision="fp16")


def test_seed_everything_covers_python_numpy_and_torch() -> None:
    seed_everything(123)
    first = (random.random(), np.random.rand(), torch.rand(1))
    seed_everything(123)
    second = (random.random(), np.random.rand(), torch.rand(1))
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])


def test_rank_info_reads_torchrun_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {
        "RANK": "9",
        "WORLD_SIZE": "16",
        "LOCAL_RANK": "1",
        "LOCAL_WORLD_SIZE": "8",
        "GROUP_RANK": "1",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    assert RankInfo.from_environment() == RankInfo(9, 16, 1, 8, 1)


def test_distributed_eval_sampler_has_no_duplicates_or_padding() -> None:
    dataset = list(range(11))
    partitions = [
        list(DistributedEvalSampler(dataset, num_replicas=4, rank=rank))
        for rank in range(4)
    ]
    assert sorted(index for part in partitions for index in part) == list(range(11))
    assert sum(map(len, partitions)) == 11


def test_world_one_normalized_loss_keeps_gradient() -> None:
    local_sum = torch.tensor(6.0, requires_grad=True)
    denominator = torch.tensor(3.0)
    loss, global_sum, global_denominator = distributed_normalized_loss(
        local_sum, denominator
    )
    assert loss.item() == pytest.approx(2.0)
    assert global_sum.item() == pytest.approx(6.0)
    assert global_denominator.item() == pytest.approx(3.0)
    loss.backward()
    assert local_sum.grad.item() == pytest.approx(1 / 3)
