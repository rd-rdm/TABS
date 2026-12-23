import pytest
import torch

from conformer_benchmark.runner.observation import (
    RunObservation,
    failure_status,
    require_finite_metric,
)


def test_timing_separates_cumulative_evaluation_from_end_to_end_wall() -> None:
    observation = RunObservation(clock=iter([10, 15, 19, 25, 30, 33, 40]).__next__)
    with observation.measure_evaluation():
        pass
    assert observation.timing_fields() == {
        "evaluation_seconds": 4.0, "wall_seconds": 15.0,
    }
    with observation.measure_evaluation():
        pass
    assert observation.timing_fields() == {
        "evaluation_seconds": 7.0, "wall_seconds": 30.0,
    }


def test_failed_evaluation_time_is_preserved() -> None:
    observation = RunObservation(clock=iter([10, 11, 16, 20]).__next__)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        with observation.measure_evaluation():
            raise RuntimeError("evaluation failed")
    assert observation.timing_fields() == {
        "evaluation_seconds": 5.0, "wall_seconds": 10.0,
    }


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_metrics_cannot_reach_target_acceptance(value: float) -> None:
    with pytest.raises(FloatingPointError, match="non-finite test WER"):
        require_finite_metric(value, "test WER")


@pytest.mark.parametrize(
    "error,expected",
    [
        (FloatingPointError("non-finite loss"), "algorithm_failure"),
        (torch.OutOfMemoryError("allocation failed"), "algorithm_failure"),
        (RuntimeError("NPU out of memory. Tried to allocate 1 GiB"), "algorithm_failure"),
        (RuntimeError("HCCL timeout"), "infrastructure_failure"),
        (OSError("storage is full"), "infrastructure_failure"),
        (MemoryError("host allocation failed"), "infrastructure_failure"),
        (RuntimeError("unknown error mentioning out of memory"), "infrastructure_failure"),
    ],
)
def test_only_known_numeric_and_device_oom_errors_are_algorithm_failures(
    error: Exception, expected: str
) -> None:
    assert failure_status(error) == expected
