import torch

from conformer_benchmark.data.loader import CyclingTrainIterator


def _make_iterator():
    dataset = list(range(8))
    sampler = torch.utils.data.DistributedSampler(
        dataset, num_replicas=1, rank=0, shuffle=True, seed=17
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=2, sampler=sampler, drop_last=True
    )
    return CyclingTrainIterator(loader, sampler)


def test_cycling_iterator_resume_preserves_exact_batch_position() -> None:
    original = _make_iterator()
    next(original)
    next(original)
    state = original.state_dict()
    expected = [next(original).tolist() for _ in range(5)]

    restored = _make_iterator()
    restored.load_state_dict(state)
    actual = [next(restored).tolist() for _ in range(5)]
    assert actual == expected
