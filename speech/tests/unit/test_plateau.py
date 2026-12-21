from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from conformer_benchmark.config import load_optimizer
from conformer_benchmark.optim.factory import effective_values
from conformer_benchmark.runner.run_one import RunRequest, _plateau_for_request
from conformer_benchmark.runtime.plateau import ValidationPlateau, decay_endpoint

ROOT = Path(__file__).resolve().parents[2]


def observe(tracker, index, wer, step=None):
    return tracker.observe(wer=wer, global_step=index if step is None else step,
                           training_seconds=index * 2400.0)


def test_six_evaluations_after_baseline_not_six_training_steps():
    tracker = ValidationPlateau(start_step=99999)
    assert not observe(tracker, 1, .08, 100000)
    for index in range(2, 7):
        assert not observe(tracker, index, .08, 100000 + (index - 1) * 12000)
    assert tracker.bad_evaluations == 5
    assert observe(tracker, 7, .08, 172000)
    assert tracker.bad_evaluations == 6
    assert tracker.last_training_seconds - 2400 == 14400


def test_small_improvements_accumulate_against_effective_reference():
    tracker = ValidationPlateau(start_step=1)
    for index, wer in enumerate([.08, .0799, .0798, .0797, .0796, .0795], 1):
        assert not observe(tracker, index, wer)
    assert tracker.reference_wer == .0795
    assert tracker.reference_step == 6
    assert tracker.bad_evaluations == 0
    assert not observe(tracker, 7, .0794)
    assert tracker.reference_wer == .0795
    assert tracker.best_wer == .0794
    assert tracker.best_step == 7


def test_best_before_floor_kept_but_patience_starts_at_floor():
    tracker = ValidationPlateau(start_step=10)
    for index in range(1, 10):
        assert not observe(tracker, index, .04)
    assert tracker.reference_wer is None
    assert tracker.bad_evaluations == 0
    assert not observe(tracker, 10, .08)
    assert tracker.reference_wer == .08
    assert tracker.best_wer == .04 and tracker.best_step == 1
    for index in range(11, 16):
        assert not observe(tracker, index, .08)
    assert observe(tracker, 16, .08)


@pytest.mark.parametrize('wer', [float('nan'), float('inf'), -.1, True])
def test_invalid_metric_does_not_count_as_convergence(wer):
    tracker = ValidationPlateau(start_step=1)
    with pytest.raises(ValueError):
        observe(tracker, 1, wer)
    assert tracker.last_step is None


@pytest.mark.parametrize('kwargs', [{'patience': 0}, {'patience': True},
                                    {'min_delta': 0}, {'min_delta': float('nan')},
                                    {'min_delta': True}, {'start_step': 0}])
def test_invalid_policy_rejected(kwargs):
    with pytest.raises(ValueError):
        ValidationPlateau(**dict({'start_step': 1}, **kwargs))


def test_duplicate_or_reversed_evaluation_is_not_counted():
    tracker = ValidationPlateau(start_step=1)
    observe(tracker, 1, .08)
    with pytest.raises(ValueError, match='duplicate'):
        observe(tracker, 2, .08, 1)
    assert tracker.bad_evaluations == 0
    with pytest.raises(ValueError, match='time'):
        tracker.observe(wer=.08, global_step=2, training_seconds=2400)


@pytest.mark.parametrize('name,expected', [('nadamw', 99999), ('adamw', 99999),
                                         ('nesterov', 92872), ('heavy_ball', 82570)])
def test_real_config_endpoint(name, expected):
    config = load_optimizer(ROOT / f'configs/optimizers/{name}.yaml')
    assert decay_endpoint(name, effective_values(config), 99999) == expected


def test_inverse_sqrt_and_unclamped_cosine_rejected():
    for values in ({'scheduler': 'linear_warmup_inverse_sqrt'},
                   {'clamp_cosine_after_end': False}):
        with pytest.raises(ValueError):
            decay_endpoint('nadamw', values, 99999)


def request():
    return RunRequest(workload_path=ROOT/'configs/workload.yaml',
                      protocol_path=ROOT/'configs/formal_protocol.yaml',
                      runtime_path=ROOT/'configs/runtime.yaml',
                      optimizer_path=ROOT/'configs/optimizers/nadamw.yaml',
                      data_manifest_path=ROOT/'test_manifest.json',
                      output_dir=ROOT/'outputs', seed=42, mode='smoke', stop_policy='plateau')


@pytest.mark.parametrize('changes', [{'max_steps': 99999}, {'max_training_seconds': 101780},
                                    {'eval_max_batches': 1}, {'eval_period_seconds': 600},
                                    {'mode': 'formal'}, {'resume_manifest': Path('parent.json')}])
def test_plateau_cannot_silently_mix_legacy_limits_or_resume(changes):
    config = load_optimizer(ROOT/'configs/optimizers/nadamw.yaml')
    with pytest.raises(ValueError):
        _plateau_for_request(replace(request(), **changes), config,
                             SimpleNamespace(checkpoint_at_evaluation=True), 99999)


def test_plateau_requires_checkpoint_and_preserves_legacy_default():
    config = load_optimizer(ROOT/'configs/optimizers/nadamw.yaml')
    with pytest.raises(ValueError, match='checkpoint'):
        _plateau_for_request(request(), config, SimpleNamespace(checkpoint_at_evaluation=False), 99999)
    assert _plateau_for_request(replace(request(), stop_policy='legacy'), config,
                                SimpleNamespace(checkpoint_at_evaluation=False), 99999) is None


def test_serializable_state_names_units_and_observation_count():
    tracker = ValidationPlateau(start_step=1)
    observe(tracker, 1, .08)
    observe(tracker, 2, .0799)
    state = tracker.state_dict()
    assert state['policy'] == 'validation_wer_plateau_v1'
    assert state['min_delta'] == .0005
    assert state['bad_evaluations'] == 1 and not state['converged']
