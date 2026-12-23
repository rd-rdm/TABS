"""Synthetic CPU orchestration tests; these are not LibriSpeech/NPU results."""

from dataclasses import replace
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from conformer_benchmark.evaluation.evaluator import EvaluationResult
from conformer_benchmark.runtime.checkpoint import load_checkpoint
from conformer_benchmark.runtime.events import verify_event_log
from conformer_benchmark.runtime.timer import TrainingTimer

module = importlib.import_module('conformer_benchmark.runner.run_one')
ROOT = Path(__file__).resolve().parents[2]


class FrameModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 5)

    def forward(self, inputs, paddings):
        return self.linear(inputs), paddings


def setup_run(monkeypatch, tmp_path, *, validation, test_wer=.01, policy='plateau', max_seconds=None):
    for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'):
        monkeypatch.delenv(name, raising=False)
    workload = replace(module.load_workload(ROOT/'configs/workload.yaml'), max_runtime_sec=1)
    runtime = replace(module.load_runtime_config(ROOT/'configs/runtime.yaml'),
                      device_kind='cpu', distributed_backend='gloo', frontend_device='cpu')
    config = module.load_optimizer(ROOT/'configs/optimizers/nadamw.yaml')
    config = replace(config, values=dict(config.values, scheduler_target_steps=2, warmup_steps=1))
    monkeypatch.setattr(module, 'load_workload', lambda path: workload)
    monkeypatch.setattr(module, 'load_runtime_config', lambda path: runtime)
    monkeypatch.setattr(module, 'load_optimizer', lambda path: config)
    monkeypatch.setattr(module, 'load_prepared_data', lambda path: SimpleNamespace())
    monkeypatch.setattr(module, 'build_historical_model', lambda *args, **kwargs: FrameModel())
    batch = {'inputs': (torch.ones(2, 5, 3), torch.zeros(2, 5)),
             'targets': (torch.tensor([[1, 2, 0], [3, 0, 0]]).float(),
                         torch.tensor([[0, 0, 1], [0, 1, 1]]).float())}
    monkeypatch.setattr(module, 'build_train_loader', lambda *args, **kwargs:
                        ([batch], SimpleNamespace(set_epoch=lambda epoch: None)))
    clock = SimpleNamespace(value=0.)
    monkeypatch.setattr(module, 'TrainingTimer', lambda: TrainingTimer(clock=lambda: clock.value))
    real_train_step = module.train_step

    def train_step(**kwargs):
        value = real_train_step(**kwargs)
        clock.value += 2400
        if clock.value > 2400 * 30:
            raise AssertionError('test guard: runner did not stop')
        return value

    monkeypatch.setattr(module, 'train_step', train_step)
    values = iter(validation)

    def evaluate(**kwargs):
        assert kwargs['maximum_batches'] is None
        wer = next(values)
        return [EvaluationResult('validation', .3, wer, round(wer * 10000), 10000, 12000),
                EvaluationResult('test', .2, test_wer, round(test_wer * 10000), 10000, 12000)]

    monkeypatch.setattr(module, '_evaluate', evaluate)
    manifest = tmp_path/'data_manifest.json'
    manifest.write_text('{}', encoding='utf-8')
    request = module.RunRequest(
        workload_path=ROOT/'configs/workload.yaml', protocol_path=ROOT/'configs/formal_protocol.yaml',
        runtime_path=ROOT/'configs/runtime.yaml', optimizer_path=ROOT/'configs/optimizers/nadamw.yaml',
        data_manifest_path=manifest, output_dir=tmp_path/'run', seed=42, mode='smoke',
        stop_policy=policy, disable_step_limit=True, max_training_seconds=max_seconds,
    )
    return request


def test_plateau_ignores_test_target_and_time_and_keeps_actual_best(monkeypatch, tmp_path):
    # Step 2 sets the post-decay reference. Six subsequent full observations stop at step 8.
    request = setup_run(monkeypatch, tmp_path,
                        validation=[.09, .08, .0799, .08, .0801, .0798, .08, .0799])
    result = module.run_one(request)
    assert result['global_step'] == 8
    assert result['training_seconds'] == 19200
    assert result['stop_reason'] == 'validation_plateau' and result['status'] == 'converged'
    assert result['stopping']['bad_evaluations'] == 6
    assert result['targets']['first']['test']['global_step'] == 1
    assert result['best_validation_evaluation']['global_step'] == 6
    assert result['best_validation_evaluation']['metrics'][0]['wer'] == .0798
    assert result['best_validation_evaluation']['metrics'][1]['wer'] == .01
    manifest = json.loads((request.output_dir/'run_manifest.json').read_text())
    assert manifest['limits']['max_steps'] is None
    assert manifest['limits']['max_training_seconds'] is None
    events = verify_event_log(request.output_dir/'events.jsonl')
    assert len([event for event in events if event['event_type'] == 'evaluation']) == 8
    assert events[-1]['event_type'] == 'run_finished'
    selected = json.loads((request.output_dir/'best_checkpoint.json').read_text())
    checkpoint = load_checkpoint(request.output_dir/selected['rank0_path'],
                                 expected_sha256=selected['rank0_sha256'])
    assert checkpoint['global_step'] == 6
    assert checkpoint['stopping']['best_step'] == 6
    assert {'model', 'optimizer', 'scheduler', 'rng', 'train_iterator'} <= checkpoint.keys()


@pytest.mark.parametrize('test_wer,expected', [(.01, 'test_target_reached'), (.1, 'max_training_seconds')])
def test_legacy_target_and_time_stops_remain_available(monkeypatch, tmp_path, test_wer, expected):
    request = setup_run(monkeypatch, tmp_path, validation=[.08], test_wer=test_wer,
                        policy='legacy', max_seconds=1)
    result = module.run_one(request)
    assert result['global_step'] == 1 and result['stop_reason'] == expected
    assert 'stopping_policy' not in result


def test_nonfinite_evaluation_records_failure_not_convergence(monkeypatch, tmp_path):
    request = setup_run(monkeypatch, tmp_path, validation=[float('nan')])
    # Keep a valid integer count in the synthetic metric while the WER is invalid.
    monkeypatch.setattr(module, '_evaluate', lambda **kwargs: [
        EvaluationResult('validation', .3, float('nan'), 1, 100, 120),
        EvaluationResult('test', .2, .01, 1, 100, 120)])
    with pytest.raises(FloatingPointError):
        module.run_one(request)
    assert not (request.output_dir/'result.json').exists()
    failure = json.loads((request.output_dir/'failures/rank-00.json').read_text())
    assert failure['status'] == 'algorithm_failure'
