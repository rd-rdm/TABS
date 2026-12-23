import importlib.util
from pathlib import Path
import sys

import pytest
import torch

from conformer_benchmark.config import load_optimizer
from conformer_benchmark.optim.factory import build_optimizer

ROOT = Path(__file__).resolve().parents[2]


def test_public_cli_defaults_to_approved_plateau_policy(monkeypatch):
    spec = importlib.util.spec_from_file_location('public_train_one', ROOT/'scripts/train_one.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, 'argv', ['train_one.py', '--optimizer-config', 'optimizer.yaml',
                                    '--data-manifest', 'manifest.json', '--output-dir', 'out', '--seed', '42'])
    args = module.parse_args()
    assert args.stop_policy == 'plateau'
    assert args.plateau_min_delta == .0005 and args.plateau_patience == 6
    assert args.max_steps is None and args.max_training_seconds is None


@pytest.mark.parametrize('name,warmup', [('nadamw', 9999), ('adamw', 1999)])
def test_public_default_cosine_has_unchanged_peak_warmup_and_constant_floor(name, warmup):
    config = load_optimizer(ROOT/f'configs/optimizers/{name}.yaml')
    bundle = build_optimizer(config, [torch.nn.Parameter(torch.ones(1))],
                             target_steps=99999, allow_unfrozen=True)
    assert bundle.scheduler._milestones == [warmup]
    cosine = bundle.scheduler._schedulers[1]
    assert cosine.T_max == 99999 - warmup
    peak = bundle.effective_values['learning_rate']
    assert cosine.eta_min == pytest.approx(peak * .01)
    for step in [cosine.T_max, cosine.T_max + 1, 2 * cosine.T_max, 10**9]:
        cosine.last_epoch = step
        assert cosine.get_lr() == pytest.approx([peak * .01])
        assert cosine._get_closed_form_lr() == pytest.approx([peak * .01])
