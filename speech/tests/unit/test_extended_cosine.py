import copy
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from conformer_benchmark.config import load_optimizer
from conformer_benchmark.optim.factory import build_optimizer, effective_values, scheduler_target_steps, gradient_clip_override
from conformer_benchmark.optim.schedules import build_cosine_warmup

ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = ROOT / 'configs/optimizers'
HISTORY_500K = ROOT / 'configs/history/cosine_500000_zero'


def sequence(clamp, steps=90):
    parameter = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.SGD([parameter], lr=0.1)
    scheduler = build_cosine_warmup(opt, total_steps=30, warmup_steps=3, clamp_after_end=clamp)
    values = [opt.param_groups[0]['lr']]
    for _ in range(steps):
        opt.step()
        scheduler.step()
        values.append(opt.param_groups[0]['lr'])
    return values


def test_clamped_cosine_preserves_prefix_and_never_rebounds():
    old, new = sequence(False), sequence(True)
    assert old[:31] == new[:31]
    assert old[31] > 0
    assert new[30:] == [0.] * len(new[30:])
    assert new[3] == 0.1
    assert all(a >= b for a, b in zip(new[3:], new[4:]))


@pytest.mark.parametrize('resume_step', [1, 3, 15, 29, 30, 34])
def test_clamped_resume_state_is_exact(resume_step):
    def setup():
        p = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.SGD([p], lr=0.1)
        return opt, build_cosine_warmup(opt, total_steps=30, warmup_steps=3, clamp_after_end=True)
    first, sched = setup()
    for _ in range(resume_step):
        first.step(); sched.step()
    second, restored = setup()
    restored.load_state_dict(copy.deepcopy(sched.state_dict()))
    second.load_state_dict(copy.deepcopy(first.state_dict()))
    for _ in range(60):
        first.step(); sched.step(); second.step(); restored.step()
        assert first.param_groups[0]['lr'] == second.param_groups[0]['lr']


@pytest.mark.parametrize('name,warmup', [('adamw', 1999), ('nadamw', 9999)])
def test_optimizer_only_horizon_keeps_500k_endpoint_and_warmup(name, warmup):
    config = load_optimizer(HISTORY_500K / f'{name}.yaml')
    values = dict(effective_values(config), scheduler_target_steps=500000, clamp_cosine_after_end=True)
    bundle = build_optimizer(replace(config, values=values), [torch.nn.Parameter(torch.ones(1))],
                             target_steps=99999, allow_unfrozen=True)
    assert bundle.scheduler._milestones == [warmup]
    cosine = bundle.scheduler._schedulers[1]
    assert cosine.T_max == 500000 - warmup
    for step in [cosine.T_max, cosine.T_max + 1, cosine.T_max * 2, 10**9]:
        cosine.last_epoch = step
        assert cosine.get_lr() == [0.] and cosine._get_closed_form_lr() == [0.]


@pytest.mark.parametrize('name', ['nesterov', 'heavy_ball'])
def test_sgd_horizon_is_unchanged_and_rejects_cosine_override(name):
    config = load_optimizer(CONFIG_ROOT / f'{name}.yaml')
    assert scheduler_target_steps(config, 99999) == 99999
    assert gradient_clip_override(config, None) == (1.0 if name == 'nesterov' else None)
    values = dict(effective_values(config), scheduler_target_steps=500000, clamp_cosine_after_end=True)
    with pytest.raises(ValueError, match='limited'):
        scheduler_target_steps(replace(config, values=values), 99999)


def test_only_approved_clip_override_is_accepted():
    config = load_optimizer(CONFIG_ROOT / 'nesterov.yaml')
    values = dict(effective_values(config), gradient_clip_norm=1.0)
    assert gradient_clip_override(replace(config, values=values), None) == 1.0
    for invalid in [True, 0.1, 10., None, float('nan')]:
        with pytest.raises(ValueError):
            gradient_clip_override(replace(config, values=dict(values, gradient_clip_norm=invalid)), None)
