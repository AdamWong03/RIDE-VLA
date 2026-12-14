"""Bounded development controls: schedule semantics and matched initialization streams."""

import random

import numpy as np
import pytest
import torch
from torch import nn

from ecsd import train
from tests.test_continuous_ema import base_argv


def test_optional_stop_preserves_schedule_until_the_last_sd_update():
    settings = {"lam": 0.07, "task_warmup": 10000, "ramp": 2000}
    for step in (0, 9999, 10000, 11999, 15000, 19999):
        assert train.sd_weight(step, **settings, stop_step=20000) == train.sd_weight(step, **settings)
    assert train.sd_weight(19999, **settings, stop_step=20000) == 0.07
    for step in (20000, 29999):
        assert train.sd_weight(step, **settings, stop_step=20000) == 0
        assert train.sd_weight(step, **settings) == 0.07


@pytest.mark.parametrize("stop", [-1, 10000, 30000, 40000])
def test_stop_must_leave_both_a_distillation_window_and_fm_tail(stop):
    with pytest.raises(SystemExit):
        train.parse_args(base_argv(**{"--sd-stop-step": str(stop)}))


def test_stop_is_recorded_and_rejected_for_fm_only():
    args = train.parse_args(base_argv(**{"--sd-stop-step": "20000"}))
    assert train.training_state_contract(args)["sd_stop_step"] == "20000"
    assert train.parse_args(base_argv()).sd_stop_step == 0
    with pytest.raises(SystemExit):
        train.parse_args(base_argv(**{"--sd-stop-step": "20000", "--sd-target-share": "0"}))
    with pytest.raises(SystemExit):
        train.parse_args(base_argv(**{"--sd-stop-step": "20000", "--task-warmup": "0", "--official-data": None}))


def noisy_constructor(_config, _weights, device):
    random.random()
    np.random.rand(10)
    return nn.Linear(4, 2, device=device)


def test_extra_reference_load_does_not_change_a_warmup_training_trajectory(monkeypatch):
    monkeypatch.setattr(train, "build_model", noisy_constructor)

    def warmup(with_reference):
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        student = nn.Linear(4, 2)
        if with_reference:
            reference = train.build_reference_model(None, None, "cpu")
            assert isinstance(reference, nn.Linear)
        optim = torch.optim.AdamW(student.parameters(), lr=0.01)
        for _ in range(4):
            x, y = torch.randn(3, 4), torch.randn(3, 2)
            loss = (student(x) - y).square().mean()
            loss.backward()
            optim.step()
            optim.zero_grad()
        return student.state_dict(), torch.randn(5), np.random.rand(5), random.random()

    fm, sd = warmup(False), warmup(True)
    for name in fm[0]:
        assert torch.equal(fm[0][name], sd[0][name])
    assert torch.equal(fm[1], sd[1])
    np.testing.assert_array_equal(fm[2], sd[2])
    assert fm[3] == sd[3]


def test_failed_reference_load_also_restores_streams(monkeypatch):
    def fail(*args):
        noisy_constructor(*args)
        raise RuntimeError("load failed")

    monkeypatch.setattr(train, "build_model", fail)
    before = torch.get_rng_state().clone(), np.random.get_state(), random.getstate()
    with pytest.raises(RuntimeError, match="load failed"):
        train.build_reference_model(None, None, "cpu")
    assert torch.equal(torch.get_rng_state(), before[0])
    np.testing.assert_array_equal(np.random.get_state()[1], before[1][1])
    assert np.random.get_state()[2:] == before[1][2:]
    assert random.getstate() == before[2]
