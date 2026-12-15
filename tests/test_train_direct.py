"""Direct-from-Base three-arm training: views, timing, RNG isolation and the contract."""
from __future__ import annotations

import copy
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from openpi.models.tokenizer import PaligemmaTokenizer
from torch import nn

from ecsd import train
from ecsd.ema import ModelEMA
from ecsd.model import CAMERA_SLOTS, PAD_SLOT, Inputs
from ecsd.train import (
    ECSD_CAMERAS,
    build_reference_model,
    direct_step,
    optimizer_ema_step,
    parse_args,
    rng_fingerprint,
    sd_row_loss,
    trainable_parameter_report,
)


class TextEncoder:
    def encode(self, text, *, add_bos=False):
        return ([1] if add_bos else []) + list(text.encode())


def make_inputs() -> Inputs:
    stats = {
        "state": SimpleNamespace(q01=-np.ones(8), q99=np.ones(8)),
        "actions": SimpleNamespace(q01=-np.ones(7), q99=np.ones(7)),
    }
    return Inputs(stats, action_dim=32, max_token_len=200, discrete_state=False)


@pytest.fixture(autouse=True)
def simple_tokenizer(monkeypatch):
    tokenizer = PaligemmaTokenizer.__new__(PaligemmaTokenizer)
    tokenizer._max_len = 200
    tokenizer._tokenizer = TextEncoder()
    monkeypatch.setattr("ecsd.model.make_tokenizer", lambda _: tokenizer)


def batch(rows: int = 2) -> dict:
    return {
        "images_clean": np.zeros((rows, 2, 3, 4, 4), dtype=np.uint8),
        "images_perturbed": np.full((rows, 2, 3, 4, 4), 200, dtype=np.uint8),
        "state": np.zeros((rows, 8), dtype=np.float32),
        "actions": np.zeros((rows, 4, 7), dtype=np.float32),
        "prompt": ["move the block"] * rows,
        "prompt_perturbed": ["shift the block"] * rows,
    }


class FakeModel:
    def __init__(self):
        self.noise_calls = 0
        self.time_calls = 0

    def sample_noise(self, shape, device):
        self.noise_calls += 1
        return torch.zeros(shape, device=device)

    def sample_time(self, rows, device):
        self.time_calls += 1
        return torch.full((rows,), 0.5, device=device)


class Recorder:
    def __init__(self, scale: float = 0.0):
        self.scale = scale
        self.calls = []

    def __call__(self, observation, x_t, time):
        self.calls.append((observation, x_t, time, torch.is_grad_enabled()))
        feature = observation.images[CAMERA_SLOTS[0]].mean(dim=(1, 2, 3))
        return x_t + feature[:, None, None] * self.scale


class FailReference:
    def __call__(self, *_args):
        raise AssertionError("the reference must not be called while SD is inactive")


class TinyVelocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1, bias=False)
        nn.init.ones_(self.linear.weight)

    def forward(self, observation, x_t, time):
        feature = observation.images[CAMERA_SLOTS[0]].mean(dim=(1, 2, 3)).unsqueeze(-1)
        return x_t + self.linear(feature).unsqueeze(-1)


# --------------------------------------------------------------------------- contract parser

def argv_for(arm: str = "ecsd", **overrides) -> list[str]:
    values = {
        "--arm": arm, "--init": "/tmp/pi05_base_jax2pt", "--norm-stats": "/tmp/stats.json",
        "--data": "/tmp/pairs_v2", "--paraphrase-file": "/tmp/bank.json", "--out": "/tmp/out",
    }
    values.update(overrides)
    flat: list[str] = []
    for key, value in values.items():
        if value is not None:
            flat += [key, str(value)]
    return flat


def test_parser_pins_the_direct_base_contract_and_refuses_legacy_modes():
    args = parse_args(argv_for())
    assert (args.steps, args.batch, args.accum) == (30_000, 64, 4)
    assert (args.lr, args.min_lr, args.warmup) == (5e-5, 3e-5, 1_000)
    assert (args.sd_start, args.sd_ramp, args.sd_lambda) == (2_000, 2_000, 0.07)
    assert (args.online_aug_prob, args.paraphrase_prob) == (0.6, 0.5)
    assert args.train_max_token_len == 48
    assert parse_args(argv_for("augfm")).sd_lambda == 0.0
    for bad in (argv_for("ecsd", **{"--init": "/tmp/pi05_libero_jax2pt"}),
                argv_for("ecsd", **{"--task-warmup": "10000"}),
                argv_for("ecsd", **{"--sd-start": "30000"}),
                argv_for("ecsd", **{"--sd-ramp": "0"}),
                ["--arm", "ecsd"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


# --------------------------------------------------------------------------- step and views

def test_zero_weight_and_augfm_skip_the_reference_and_return_zero_sd():
    inputs = make_inputs()
    for arm, weight in (("ecsd", 0.0), ("augfm", 0.5)):
        model = FakeModel()
        terms = direct_step(Recorder(), FailReference(), model, inputs, batch(), "cpu",
                            arm=arm, weight=weight, online_aug_prob=0.0)
        assert terms.reference_forward is False
        assert torch.equal(terms.sd_row, torch.zeros(2))
        assert not terms.sd_row.requires_grad
        assert terms.demo_row.shape == (2,)
        assert (model.noise_calls, model.time_calls) == (1, 1)


def test_same_view_passes_the_identical_student_observation_and_flow():
    inputs = make_inputs()
    student, reference = Recorder(), Recorder()
    terms = direct_step(student, reference, FakeModel(), inputs, batch(), "cpu",
                        arm="same_view", weight=0.07, online_aug_prob=0.0)
    assert terms.reference_forward is True
    student_obs, student_x, student_t, _ = student.calls[0]
    reference_obs, reference_x, reference_t, grad_enabled = reference.calls[0]
    assert reference_obs is student_obs
    assert torch.equal(reference_x, student_x)
    assert torch.equal(reference_t, student_t)
    assert grad_enabled is False
    assert torch.equal(terms.sd_row, torch.zeros(2))


def test_ecsd_replaces_only_both_camera_slots_with_the_unaltered_nominal_render():
    inputs = make_inputs()
    student, reference = Recorder(), Recorder()
    torch.manual_seed(0)
    terms = direct_step(student, reference, FakeModel(), inputs, batch(), "cpu",
                        arm="ecsd", weight=0.07, online_aug_prob=1.0)
    student_obs = student.calls[0][0]
    teacher_obs = reference.calls[0][0]
    assert teacher_obs is not student_obs
    assert ECSD_CAMERAS == CAMERA_SLOTS
    for slot in CAMERA_SLOTS:
        assert torch.equal(teacher_obs.images[slot], torch.full_like(teacher_obs.images[slot], -1.0))
        assert not torch.equal(student_obs.images[slot], teacher_obs.images[slot])
    assert torch.count_nonzero(teacher_obs.images[PAD_SLOT]) == 0
    assert torch.equal(student_obs.state, teacher_obs.state)
    assert torch.equal(student_obs.tokenized_prompt, teacher_obs.tokenized_prompt)
    assert teacher_obs.tokenized_prompt is student_obs.tokenized_prompt
    assert teacher_obs.tokenized_prompt_mask is student_obs.tokenized_prompt_mask
    for key in student_obs.image_masks:
        assert torch.equal(student_obs.image_masks[key], teacher_obs.image_masks[key])
    assert terms.reference_forward is True


def test_same_view_sd_gradient_is_zero_at_identical_initialisation():
    inputs = make_inputs()
    student = TinyVelocity()
    reference = copy.deepcopy(student).requires_grad_(False)
    terms = direct_step(student, reference, FakeModel(), inputs, batch(), "cpu",
                        arm="same_view", weight=0.07, online_aug_prob=0.0)
    assert torch.equal(terms.sd_row, torch.zeros(2))
    terms.sd_row.mean().backward()
    grad = student.linear.weight.grad
    assert grad is None or torch.count_nonzero(grad) == 0


def test_sd_target_is_detached_in_the_step():
    student = TinyVelocity()
    reference = TinyVelocity()
    reference.linear.weight.requires_grad_(True)
    terms = direct_step(student, reference.eval(), FakeModel(), make_inputs(), batch(), "cpu",
                        arm="same_view", weight=0.07, online_aug_prob=0.0)
    assert terms.sd_row.requires_grad
    assert reference.linear.weight.grad is None


# --------------------------------------------------------------------------- RNG, EMA and setup

def noisy_constructor(_config, _weights, device):
    random.random()
    np.random.rand(10)
    torch.rand(10)
    return nn.Linear(4, 2, device=device)


def test_reference_construction_does_not_move_any_random_stream(monkeypatch):
    monkeypatch.setattr(train, "build_model", noisy_constructor)

    def run(with_reference):
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        student = nn.Linear(4, 2)
        if with_reference:
            assert isinstance(build_reference_model(None, None, "cpu"), nn.Linear)
        optim = torch.optim.SGD(student.parameters(), lr=0.01)
        for _ in range(4):
            loss = (student(torch.randn(3, 4)) - torch.randn(3, 2)).pow(2).mean()
            loss.backward()
            optim.step()
            optim.zero_grad(set_to_none=True)
        return student.state_dict(), torch.randn(5), np.random.rand(5), random.random()

    plain, with_reference = run(False), run(True)
    for name in plain[0]:
        assert torch.equal(plain[0][name], with_reference[0][name])
    assert torch.equal(plain[1], with_reference[1])
    np.testing.assert_array_equal(plain[2], with_reference[2])
    assert plain[3] == with_reference[3]


def test_failed_reference_construction_also_restores_streams(monkeypatch):
    def fail(*args):
        noisy_constructor(*args)
        raise RuntimeError("load failed")

    monkeypatch.setattr(train, "build_model", fail)
    before = torch.get_rng_state().clone(), np.random.get_state(), random.getstate()
    with pytest.raises(RuntimeError, match="load failed"):
        build_reference_model(None, None, "cpu")
    assert torch.equal(torch.get_rng_state(), before[0])
    np.testing.assert_array_equal(np.random.get_state()[1], before[1][1])
    assert np.random.get_state()[2:] == before[1][2:]
    assert random.getstate() == before[2]


def test_optimizer_then_ema_then_reference_copy_order():
    events = []

    class Optim:
        def step(self):
            events.append("optim_step")

        def zero_grad(self, set_to_none=True):
            events.append("zero_grad")

    class Ema:
        def update(self, decay):
            events.append(("ema_update", decay))

        def copy_into(self, model):
            events.append(("copy", model))

    optimizer_ema_step(Optim(), Ema(), 0.999, reference_model="ref", reference_synced=True)
    assert events == ["optim_step", "zero_grad", ("ema_update", 0.999), ("copy", "ref")]
    events.clear()
    optimizer_ema_step(Optim(), Ema(), 0.999, reference_model="ref", reference_synced=False)
    assert events == ["optim_step", "zero_grad", ("ema_update", 0.999)]
    events.clear()
    optimizer_ema_step(Optim(), Ema(), 0.999, reference_model=None, reference_synced=True)
    assert events == ["optim_step", "zero_grad", ("ema_update", 0.999)]


def test_reference_is_copied_only_once_the_ema_has_reached_the_activation_step():
    student = nn.Linear(2, 2)
    ema = ModelEMA(student)
    reference = copy.deepcopy(student).requires_grad_(False)
    start = [parameter.detach().clone() for parameter in reference.parameters()]
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(1.0)
    # 2000 updates advance the shadow every time, without touching the reference
    for _ in range(2000):
        ema.update(0.999)
    assert all(torch.equal(before, after) for before, after in zip(start, reference.parameters(), strict=True))
    ema.copy_into(reference)
    for target, shadow in zip(reference.parameters(), ema.shadow, strict=True):
        assert torch.equal(target, shadow.to(target.dtype))


def test_trainable_parameter_report_requires_both_towers():
    class TwoTowers(nn.Module):
        def __init__(self):
            super().__init__()
            self.vlm = nn.Linear(2, 2)
            self.gemma_expert_proj = nn.Parameter(torch.zeros(3))

    model = TwoTowers()
    assert trainable_parameter_report(model)["action_expert"] == 3
    assert trainable_parameter_report(model)["vlm"] == 6
    model.gemma_expert_proj.requires_grad_(False)
    with pytest.raises(RuntimeError, match="frozen"):
        trainable_parameter_report(model)
    frozen = [name for name, parameter in model.named_parameters() if not parameter.requires_grad]
    with pytest.raises(RuntimeError, match="parameter partition"):
        trainable_parameter_report(model, frozen)


def test_rng_fingerprint_is_stable_and_does_not_consume_randomness():
    torch.manual_seed(3)
    np.random.seed(3)
    random.seed(3)
    before = (torch.get_rng_state().clone(), np.random.get_state(), random.getstate())
    first = rng_fingerprint()
    second = rng_fingerprint()
    assert first == second
    assert len(first) == 16
    assert torch.equal(torch.get_rng_state(), before[0])
    np.testing.assert_array_equal(np.random.get_state()[1], before[1][1])
    assert random.getstate() == before[2]
    torch.rand(1)
    assert rng_fingerprint() != first


def test_sd_loss_ignores_non_action_channel_differences():
    student = torch.zeros(2, 4, 32)
    reference = torch.zeros(2, 4, 32)
    reference[..., 7:] = 100.0
    assert torch.equal(sd_row_loss(student, reference), torch.zeros(2))
