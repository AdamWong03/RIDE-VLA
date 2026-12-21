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

from aefd.ema import ModelEMA
from aefd.model import CAMERA_SLOTS, PAD_SLOT, Inputs
from aefd.optim import MasterWeightAdamW
from aefd.train import (
    AEFD_CAMERAS,
    _prepare_accumulation_buckets,
    build_reference_model,
    direct_step,
    lr_at,
    optimizer_ema_step,
    parse_args,
    rng_fingerprint,
    sd_row_loss,
    sd_weight,
    trainable_parameter_report,
)


class TextEncoder:
    def encode(self, text, *, add_bos=False):
        return ([1] if add_bos else []) + list(text.encode())


def test_accumulation_skips_alternate_reducers():
    def unexpected_rebuild():
        raise AssertionError("the Python reducer has no native buckets to rebuild")

    _prepare_accumulation_buckets(SimpleNamespace())
    _prepare_accumulation_buckets(SimpleNamespace(reducer=SimpleNamespace()))
    _prepare_accumulation_buckets(SimpleNamespace(
        _use_python_reducer=True, reducer=SimpleNamespace(_rebuild_buckets=unexpected_rebuild)))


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
    monkeypatch.setattr("aefd.model.make_tokenizer", lambda _: tokenizer)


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

def argv_for(arm: str = "aefd", **overrides) -> list[str]:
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
    assert args.arm == "aefd"
    assert args.fused_ema
    assert not parse_args([*argv_for(), "--no-fused-ema"]).fused_ema
    assert parse_args(argv_for(**{"--arm": None})).arm == "aefd"
    assert (args.steps, args.batch, args.accum) == (30_000, 64, 4)
    assert (args.lr, args.min_lr, args.warmup) == (5e-5, 3e-5, 1_000)
    assert (args.sd_start, args.sd_ramp, args.sd_lambda) == (2_000, 2_000, 0.07)
    assert (args.online_aug_prob, args.paraphrase_prob) == (0.6, 0.5)
    assert args.train_max_token_len == 48
    assert parse_args(argv_for("augfm")).sd_lambda == 0.0
    for bad in (argv_for("aefd", **{"--init": "/tmp/pi05_libero_jax2pt"}),
                argv_for("aefd", **{"--task-warmup": "10000"}),
                argv_for("aefd", **{"--sd-start": "30000"}),
                argv_for("aefd", **{"--sd-ramp": "0"}),
                argv_for("aefd", **{"--workers": "-1"}),
                ["--arm", "aefd"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_v3_parser_enables_single_factor_axes_and_forces_isolation():
    args = parse_args([*argv_for("paired_mse_v3"), "--pair-axes", "--perturbed-fm-weight", "0",
                       "--steps", "10000"])
    assert args.pair_axes
    assert args.sensor_aug_prob == 0.0
    assert args.perturbed_fm_weight == 0.0
    assert set(args.axis_probs) == {"camera", "sensor", "photometric", "language"}
    assert set(args.photometric_params) == {"brightness", "contrast", "saturation", "gamma"}

    explicit = parse_args([*argv_for("paired_msd_v3"), "--steps", "10000",
                           "--axis-probs", '{"camera": 1.0}'])
    assert explicit.pair_axes
    assert explicit.axis_probs == {"camera": 1.0, "sensor": 0.0, "photometric": 0.0, "language": 0.0}
    for bad in ([*argv_for("aefd"), "--pair-axes"],
                [*argv_for("paired_msd_v3"), "--perturbed-fm-weight", "1.5"],
                [*argv_for("paired_msd_v3"), "--axis-probs", "not-json"]):
        with pytest.raises(SystemExit):
            parse_args(bad)


# --------------------------------------------------------------------------- step and views

def test_zero_weight_and_augfm_skip_the_reference_and_return_zero_sd():
    inputs = make_inputs()
    for arm, weight in (("aefd", 0.0), ("augfm", 0.5)):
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


def test_aefd_replaces_only_both_camera_slots_with_the_unaltered_nominal_render():
    inputs = make_inputs()
    student, reference = Recorder(), Recorder()
    torch.manual_seed(0)
    terms = direct_step(student, reference, FakeModel(), inputs, batch(), "cpu",
                        arm="aefd", weight=0.07, online_aug_prob=1.0)
    student_obs = student.calls[0][0]
    teacher_obs = reference.calls[0][0]
    assert teacher_obs is not student_obs
    assert AEFD_CAMERAS == CAMERA_SLOTS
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

def test_reference_copies_base_without_shared_weights_or_random_draws():
    student = nn.Linear(4, 4)
    student.alias = student.weight
    before = rng_fingerprint()
    teacher = build_reference_model(student)
    assert before == rng_fingerprint()
    assert not teacher.training
    assert student.training
    assert teacher.weight is teacher.alias
    for source, target in zip(student.parameters(), teacher.parameters(), strict=True):
        assert torch.equal(source, target)
        assert source.data_ptr() != target.data_ptr()
        assert source.requires_grad
        assert not target.requires_grad


@pytest.mark.parametrize("fused", [False, True])
def test_optimizer_then_ema_then_reference_copy_order(fused):
    events = []

    class Optim:
        def step(self, *, mark=None):
            events.append("optim_step")

        def zero_grad(self, set_to_none=True):
            events.append("zero_grad")

    class Ema:
        def update(self, decay, *, reference, fused):
            events.append(("ema_update", decay, reference, fused))

    optimizer_ema_step(Optim(), Ema(), 0.999, reference_model="ref", reference_synced=True, fused_ema=fused)
    assert events == ["optim_step", "zero_grad", ("ema_update", 0.999, "ref", fused)]
    events.clear()
    optimizer_ema_step(Optim(), Ema(), 0.999, reference_model="ref", reference_synced=False, fused_ema=fused)
    assert events == ["optim_step", "zero_grad", ("ema_update", 0.999, None, fused)]
    events.clear()
    optimizer_ema_step(Optim(), Ema(), 0.999, reference_model=None, reference_synced=True, fused_ema=fused)
    assert events == ["optim_step", "zero_grad", ("ema_update", 0.999, None, fused)]


def test_optimizer_can_retain_zeroed_gradients_for_paired_diagnostics():
    student = nn.Linear(4, 2)
    optimizer = MasterWeightAdamW(student.parameters(), lr=0.1)
    ema = ModelEMA(student)
    student(torch.ones(1, 4)).sum().backward()
    grad = student.weight.grad
    optimizer_ema_step(optimizer, ema, 0.9, keep_grad_buffers=True)
    assert student.weight.grad is grad
    assert torch.count_nonzero(grad) == 0
    optimizer_ema_step(optimizer, ema, 0.9)
    assert student.weight.grad is None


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


# --------------------------------------------------------------------------- paired arms

def test_parser_forces_the_paired_protocol_contract_onto_new_arms():
    for arm in ("clean_fm", "pert_fm", "paired_fm", "paired_mse", "paired_msd"):
        args = parse_args(argv_for(arm))
        assert args.arm == arm
        assert args.online_aug_prob == 0.0
        assert args.paraphrase_prob == 1.0
    assert parse_args(argv_for("paired_msd")).sd_lambda == pytest.approx(0.07)
    assert parse_args(argv_for("paired_mse")).sd_lambda == pytest.approx(0.07)
    for arm in ("clean_fm", "pert_fm", "paired_fm"):
        assert parse_args(argv_for(arm)).sd_lambda == 0.0
    # the historical arms keep their defaults
    assert parse_args(argv_for("aefd")).online_aug_prob == 0.6
    assert parse_args(argv_for("aefd")).paraphrase_prob == 0.5
    with pytest.raises(SystemExit):
        parse_args(argv_for("paired_msd", **{"--sd-lambda": "0"}))


def test_v3_parser_defaults_match_the_camera_protocol():
    for arm in ("paired_fm_v3", "paired_mse_v3", "paired_msd_v3"):
        args = parse_args(argv_for(arm))
        assert (args.steps, args.batch, args.accum) == (30_000, 64, 3)
        assert (args.lr, args.min_lr, args.warmup) == (5e-5, 5e-6, 1_000)
        assert (args.sd_start, args.sd_ramp) == (0, 500)
        assert args.online_aug_prob == 0.0
        assert args.paraphrase_prob == 0.5
        assert args.sensor_aug_prob == 0.3
        assert args.packed_attention
        assert args.compact_vocab
        assert args.paired_sync == "reduce-scatter"
        assert args.save_every == 10_000
    assert parse_args(argv_for("paired_msd_v3")).sd_lambda == pytest.approx(0.10)
    assert parse_args(argv_for("paired_mse_v3")).sd_lambda == pytest.approx(0.10)
    assert parse_args(argv_for("paired_fm_v3")).sd_lambda == 0.0
    # Explicit overrides still win over the v3 defaults.
    args = parse_args(argv_for("paired_msd_v3", **{"--accum": "2", "--min-lr": "3e-5",
                                                  "--sensor-aug-prob": "0", "--paraphrase-prob": "1"}))
    assert (args.accum, args.min_lr) == (2, 3e-5)
    assert (args.sensor_aug_prob, args.paraphrase_prob) == (0.0, 1.0)
    for value in ("nan", "-0.1", "1.01"):
        with pytest.raises(SystemExit):
            parse_args(argv_for("paired_fm_v3", **{"--sensor-aug-prob": value}))
    with pytest.raises(SystemExit):
        parse_args(argv_for("paired_msd", **{"--sensor-aug-prob": "0.1"}))
    # Historical defaults are unchanged by the conditional parser defaults.
    assert parse_args(argv_for("paired_msd")).accum == 4


def test_v3_schedule_endpoints_are_one_based_without_changing_v2():
    args = parse_args(argv_for("paired_msd_v3"))
    assert lr_at(0, args) == pytest.approx(5e-8)
    assert lr_at(999, args) == pytest.approx(5e-5)
    assert lr_at(29_999, args) == pytest.approx(5e-6)
    assert lr_at(998, args) < lr_at(999, args) > lr_at(1_000, args)
    assert lr_at(29_998, args) > lr_at(29_999, args)
    for update, value in ((1, 0.0002), (250, 0.05), (500, 0.10), (30_000, 0.10)):
        assert sd_weight(update - 1, lam=args.sd_lambda, start=args.sd_start, ramp=args.sd_ramp) == pytest.approx(value)
    legacy = parse_args(argv_for("paired_msd"))
    assert lr_at(999, legacy) == legacy.lr * 1_000 / 1_001
    assert lr_at(1_000, legacy) == legacy.lr


def test_paired_fm_and_msd_step_gradients_reach_the_shared_model():
    inputs = make_inputs()
    inputs = Inputs(inputs.norm_stats, action_dim=32, max_token_len=200, discrete_state=False,
                    wrist_mask=True)
    raw = batch(rows=2)
    raw["images_clean"] = raw["images_clean"][:, :1]
    raw["images_perturbed"] = raw["images_perturbed"][:, :1]

    class TwoView(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.5))

        def forward(self, observation, x_t, time):
            feature = observation.images[CAMERA_SLOTS[0]].mean(dim=(1, 2, 3)).unsqueeze(-1)
            return x_t + self.weight * feature.unsqueeze(-1)

    from aefd.objective import paired_step

    for loss in ("mse", "msd"):
        model = TwoView()
        terms = paired_step(model, FakeModel(), inputs, raw, "cpu",
                            views=("clean", "perturbed"), paired_loss=loss, weight=0.07)
        (terms.fm_row.mean() + 0.07 * terms.sd_row.mean()).backward()
        assert model.weight.grad is not None
        assert torch.isfinite(model.weight.grad)
        assert model.weight.grad != 0
