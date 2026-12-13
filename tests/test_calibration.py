"""Calibrate against actual gradients and verify the saved weight reaches the training CLI."""
import json

import pytest
import torch

from ecsd.train import StepTerms, calibrate, parse_args, weight_for_grad_share

ARGS = ["--init", "base", "--norm-stats", "stats", "--data", "pairs", "--out", "run", "--steps", "10"]


def report(tmp_path, **overrides) -> str:
    """A calibration report as the trainer writes it, with the fields the CLI checks."""
    body = {"steps": 50, "demo_grad_norm_mean": 1.0, "aefd_grad_norm_mean": 0.1, "aefd_per_demo": 0.1,
            "target_share": 0.5, "weight": weight_for_grad_share(0.1, 0.5), "weighted_grad_share": 0.5,
            "loss": "fm_plus_weight_aefd", "aefd_channels": 7, "clean_fm_prob": 0.3,
            "gradient_scope": "vlm_trainable_parameters_global_batch",
            "freeze_expert": True, "teacher_mode": "frozen", "distill_mode": "shared_output",
            "online_aug_prob": 0.6, "paraphrase_prob": 0.0}
    body |= overrides
    path = tmp_path / "grad_share.json"
    path.write_text(json.dumps(body))
    return str(path)


def test_calibration_reaches_the_requested_norm_share(monkeypatch, tmp_path):
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)

    def terms(*_args, **_kwargs):
        value = model.weight.square().reshape(1)
        return StepTerms(value, 0.1 * value, torch.zeros(1, dtype=torch.bool))

    monkeypatch.setattr("ecsd.train.step_terms", terms)
    report_body = calibrate(None, None, model, None, iter([{}, {}]), "cpu", parameters=[model.weight],
                            steps=2, target=0.15, clean_fm_prob=0.3)
    assert report_body["aefd_per_demo"] == pytest.approx(0.1)
    assert report_body["weight"] == pytest.approx(1.764705882)
    assert report_body["gradient_scope"] == "vlm_trainable_parameters_global_batch"
    assert report_body["clean_fm_prob"] == 0.3
    # Fresh backward with the returned weight, rather than just re-evaluating the formula.
    fm, kd = terms().demo_row.mean(), terms().aefd_row.mean()
    fm_grad = torch.autograd.grad(fm, model.weight)[0].norm()
    kd_grad = torch.autograd.grad(report_body["weight"] * kd, model.weight)[0].norm()
    assert float(kd_grad / (fm_grad + kd_grad)) == pytest.approx(0.15)
    assert report_body["weighted_grad_share"] == pytest.approx(0.15)


def test_the_calibrated_weight_reaches_the_training_cli(tmp_path):
    path = report(tmp_path)
    args = parse_args([*ARGS, "--aefd-calibration", path])
    assert args.aefd_weight == pytest.approx(weight_for_grad_share(0.1, 0.5))
    assert args.clean_fm_prob == pytest.approx(0.3)
    assert args.freeze_expert is True


@pytest.mark.parametrize(("overrides", "message"), [
    ({"weight": 0.638}, "disagrees"),
    ({"aefd_channels": 32}, "7-channel"),
    ({"loss": "cross_expert_aefd"}, "7-channel"),
    ({"freeze_expert": False}, "freeze-expert"),
    ({"clean_fm_prob": 0.2}, "clean-fm-prob"),
    ({"online_aug_prob": 0.2}, "online-aug-prob"),
    ({"paraphrase_prob": 0.5}, "paraphrase-prob"),
])
def test_a_report_measured_for_another_run_is_refused(tmp_path, overrides, message):
    """A weight is a measurement of *these* gradients: the expert and the clean mix decide it."""
    path = report(tmp_path, **overrides)
    with pytest.raises(SystemExit):
        parse_args([*ARGS, "--aefd-calibration", path])


def test_the_objective_must_be_stated(tmp_path):
    with pytest.raises(SystemExit):
        parse_args(ARGS)
    with pytest.raises(SystemExit):
        parse_args([*ARGS, "--aefd-weight", "0.35", "--aefd-calibration", report(tmp_path)])
    # a calibration run states neither: it measures the ratio the weight comes from
    assert parse_args([*ARGS, "--calibrate-grad-share", "5"]).aefd_weight is None
    with pytest.raises(SystemExit):
        parse_args([*ARGS, "--calibrate-grad-share", "5", "--aefd-weight", "0"])


@pytest.mark.parametrize(("ratio", "target"), [(0, 0.5), (-1, 0.5), (float("nan"), 0.5),
                                               (float("inf"), 0.5), (1, 0), (1, 1), (1, float("nan"))])
def test_invalid_gradient_calibrations_are_rejected(ratio, target):
    with pytest.raises(ValueError, match="gradient"):
        weight_for_grad_share(ratio, target)


def test_an_effective_batch_accumulates_its_microbatches(monkeypatch):
    """The ratio has to be measured at the batch a step is taken with, not at one microbatch of it.

    With ``--accum 4`` an optimizer step averages four microbatches; measuring the two norms on a
    single one of them would report a ratio over a quarter of the rows the run actually averages,
    while the report still said ``batch 64, accum 4``.
    """
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)

    def terms(*_args, **_kwargs):
        value = model.weight.square().reshape(1)
        return StepTerms(value, 0.1 * value, torch.zeros(1, dtype=torch.bool))

    monkeypatch.setattr("ecsd.train.step_terms", terms)
    pulled = []

    def batches():
        while True:
            pulled.append(1)
            yield {}

    body = calibrate(None, None, model, None, batches(), "cpu", parameters=[model.weight],
                     steps=2, target=0.2, clean_fm_prob=0.0, accum=4,
                     full_parameters=[model.weight])
    assert len(pulled) == 2 * 4, "one effective batch is four microbatches, shared by both losses"
    assert body["accum"] == 4
    # the same four microbatches feed both losses, so the ratio is unchanged by accumulation here
    assert body["aefd_per_demo"] == pytest.approx(0.1)
    assert body["full_scope"] == "all_trainable_parameters_global_batch"
    assert body["full_demo_grad_norm_mean"] == pytest.approx(body["demo_grad_norm_mean"])


def test_calibration_replays_the_same_student_view(monkeypatch):
    """F2: the FM and SD norms have to sit on the same rows under the same augmentation.

    Sharing only the flow draw left ``step_terms`` free to draw a second online augmentation, so
    the two gradients were measured on different student inputs.
    """
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    model.sample_noise = lambda shape, device: torch.zeros(shape)
    model.sample_time = lambda rows, device: torch.zeros(rows)

    class FakeInputs:
        def actions(self, batch, device):
            return torch.zeros(1, 10, 7)

    calls = []

    def terms(*_args, clean_mask=None, augmentation=None, **_kwargs):
        calls.append((clean_mask, augmentation))
        value = model.weight.square().reshape(1)
        return StepTerms(value, 0.1 * value, torch.zeros(1, dtype=torch.bool))

    monkeypatch.setattr("ecsd.train.step_terms", terms)
    batches = iter([{"prompt": ["open the drawer"]}, {"prompt": ["open the drawer"]}])
    calibrate(None, None, model, FakeInputs(), batches, "cpu", parameters=[model.weight],
              steps=1, target=0.2, clean_fm_prob=0.0, online_aug_prob=1.0, accum=2)

    # call order: demo micro 0, demo micro 1, aefd micro 0, aefd micro 1
    assert len(calls) == 4
    assert calls[0][0] is calls[2][0], "the clean mask was re-drawn for the SD pass"
    assert calls[1][0] is calls[3][0], "the clean mask was re-drawn for the SD pass"
    assert calls[0][1] is calls[2][1], "the augmentation was re-drawn for the SD pass"
    assert calls[1][1] is calls[3][1], "the augmentation was re-drawn for the SD pass"
    assert calls[0][1] is not calls[1][1], "each microbatch must have its own augmentation draw"
    assert calls[0][0].dtype == torch.bool
    assert calls[0][0].device.type == "cpu"
    # An identical mask object used to resample all brightness, jitter and noise values
    # on every call. Compare the actual augmented pixels and perturb the global RNG in between.
    pixels = torch.linspace(-0.8, 0.8, 2 * 3 * 8 * 8).reshape(1, 2, 3, 8, 8)
    first = [aug(pixels) for _, aug in calls[:2]]
    torch.rand(11)
    second = [aug(pixels) for _, aug in calls[2:]]
    assert not torch.equal(first[0], pixels)
    assert not torch.equal(first[0], first[1])
    for demo, sd in zip(first, second, strict=True):
        assert torch.equal(demo, sd)


@pytest.mark.parametrize(("override", "message"), [
    ({"--teacher-ema-every": "20"}, "every 1"),
    ({"--teacher-ema-dtype": "fp16"}, "fp32"),
    ({"--teacher-ema-decay": "0.99"}, "0.999"),
    ({"--ema": "0.9995"}, "0.999"),
])
def test_the_continuous_mode_refuses_an_inexact_average(override, message, capsys):
    """F6: the flag has to reach the parser, and the parser has to reject it for the right reason.

    The previous version passed ``teacher_ema_every`` (no dashes) to ``base_argv``, which became two
    stray positionals; argparse raised "unrecognized arguments" and the test passed without ever
    exercising the every-guard.
    """
    from ecsd.train import parse_args
    from tests.test_continuous_ema import base_argv

    with pytest.raises(SystemExit) as raised:
        parse_args(base_argv(**override))
    assert raised.value.code == 2
    assert message in capsys.readouterr().err


def test_the_continuous_mode_refuses_the_state_prompt(capsys):
    from ecsd.train import parse_args
    from tests.test_continuous_ema import base_argv

    with pytest.raises(SystemExit) as raised:
        parse_args([*base_argv(), "--discrete-state"])
    assert raised.value.code == 2
    assert "state prompt" in capsys.readouterr().err


def test_the_continuous_mode_refuses_a_finetuned_init():
    from ecsd.train import parse_args
    from tests.test_continuous_ema import base_argv

    with pytest.raises(SystemExit):
        parse_args(base_argv(**{"--init": "/tmp/pi05_libero_jax2pt"}))
