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


@pytest.mark.parametrize(("override", "message"), [
    ({"teacher_ema_every": "20"}, "every 1"),
    ({"discrete_state": None}, None),
])
def test_the_continuous_mode_refuses_an_inexact_average(override, message):
    from tests.test_continuous_ema import base_argv
    from ecsd.train import parse_args

    argv = base_argv(**override) if "teacher_ema_every" in override else base_argv()
    if "teacher_ema_every" in override:
        with pytest.raises(SystemExit):
            parse_args(argv)
    else:
        parse_args(argv)   # the continuous contract runs with the state prompt off


def test_the_continuous_mode_refuses_a_finetuned_init():
    from tests.test_continuous_ema import base_argv
    from ecsd.train import parse_args

    with pytest.raises(SystemExit):
        parse_args(base_argv(**{"--init": "/tmp/pi05_libero_jax2pt"}))
