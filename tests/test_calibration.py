"""Calibrate against actual gradients and verify the saved weight reaches the training CLI."""
import json

import pytest
import torch

from ecsd.train import StepTerms, calibrate, parse_args, weight_for_grad_share


def test_calibration_reaches_the_requested_norm_share(monkeypatch, tmp_path):
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)

    def terms(*_args, **_kwargs):
        value = model.weight.square().reshape(1)
        return StepTerms(value, 0.1 * value)

    monkeypatch.setattr("ecsd.train.step_terms", terms)
    report = calibrate(None, model, None, None, None, None, iter([{}, {}]), "cpu", steps=2, target=0.15)
    assert report["aefd_per_demo"] == pytest.approx(0.1)
    assert report["weight"] == pytest.approx(1.764705882)
    # Fresh backward with the returned weight, rather than just re-evaluating the formula.
    fm, kd = terms().demo_row.mean(), terms().aefd_row.mean()
    fm_grad = torch.autograd.grad(fm, model.weight)[0].norm()
    kd_grad = torch.autograd.grad(report["weight"] * kd, model.weight)[0].norm()
    assert float(kd_grad / (fm_grad + kd_grad)) == pytest.approx(0.15)
    assert report["weighted_grad_share"] == pytest.approx(0.15)
    path = tmp_path / "grad_share.json"
    path.write_text(json.dumps(report))
    args = parse_args(["--init", "base", "--norm-stats", "stats",
                       "--data", "pairs", "--out", "run", "--steps", "10",
                       "--aefd-calibration", str(path)])
    assert args.aefd_weight == report["weight"]
    assert args.clean_fm_prob == pytest.approx(0.2)
    report["weight"] = 0.638
    path.write_text(json.dumps(report))
    with pytest.raises(SystemExit):
        parse_args(["--init", "base", "--norm-stats", "stats",
                    "--data", "pairs", "--out", "run", "--steps", "10",
                    "--aefd-calibration", str(path)])


@pytest.mark.parametrize(("ratio", "target"), [(0, 0.15), (-1, 0.15), (float("nan"), 0.15),
                                         (float("inf"), 0.15), (1, 0), (1, 1), (1, float("nan"))])
def test_invalid_gradient_calibrations_are_rejected(ratio, target):
    with pytest.raises(ValueError, match="gradient"):
        weight_for_grad_share(ratio, target)
