"""Training-distribution diagnostics: view errors, gradient geometry and RNG isolation."""
from __future__ import annotations

import math
import random

import numpy as np
import pytest
import torch
from torch import nn

from aefd.diagnostics import (
    PreparedBatch,
    _grad_norm,
    _paired_gradient_dot,
    gradient_geometry,
    preserved_rng,
    teacher_view_errors,
)
from aefd.objective import demo_row_loss, sd_row_loss


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunked_dot_and_fp32_norm_preserve_gradient_storage(dtype):
    model = nn.Linear(7, 5, dtype=dtype)
    fm = torch.arange(35, dtype=dtype).view_as(model.weight)
    sd = torch.arange(-15, 20, dtype=dtype).view_as(model.weight)
    before = sd.clone()
    model.weight.grad = sd
    expected = torch.dot(fm.float().flatten(), sd.float().flatten())
    assert _grad_norm(model.parameters()) == float(sd.float().square().sum().sqrt())
    saved = {"weight": fm.clone(), "bias": torch.ones_like(model.bias)}
    assert _paired_gradient_dot(model, saved, "cpu", chunk_elements=8) == float(expected)
    assert torch.equal(model.weight.grad, before)
    assert torch.equal(fm, saved["weight"])


def prepared(value: float = 0.0) -> list[PreparedBatch]:
    x_t = torch.zeros(2, 4, 32)
    return [PreparedBatch(x_t=x_t, u_t=torch.full_like(x_t, value), time=torch.zeros(2),
                          student_obs="student", reference_obs="nominal")]


class Scale(nn.Module):
    def __init__(self, weight: float):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(weight))

    def forward(self, _obs, x_t, _time):
        return x_t + self.weight


class Constant(nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, _obs, x_t, _time):
        return torch.full_like(x_t, self.value)


def test_teacher_view_errors_report_both_gaps():
    student = lambda obs, x_t, t: torch.ones_like(x_t)  # noqa: E731
    reference = lambda obs, x_t, t: torch.full_like(  # noqa: E731
        x_t, 2.0 if obs == "student" else 3.0)
    report = teacher_view_errors(student, reference, prepared(0.0), arm="aefd", device="cpu")
    assert report["student_perturbed"] == pytest.approx(1.0)
    assert report["teacher_perturbed"] == pytest.approx(4.0)
    assert report["teacher_nominal"] == pytest.approx(9.0)
    assert report["teacher_minus_student_perturbed"] == pytest.approx(3.0)
    assert report["teacher_view_gain"] == pytest.approx(4.0 - 9.0)
    same = teacher_view_errors(student, reference, prepared(0.0), arm="same_view", device="cpu")
    assert same["teacher_nominal"] == pytest.approx(4.0)
    assert same["teacher_view_gain"] == pytest.approx(0.0)
    assert report["scope"] == "training_distribution_diagnostic"


def test_gradient_geometry_reports_raw_and_weighted_norms_and_cosine():
    student = Scale(1.0)
    prepared_batches = prepared(2.0)
    report = gradient_geometry(student, student, Constant(3.0), prepared_batches, device="cpu",
                               weight=0.5, world=1)
    velocity = prepared_batches[0].x_t + student.weight
    fm_grad = torch.autograd.grad(demo_row_loss(velocity, prepared_batches[0].u_t).mean(),
                                  student.weight)[0]
    sd_grad = torch.autograd.grad(sd_row_loss(velocity, torch.full_like(velocity, 3.0)).mean(),
                                  student.weight)[0]
    fm_norm, sd_norm = abs(float(fm_grad)), abs(float(sd_grad))
    assert report["grad_norm_fm"] == pytest.approx(fm_norm)
    assert report["grad_norm_sd_raw"] == pytest.approx(sd_norm)
    assert report["grad_norm_sd_weighted"] == pytest.approx(0.5 * sd_norm)
    assert report["ratio_sd_raw_over_fm"] == pytest.approx(sd_norm / fm_norm)
    assert report["ratio_sd_weighted_over_fm"] == pytest.approx(0.5 * sd_norm / fm_norm)
    assert report["multiplier"] == pytest.approx(0.5)
    assert report["cosine_defined"] is True
    assert report["cosine"] == pytest.approx(1.0)
    assert report["reduction"] == "cross_rank_mean_before_norm_and_cosine"


def test_gradient_geometry_marks_zero_norm_cosine_undefined():
    class Unused(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))

        def forward(self, _obs, x_t, _time):
            return x_t + self.weight * 0.0

    report = gradient_geometry(Unused(), Unused(), Constant(2.0), prepared(0.0), device="cpu",
                               weight=0.07, world=1)
    assert report["grad_norm_fm"] == 0.0
    assert report["grad_norm_sd_raw"] == 0.0
    assert report["ratio_sd_raw_over_fm"] is None
    assert report["cosine"] is None
    assert report["cosine_defined"] is False


def _draw_noise_then_fail():
    with preserved_rng():
        torch.rand(5)
        np.random.rand(5)
        random.random()
        raise RuntimeError("boom")


def test_preserved_rng_restores_every_stream_even_on_failure():
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    before = (torch.get_rng_state().clone(), np.random.get_state(), random.getstate())
    with pytest.raises(RuntimeError, match="boom"):
        _draw_noise_then_fail()
    assert torch.equal(torch.get_rng_state(), before[0])
    np.testing.assert_array_equal(np.random.get_state()[1], before[1][1])
    assert random.getstate() == before[2]
    assert math.isfinite(random.random())


def test_run_diagnostics_prepares_one_effective_batch_and_restores_rng():
    from aefd.diagnostics import run_diagnostics

    class TinyStudent(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))

        def forward(self, obs, x_t, time):
            return x_t + self.weight

        def sample_noise(self, shape, device):
            return torch.full(shape, 0.5, device=device)

        def sample_time(self, rows, device):
            return torch.full((rows,), 0.5, device=device)

    class FakeInputs:
        def actions(self, batch, device):
            return torch.zeros(len(batch["prompt"]), 4, 32, device=device)

        def observation(self, view, *, image_key, device, augment=None):
            assert augment is None
            return (image_key, tuple(view["prompt"]))

    def batches():
        for _ in range(4):
            yield {"prompt": ["canonical"], "prompt_perturbed": ["rewrite"]}

    student = TinyStudent()
    torch.manual_seed(7)
    np.random.seed(7)
    random.seed(7)
    before = (torch.get_rng_state().clone(), np.random.get_state(), random.getstate())
    report = run_diagnostics(
        student=student, student_net=student, reference_net=Constant(2.0), model=student,
        inputs=FakeInputs(), batches=batches(), device="cpu", world=1, accum=2, arm="same_view",
        weight=0.07, online_aug_prob=0.0)
    assert set(report) == {"teacher", "gradient"}
    assert report["teacher"]["teacher_view_gain"] == pytest.approx(0.0)
    assert report["gradient"]["cosine_defined"] is True
    assert report["gradient"]["rows"] == 2
    assert torch.equal(torch.get_rng_state(), before[0])
    np.testing.assert_array_equal(np.random.get_state()[1], before[1][1])
    assert random.getstate() == before[2]
    assert all(parameter.grad is None for parameter in student.parameters())


def test_preserved_rng_restores_the_current_cuda_generator():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.cuda.manual_seed(11)
    before = torch.cuda.get_rng_state().clone()
    with preserved_rng():
        torch.randn(16, device="cuda")
    assert torch.equal(torch.cuda.get_rng_state(), before)
