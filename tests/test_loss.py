"""The objective: the two loss terms, the weight ramp, and what the AEFD term is allowed to do.

Pure tensor tests. A real pi0.5 is 3.6b parameters; what is under test here is the arithmetic the
trainer applies to the three velocities the model produces.
"""
import itertools

import pytest
import torch

from ecsd.train import (
    AEFD_WARMUP,
    AEFD_WEIGHT,
    StepTerms,
    aefd_row_loss,
    aefd_weight,
    demo_row_loss,
    flow_terms,
    step_metrics,
    total_row_loss,
)

B, H, A = 3, 8, 32


def randn(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_weight_ramp_endpoints():
    assert aefd_weight(0) == pytest.approx(0.0)
    assert aefd_weight(AEFD_WARMUP) == pytest.approx(AEFD_WEIGHT)
    assert aefd_weight(AEFD_WARMUP) == pytest.approx(0.2)
    # warmup over, the weight stays where it got to
    assert aefd_weight(30_000) == pytest.approx(AEFD_WEIGHT)


def test_weight_ramp_is_monotone_and_linear():
    values = [aefd_weight(step) for step in range(0, AEFD_WARMUP + 1, 10)]
    assert all(later >= earlier for earlier, later in itertools.pairwise(values))
    assert aefd_weight(AEFD_WARMUP // 2) == pytest.approx(AEFD_WEIGHT / 2)


def test_flow_terms_are_openpis_interpolant():
    actions, noise = randn(B, H, A, seed=1), randn(B, H, A, seed=2)
    time = torch.tensor([0.25, 0.5, 1.0])
    x_t, u_t = flow_terms(actions, noise, time)
    assert torch.allclose(u_t, noise - actions)
    torch.testing.assert_close(x_t[0], 0.25 * noise[0] + 0.75 * actions[0])
    torch.testing.assert_close(x_t[2], noise[2])  # t=1: pure noise, target eps - a


def test_the_aefd_target_carries_no_gradient():
    """The reference is the teacher's decision: the student may not move it."""
    cross = randn(B, H, A, seed=3).requires_grad_(True)
    teacher = randn(B, H, A, seed=4).requires_grad_(True)
    aefd_row_loss(cross, teacher).mean().backward()
    assert cross.grad is not None
    assert (cross.grad != 0).any()
    assert torch.count_nonzero(cross.grad[..., 7:]) == 0
    assert teacher.grad is None


def test_the_aefd_term_is_zero_when_the_two_decisions_agree():
    """Identical representations ... identical decisions: the term vanishes, it does not shrink to zero."""
    cross = randn(B, H, A, seed=5)
    assert torch.equal(aefd_row_loss(cross, cross.clone()), torch.zeros(B))


def test_the_aefd_term_is_anchored_by_its_own_distance():
    """It measures the decode gap and nothing else: a shift in both decodes is invisible."""
    cross = randn(B, H, A, seed=6)
    teacher = randn(B, H, A, seed=7)
    shift = randn(1, H, A, seed=8)
    torch.testing.assert_close(aefd_row_loss(cross + shift, teacher + shift), aefd_row_loss(cross, teacher))


def test_the_total_is_the_sum_not_a_mixture():
    """docs §1: ``L = L_FM + weight * L_AEFD``. The FM term keeps its own scale."""
    demo, aefd = torch.tensor([1.0, 2.0, 3.0]), torch.tensor([0.5, 0.5, 0.5])
    torch.testing.assert_close(total_row_loss(demo, aefd, 0.0), demo)
    torch.testing.assert_close(total_row_loss(demo, aefd, 0.2), demo + 0.2 * aefd)


def test_fm_keeps_32_channels_while_aefd_supervises_seven():
    """The control objective stays native; only physical channels define functional agreement."""
    velocity_out, target, teacher_out = randn(B, H, A, seed=9), randn(B, H, A, seed=10), randn(B, H, A, seed=11)
    assert demo_row_loss(velocity_out, target).shape == (B,)
    assert aefd_row_loss(velocity_out, teacher_out).shape == (B,)
    # One physical channel at one time step is wrong by 1.
    error = torch.zeros(B, H, A)
    error[:, 0, 0] = 1.0
    torch.testing.assert_close(aefd_row_loss(error, torch.zeros(B, H, A)), torch.full((B,), 1 / 56))
    torch.testing.assert_close(demo_row_loss(error, torch.zeros(B, H, A)), torch.full((B,), 1 / 256))
    error[..., :7] = 0
    error[..., 7:] = 100
    assert torch.equal(aefd_row_loss(error, torch.zeros_like(error)), torch.zeros(B))
    assert (demo_row_loss(error, torch.zeros_like(error)) > 0).all()


def test_step_metrics_report_both_terms_and_the_schedules():
    terms = StepTerms(demo_row=torch.tensor([1.0, 2.0, 3.0]), aefd_row=torch.tensor([0.5, 0.25, 0.75]),
                      padding_row=torch.tensor([2.0, 2.0, 2.0]))
    metrics = step_metrics(terms, weight=0.2, decay=0.9995)
    assert float(metrics["fm_demo"]) == pytest.approx(2.0)
    assert float(metrics["aefd"]) == pytest.approx(0.5)
    assert metrics["aefd_weight"] == 0.2
    assert metrics["ema_decay"] == 0.9995
    assert float(metrics["aefd_padding_mse"]) == pytest.approx(2.0)
