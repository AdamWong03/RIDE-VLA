"""The direct-from-Base objective: flow terms, both losses and the SD schedule."""
from __future__ import annotations

import itertools

import pytest
import torch

from aefd.train import demo_row_loss, flow_terms, sd_row_loss, sd_weight, total_row_loss

B, H, A = 3, 10, 32


def randn(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_flow_terms_are_openpis_interpolant():
    actions, noise = randn(B, H, A, seed=1), randn(B, H, A, seed=2)
    time = torch.tensor([0.25, 0.5, 1.0])
    x_t, u_t = flow_terms(actions, noise, time)
    assert torch.allclose(u_t, noise - actions)
    torch.testing.assert_close(x_t[0], 0.25 * noise[0] + 0.75 * actions[0])
    torch.testing.assert_close(x_t[2], noise[2])


def test_sd_target_is_detached_and_supervises_only_seven_channels():
    student = randn(B, H, A, seed=3).requires_grad_(True)
    reference = randn(B, H, A, seed=4).requires_grad_(True)
    sd_row_loss(student, reference).mean().backward()
    assert student.grad is not None
    assert (student.grad != 0).any()
    assert torch.count_nonzero(student.grad[..., 7:]) == 0
    assert reference.grad is None


def test_fm_keeps_32_channels_while_sd_uses_seven():
    velocity_out, target, reference = randn(B, H, A, seed=9), randn(B, H, A, seed=10), randn(B, H, A, seed=11)
    assert demo_row_loss(velocity_out, target).shape == (B,)
    assert sd_row_loss(velocity_out, reference).shape == (B,)
    error = torch.zeros(B, H, A)
    error[:, 0, 0] = 1.0
    torch.testing.assert_close(sd_row_loss(error, torch.zeros(B, H, A)), torch.full((B,), 1 / (H * 7)))
    torch.testing.assert_close(demo_row_loss(error, torch.zeros(B, H, A)), torch.full((B,), 1 / (H * 32)))
    error[..., :7] = 0
    error[..., 7:] = 100
    assert torch.equal(sd_row_loss(error, torch.zeros_like(error)), torch.zeros(B))
    assert (demo_row_loss(error, torch.zeros_like(error)) > 0).all()


def test_sd_term_is_zero_when_decisions_agree_and_shift_invariant():
    velocity = randn(B, H, A, seed=5)
    assert torch.equal(sd_row_loss(velocity, velocity.clone()), torch.zeros(B))
    shift = randn(1, H, A, seed=8)
    torch.testing.assert_close(sd_row_loss(velocity + shift, velocity + shift),
                               torch.zeros(B))


def test_total_is_additive_with_the_configured_weight():
    demo, sd = torch.tensor([1.0, 2.0, 3.0]), torch.tensor([0.5, 0.5, 0.5])
    torch.testing.assert_close(total_row_loss(demo, sd, 0.0), demo)
    torch.testing.assert_close(total_row_loss(demo, sd, 0.2), demo + 0.2 * sd)


@pytest.mark.parametrize(("update", "expected"), [
    (2_000, 0.0),
    (2_001, 0.000035),
    (3_000, 0.035),
    (4_000, 0.07),
    (30_000, 0.07),
])
def test_sd_schedule_contract_coefficients(update, expected):
    """1-indexed optimizer update numbers from the direct-from-Base development brief."""
    assert sd_weight(update - 1, lam=0.07, start=2_000, ramp=2_000) == pytest.approx(expected)


def test_sd_schedule_is_monotone_and_zero_before_onset():
    values = [sd_weight(step, lam=0.07, start=2_000, ramp=2_000) for step in range(0, 30_000, 100)]
    assert all(value == 0.0 for value in values[:20])
    assert all(later >= earlier for earlier, later in itertools.pairwise(values))
    assert values[-1] == pytest.approx(0.07)
    assert sd_weight(10_000, lam=0.0, start=2_000, ramp=2_000) == 0.0
