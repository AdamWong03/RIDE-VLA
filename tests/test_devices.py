"""The trainer's arithmetic on the device it will actually run on.

These are not duplicates of the CPU tests: they assert the properties that only a GPU can break
-- that the EMA shadow stays float32 while the forward copy is bf16, that the teacher holds no
graph, and that the losses keep their shape and their gradient through a bf16 forward.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from ecsd.train import (
    EmaTeacher,
    aefd_row_loss,
    aefd_weight,
    demo_row_loss,
    flow_terms,
    total_row_loss,
)
from tests.conftest import DEVICES

B, H, A = 4, 8, 32


class Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 4))
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight + self.bias


def tiny(device: str, dtype: torch.dtype = torch.float32) -> Tiny:
    return Tiny().to(device=device, dtype=dtype)


@pytest.mark.parametrize("device", DEVICES)
def test_ema_shadow_stays_float32_while_the_forward_copy_is_bf16(device):
    teacher = tiny(device, torch.bfloat16)
    ema = EmaTeacher(teacher)
    assert {p.dtype for p in ema.shadow} == {torch.float32}
    assert {p.dtype for p in ema.model.parameters()} == {torch.bfloat16}
    assert {p.device.type for p in ema.shadow} == {torch.device(device).type}

    student = tiny(device, torch.bfloat16)
    ema.update(student, 0.99)
    assert {p.dtype for p in ema.model.parameters()} == {torch.bfloat16}


@pytest.mark.parametrize("device", DEVICES)
def test_ema_update_is_the_definition_not_an_approximation(device):
    student, teacher = tiny(device), tiny(device)
    ema = EmaTeacher(teacher)
    before = [p.detach().clone() for p in teacher.parameters()]
    ema.update(student, 0.9)
    for start, shadow, after, new in zip(
        before, ema.shadow, teacher.parameters(), student.parameters(), strict=True
    ):
        torch.testing.assert_close(shadow, 0.9 * start.float() + 0.1 * new.detach().float(), rtol=0, atol=1e-6)
        torch.testing.assert_close(after, shadow, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_no_gradient_reaches_the_teacher(device):
    student, teacher = tiny(device), tiny(device)
    EmaTeacher(teacher)
    assert not any(p.requires_grad for p in teacher.parameters())
    student(torch.ones(2, 4, device=device)).pow(2).sum().backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert any(p.grad is not None for p in student.parameters())


@pytest.mark.parametrize("device", DEVICES)
def test_the_losses_keep_their_shape_and_their_gradient_on_device(device):
    generator = torch.Generator(device=device).manual_seed(0)
    actions = torch.randn(B, H, A, device=device, generator=generator)
    noise = torch.randn(B, H, A, device=device, generator=generator)
    time = torch.rand(B, device=device, generator=generator)

    x_t, u_t = flow_terms(actions, noise, time)
    assert x_t.shape == (B, H, A)
    assert u_t.shape == (B, H, A)
    assert x_t.dtype == torch.float32

    demo = demo_row_loss(x_t.requires_grad_(True), u_t)
    assert demo.shape == (B,)
    assert torch.isfinite(demo).all()

    teacher = torch.randn(B, H, A, device=device, generator=generator)
    cross = (teacher + torch.randn(B, H, A, device=device, generator=generator) * 0.1).requires_grad_(True)
    aefd = aefd_row_loss(cross, teacher)
    assert aefd.shape == (B,)
    assert torch.isfinite(aefd).all()

    combined = total_row_loss(demo, aefd, 0.2)
    assert combined.shape == (B,)
    combined.sum().backward()
    assert cross.grad is not None
    assert teacher.grad is None


@pytest.mark.parametrize("device", DEVICES)
def test_the_mixture_keeps_the_demo_scale_at_zero_weight(device):
    demo = torch.tensor([1.0, 2.0, 3.0], device=device)
    aefd = torch.tensor([100.0, 100.0, 100.0], device=device)
    torch.testing.assert_close(total_row_loss(demo, aefd, 0.0), demo)
    torch.testing.assert_close(total_row_loss(demo, aefd, 0.2), demo + 20.0)


def test_the_aefd_weight_ramps_to_its_target_and_starts_at_zero():
    assert aefd_weight(0) == pytest.approx(0.0)
    assert aefd_weight(500) == pytest.approx(0.1)
    assert aefd_weight(1000) == pytest.approx(0.2)
    assert aefd_weight(50_000) == pytest.approx(0.2)


def test_the_cards_are_visible_to_the_tests():
    if torch.cuda.is_available():
        assert "cuda" in DEVICES
        assert torch.cuda.device_count() >= 1
