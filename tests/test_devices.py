"""Device arithmetic for the direct-from-Base trainer (CPU and every visible GPU)."""
from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from aefd.ema import ModelEMA
from aefd.train import demo_row_loss, flow_terms, sd_row_loss, total_row_loss
from tests.conftest import DEVICES

B, H, A = 4, 10, 32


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
def test_ema_shadow_is_fp32_on_device_and_reference_copy_is_bf16(device):
    student = tiny(device, torch.bfloat16)
    reference = copy.deepcopy(student).requires_grad_(False)
    ema = ModelEMA(student)
    assert {shadow.dtype for shadow in ema.shadow} == {torch.float32}
    assert {shadow.device.type for shadow in ema.shadow} == {torch.device(device).type}
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(0.25)
    ema.update(0.999)
    ema.copy_into(reference)
    assert {parameter.dtype for parameter in reference.parameters()} == {torch.bfloat16}
    for target, shadow in zip(reference.parameters(), ema.shadow, strict=True):
        assert torch.equal(target, shadow.to(torch.bfloat16))


@pytest.mark.parametrize("device", DEVICES)
def test_losses_keep_shape_detachment_and_gradients_on_device(device):
    generator = torch.Generator(device=device).manual_seed(0)
    actions = torch.randn(B, H, A, device=device, generator=generator)
    noise = torch.randn(B, H, A, device=device, generator=generator)
    time = torch.rand(B, device=device, generator=generator)
    x_t, u_t = flow_terms(actions, noise, time)
    assert x_t.shape == u_t.shape == (B, H, A)
    assert x_t.dtype == torch.float32

    student = (x_t + torch.randn(B, H, A, device=device, generator=generator) * 0.1).requires_grad_(True)
    reference = (student.detach() + torch.randn(B, H, A, device=device, generator=generator) * 0.1).requires_grad_(True)
    demo = demo_row_loss(student, u_t)
    sd = sd_row_loss(student, reference)
    combined = total_row_loss(demo, sd, 0.07)
    assert demo.shape == sd.shape == (B,)
    combined.sum().backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()
    assert reference.grad is None
    assert torch.count_nonzero(student.grad[..., 7:])


@pytest.mark.parametrize("device", DEVICES)
def test_zero_weight_keeps_the_demo_scale(device):
    demo = torch.tensor([1.0, 2.0, 3.0], device=device)
    sd = torch.tensor([100.0, 100.0, 100.0], device=device)
    torch.testing.assert_close(total_row_loss(demo, sd, 0.0), demo)
    torch.testing.assert_close(total_row_loss(demo, sd, 0.2), demo + 20.0)


def test_the_cards_are_visible_to_the_tests():
    if torch.cuda.is_available():
        assert "cuda" in DEVICES
        assert torch.cuda.device_count() >= 1
