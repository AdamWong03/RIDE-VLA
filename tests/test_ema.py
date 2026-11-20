"""The clean teacher's EMA: the decay schedule, the update rule, and that no step reaches it.

A tiny float32 (and one bfloat16) module stands in for pi0.5: the arithmetic under test is the
update rule, not the model.
"""
import copy
import itertools

import pytest
import torch
from torch import nn

from ecsd.train import EmaTeacher, ema_decay


def module(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 3), nn.LayerNorm(3), nn.Linear(3, 2))


def student_and_teacher() -> tuple[nn.Module, nn.Module]:
    """One initialisation, two copies: the teacher starts as the student does."""
    student = module()
    return student, copy.deepcopy(student)


def test_decay_schedule_endpoints():
    assert ema_decay(0) == pytest.approx(0.99)
    assert ema_decay(5000) == pytest.approx(0.9995)
    # the ramp stops at its endpoint rather than growing past it
    assert ema_decay(5001) == pytest.approx(0.9995)
    assert ema_decay(30_000) == pytest.approx(0.9995)


def test_decay_schedule_is_monotone_and_linear():
    values = [ema_decay(step) for step in range(0, 5001, 25)]
    assert all(later >= earlier for earlier, later in itertools.pairwise(values))
    assert ema_decay(2500) == pytest.approx(0.99 + (0.9995 - 0.99) * 0.5)
    assert ema_decay(1250) == pytest.approx(0.99 + (0.9995 - 0.99) * 0.25)


def test_update_is_decay_times_old_plus_one_minus_decay_times_new():
    student, teacher = student_and_teacher()
    ema = EmaTeacher(teacher)
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(1.5)
    old = [parameter.detach().clone() for parameter in teacher.parameters()]
    ema.update(student, 0.99)
    for before, after, new in zip(old, teacher.parameters(), student.parameters(), strict=True):
        torch.testing.assert_close(after, 0.99 * before + 0.01 * new.detach(), rtol=0, atol=1e-7)


def test_a_student_step_leaves_the_teacher_bit_identical():
    student, teacher = student_and_teacher()
    ema = EmaTeacher(teacher)
    snapshot = [parameter.detach().clone() for parameter in teacher.parameters()]
    optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
    student(torch.ones(2, 4)).pow(2).sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for before, after in zip(snapshot, teacher.parameters(), strict=True):
        assert torch.equal(before, after)
    # ... and the EMA update is the only thing that moves it
    ema.update(student, 0.5)
    moved = [not torch.equal(before, after) for before, after in zip(snapshot, teacher.parameters(), strict=True)]
    assert any(moved)
    for before, after, new in zip(snapshot, teacher.parameters(), student.parameters(), strict=True):
        torch.testing.assert_close(after, 0.5 * before + 0.5 * new.detach(), rtol=0, atol=1e-7)


def test_no_gradient_reaches_the_teacher():
    student, teacher = student_and_teacher()
    EmaTeacher(teacher)
    assert not any(parameter.requires_grad for parameter in teacher.parameters())
    student(torch.ones(2, 4)).pow(2).sum().backward()
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert any(parameter.grad is not None for parameter in student.parameters())


def test_one_update_moves_every_parameter_once():
    """One update per optimizer step: two calls are two decays, not four."""
    student, teacher = student_and_teacher()
    ema = EmaTeacher(teacher)
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(1.0)
    old = [parameter.detach().clone() for parameter in teacher.parameters()]
    ema.update(student, 0.9)
    ema.update(student, 0.9)
    for before, after, new in zip(old, teacher.parameters(), student.parameters(), strict=True):
        expected = 0.81 * before + 0.19 * new.detach()
        torch.testing.assert_close(after, expected, rtol=0, atol=1e-6)


def test_the_average_is_kept_in_float32():
    """A bf16 average would round a (1-decay) step of 5e-4 away; the float32 shadow composes exactly."""
    student, teacher = student_and_teacher()
    student = student.to(torch.bfloat16)
    teacher = teacher.to(torch.bfloat16)
    ema = EmaTeacher(teacher)
    start = [shadow.clone() for shadow in ema.shadow]
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.copy_(parameter.float() + 0.5)
    decay, updates = 0.9995, 20
    for _ in range(updates):
        ema.update(student, decay)
    kept = decay**updates
    for before, shadow, new in zip(start, ema.shadow, student.parameters(), strict=True):
        expected = kept * before + (1 - kept) * new.detach().float()
        torch.testing.assert_close(shadow, expected, rtol=0, atol=1e-5)
