"""The evaluation EMA: the update rule, the subset it averages, and that no step reaches a reference.

A tiny float32 (and one bfloat16) module stands in for pi0.5: the arithmetic under test is the
update rule, not the model.
"""
import copy

import safetensors.torch
import torch
from torch import nn

from ecsd.train import EmaTeacher, state_dict_for_ema


def module(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 3), nn.LayerNorm(3), nn.Linear(3, 2))


def student_and_teacher() -> tuple[nn.Module, nn.Module]:
    """One initialisation, two copies: the average starts where the student does."""
    student = module()
    return student, copy.deepcopy(student)


def test_update_is_decay_times_old_plus_one_minus_decay_times_new():
    student, teacher = student_and_teacher()
    ema = EmaTeacher(teacher)
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(1.5)
    old = [parameter.detach().clone() for parameter in teacher.parameters()]
    ema.update(student, 0.999)
    for before, after, new in zip(old, teacher.parameters(), student.parameters(), strict=True):
        torch.testing.assert_close(after, 0.999 * before + 0.001 * new.detach(), rtol=0, atol=1e-7)


def test_a_student_step_leaves_the_copy_bit_identical():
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


def test_no_gradient_reaches_the_average():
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
        torch.testing.assert_close(after, 0.81 * before + 0.19 * new.detach(), rtol=0, atol=1e-6)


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


def test_only_the_selected_parameters_are_averaged():
    """With the expert frozen there is nothing to average in it: its weights cannot move."""
    student, teacher = student_and_teacher()
    ema = EmaTeacher(teacher, only=lambda name: name.startswith("0."))
    assert ema.keys == ["0.weight", "0.bias"]
    assert len(ema.shadow) == 2
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(2.0)
    before = [parameter.detach().clone() for parameter in teacher.parameters()]
    ema.update(student, 0.5)
    for index, (start, after, new) in enumerate(zip(before, teacher.parameters(), student.parameters(), strict=True)):
        if index < 2:
            torch.testing.assert_close(after, 0.5 * start + 0.5 * new.detach(), rtol=0, atol=1e-7)
        else:
            assert torch.equal(start, after), f"parameter {index} was averaged but was not selected"


def test_a_frozen_reference_is_never_moved_by_an_optimizer_step():
    """docs §5.2 item 2: the distillation target and the saved average are two different objects.

    The reference is the checkpoint itself and must stay bit-identical for the whole run; only the
    evaluation EMA tracks the student. Sharing them would make the target drift, which is the
    failure the final method was designed to remove.
    """
    student, reference = student_and_teacher()
    reference.requires_grad_(False)
    frozen = [parameter.detach().clone() for parameter in reference.parameters()]
    start = [parameter.detach().clone() for parameter in student.parameters()]
    ema = EmaTeacher(copy.deepcopy(student))
    optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        student(torch.ones(2, 4)).pow(2).sum().backward()
        optimizer.step()
        ema.update(student, 0.9)
    for before, after in zip(frozen, reference.parameters(), strict=True):
        assert torch.equal(before, after)
    assert all(parameter.grad is None for parameter in reference.parameters())
    # ... while the saved average did follow the student, and is a lagging average, not a copy
    assert any(not torch.equal(shadow, before) for shadow, before in zip(ema.shadow, start, strict=True))
    assert any(not torch.equal(shadow, parameter.detach().float())
               for shadow, parameter in zip(ema.shadow, student.parameters(), strict=True))


def test_shadow_only_ema_builds_unshared_state_dict_with_tied_weights(tmp_path):
    """Rank-0 shadow-only EMA avoids a third bf16 copy while saving complete un-shared safetensors."""
    class TiedModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(4, 4, bias=False)
            self.head = nn.Linear(4, 4, bias=False)
            self.head.weight = self.embed.weight
            self.frozen = nn.Linear(4, 2, bias=False)

    torch.manual_seed(0)
    student = TiedModule().to(torch.bfloat16)
    student.frozen.weight.requires_grad_(False)
    init_embed = student.embed.weight.detach().float().clone()
    init_frozen = student.frozen.weight.detach().clone()

    ema = EmaTeacher(student, only=lambda name: not name.startswith("frozen."), shadow_only=True)
    assert ema.model is None
    assert ema.keys == ["embed.weight"]

    with torch.no_grad():
        student.embed.weight.copy_(student.embed.weight.float() + 2.0)
    ema.update(student, 0.5)

    state = state_dict_for_ema(ema, student)
    assert set(state) == {"embed.weight", "head.weight", "frozen.weight"}
    expected = (0.5 * init_embed + 0.5 * student.embed.weight.detach().float()).to(torch.bfloat16)
    assert torch.equal(state["embed.weight"], expected)
    assert torch.equal(state["head.weight"], expected)
    assert state["embed.weight"].data_ptr() != state["head.weight"].data_ptr()
    assert torch.equal(state["frozen.weight"], init_frozen)

    path = tmp_path / "model.safetensors"
    safetensors.torch.save_file(state, str(path), metadata={"format": "pt"})
    reloaded = safetensors.torch.load_file(str(path))
    assert set(reloaded) == {"embed.weight", "head.weight", "frozen.weight"}
    assert torch.equal(reloaded["head.weight"], expected)
