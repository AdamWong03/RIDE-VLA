"""Full-model FP32 EMA and its checkpoint state dict."""
from __future__ import annotations

import copy

import safetensors.torch
import torch
from torch import nn

from aefd.checkpoint import state_dict_for_ema, state_dict_for_saving
from aefd.ema import ModelEMA


def module(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 3), nn.LayerNorm(3), nn.Linear(3, 2))


def test_update_is_the_recurrence_once_per_step():
    student = module()
    ema = ModelEMA(student)
    before = [parameter.detach().clone().float() for parameter in student.parameters()]
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(1.5)
    ema.update(0.999)
    assert ema.updates == 1
    for start, shadow, new in zip(before, ema.shadow, student.parameters(), strict=True):
        torch.testing.assert_close(shadow, 0.999 * start + 0.001 * new.detach().float(), rtol=0, atol=1e-7)
    ema.update(0.9)
    assert ema.updates == 2


def test_float32_shadow_composes_an_bf16_student_without_rounding_away():
    student = module().to(torch.bfloat16)
    ema = ModelEMA(student)
    assert {shadow.dtype for shadow in ema.shadow} == {torch.float32}
    start = [shadow.clone() for shadow in ema.shadow]
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.copy_(parameter.float() + 0.5)
    decay, updates = 0.9995, 20
    for _ in range(updates):
        ema.update(decay)
    kept = decay**updates
    for before, shadow, new in zip(start, ema.shadow, student.parameters(), strict=True):
        expected = kept * before + (1 - kept) * new.detach().float()
        torch.testing.assert_close(shadow, expected, rtol=0, atol=1e-5)


def test_every_parameter_is_averaged_and_copy_into_casts_to_the_reference():
    class WithExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(2, 2))
            self.gemma_expert_proj = nn.Parameter(torch.zeros(2))

        def forward(self, x):
            return x @ self.weight

    student = WithExpert().to(torch.bfloat16)
    reference = copy.deepcopy(student).requires_grad_(False)
    ema = ModelEMA(student)
    assert set(ema.keys) == {"weight", "gemma_expert_proj"}
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(2.0)
    ema.update(0.5)
    ema.copy_into(reference)
    for name, target in reference.named_parameters():
        expected = dict(zip(ema.keys, ema.shadow, strict=True))[name].to(target.dtype)
        assert torch.equal(target, expected)
        assert target.dtype == torch.bfloat16
    assert all(parameter.grad is None for parameter in reference.parameters())


def test_tied_weight_state_dict_is_unshared_and_complete():
    class Tied(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(4, 4, bias=False)
            self.head = nn.Linear(4, 4, bias=False)
            self.head.weight = self.embed.weight
            self.extra = nn.Linear(4, 2, bias=False)

    torch.manual_seed(0)
    student = Tied().to(torch.bfloat16)
    ema = ModelEMA(student)
    with torch.no_grad():
        student.embed.weight.copy_(student.embed.weight.float() + 2.0)
    ema.update(0.5)
    state = state_dict_for_ema(ema, student)
    assert set(state) == {"embed.weight", "head.weight", "extra.weight"}
    assert state["embed.weight"].data_ptr() != state["head.weight"].data_ptr()
    assert torch.equal(state["embed.weight"], state["head.weight"])
    assert torch.equal(state["embed.weight"], ema.shadow[0].to(torch.bfloat16))
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "model.safetensors")
        safetensors.torch.save_file(state, path, metadata={"format": "pt"})
        reloaded = safetensors.torch.load_file(path)
    assert set(reloaded) == set(state)
    assert torch.equal(reloaded["head.weight"], state["embed.weight"])


def test_frozen_constant_parameters_keep_their_exact_initial_average():
    class Mixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.active = nn.Parameter(torch.tensor([1.0, 2.0]))
            self.frozen = nn.Parameter(torch.tensor([3.0]), requires_grad=False)

    model = Mixed()
    initial = model.frozen.detach().clone()
    ema = ModelEMA(model)
    with torch.no_grad():
        model.active.add_(2.0)
    for _ in range(100):
        ema.update(0.999)
    assert ema.keys == ["active"]
    assert len(ema.shadow) == 1
    assert torch.equal(state_dict_for_ema(ema, model)["frozen"], initial)
    reference = Mixed()
    ema.copy_into(reference)
    assert torch.equal(reference.frozen.detach(), initial)


def test_collected_cpu_shadows_preserve_aliases_and_frozen_parameters():
    student = nn.Module()
    student.embed = nn.Embedding(10, 3, dtype=torch.bfloat16)
    student.head = nn.Linear(3, 10, bias=False, dtype=torch.bfloat16)
    student.head.weight = student.embed.weight
    student.frozen = nn.Parameter(torch.ones(2), requires_grad=False)
    student.register_buffer("position", torch.arange(4))
    saved = torch.full_like(student.embed.weight, 0.25)
    state = state_dict_for_saving(student, shadows={"embed.weight": saved})
    assert state.keys() == student.state_dict().keys()
    assert torch.equal(state["embed.weight"], saved)
    assert torch.equal(state["head.weight"], saved)
    assert state["embed.weight"].data_ptr() != state["head.weight"].data_ptr()
    assert torch.equal(state["frozen"], student.frozen)
    assert torch.equal(state["position"], student.position)
    safetensors.torch.save(state)
