from dataclasses import replace

import pytest
import torch

from aefd import calibration
from aefd.flow import Observation
from aefd.objective import Batch, flow_terms, losses, sample_flow
from aefd.optim import Shards
from aefd.recipe import RECIPE
from aefd.smoke import smoke


def test_shared_coordinates_and_normalizations_are_exact():
    obs = Observation(torch.zeros(2, 2, 3, 1, 1), torch.zeros(2, 2), torch.ones(2, 2, dtype=torch.bool))
    y = torch.zeros(2, 10, 32)
    t = torch.tensor([0.2, 0.7])
    noise = torch.ones_like(y)
    x, target = flow_terms(y, noise, t)
    assert torch.equal(x, t[:, None, None].expand_as(x))
    assert torch.equal(target, noise)
    batch = Batch(obs, obs, y, torch.tensor([True, False]), torch.zeros(2, dtype=torch.bool))
    prediction = torch.full_like(y, 2, requires_grad=True)
    reference = torch.full_like(y, 4, requires_grad=True)
    calls = []

    def teacher(view, point, time):
        assert not torch.is_grad_enabled()
        calls.append((view is obs, point is x, time is t))
        return reference * 1.0

    def student(view, point, time):
        calls.append((view is obs, point is x, time is t))
        return prediction

    fm, sd = losses(student, teacher, batch, (x, t, target))
    assert calls == [(True, True, True)] * 2
    assert fm.item() == 1
    assert sd.item() == pytest.approx(4 / (2 * 0.7))
    (fm_grad,) = torch.autograd.grad(fm, prediction)
    torch.testing.assert_close(fm_grad, torch.full_like(fm_grad, 2 / (2 * 10 * 32)))
    sd.backward()
    assert not prediction.grad[0].any()
    assert not prediction.grad[1, :, 7:].any()
    assert prediction.grad[1, 0, 0].item() == pytest.approx(-4 / (2 * 10 * 7 * 0.7))
    assert reference.grad is None
    with pytest.raises(ValueError, match="teacher"):
        losses(student, teacher, replace(batch, teacher=None), (x, t, target))


def test_time_and_noise_distributions():
    actions = torch.zeros(30_000, 1, 1)
    x, time, noise = sample_flow(actions, torch.Generator().manual_seed(81))
    assert time.min() >= 0.001
    assert time.max() <= 1
    assert time.mean().item() == pytest.approx(0.001 + 0.999 * 1.5 / 2.5, abs=0.005)
    assert noise.std().item() == pytest.approx(1, abs=0.02)
    torch.testing.assert_close(x, time[:, None, None] * noise)


def test_calibration_uses_only_the_selected_parameters_and_makes_no_update():
    vlm = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    expert = torch.nn.Parameter(torch.tensor([100.0]))
    shards = Shards([vlm])
    fm = vlm.square().sum() + expert.square().sum()
    sd = vlm.square().sum() * 2 + expert.sum()
    torch.testing.assert_close(calibration.measure(shards, fm, sd), torch.tensor([10.0, 20.0]))
    assert calibration.grad_weight(10, 20) == 0.5
    torch.testing.assert_close(vlm, torch.tensor([3.0, 4.0]))
    assert expert.grad is None
    assert RECIPE.calibration_steps == 50


@pytest.mark.parametrize("sd", [0, -1, float("nan"), float("inf")])
def test_unidentifiable_weights_are_rejected(sd):
    with pytest.raises(ValueError, match="finite"):
        calibration.grad_weight(1, sd)


def test_synthetic_calibration_and_control_gradients():
    result = smoke(torch.device("cpu"))
    assert result["g1_g3_gradients_equal"]
    assert result["frozen"]
    assert result["weight"] > 0
    assert len({v["fm"] for v in result["first"].values()}) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")
def test_graph_replays_new_inputs_at_the_updated_weights():
    import copy

    from aefd.model import frozen_copy
    from aefd.optim import Optimizer
    from aefd.recipe import Arm
    from aefd.smoke import TinyPolicy, synthetic
    from aefd.step import Update

    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        student = TinyPolicy().to(device)
        eager = copy.deepcopy(student)
        teacher = frozen_copy(student)
        captured = Update(student, teacher, Shards(student.parameters()), 0.25)
        ordinary = Update(eager, teacher, Shards(eager.parameters()), 0.25)
        first, second = Optimizer(captured.shards), Optimizer(ordinary.shards)
        for step, (batch, point) in enumerate(synthetic(device, Arm.DIRECT_VEL, 6), 1):
            actual = captured(step, batch, point)
            expected = ordinary.backward(batch, point)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(captured.shards.grads, ordinary.shards.grads, rtol=0, atol=0)
            first.step(0.001)
            second.step(0.001)
        torch.testing.assert_close(first.master, second.master, rtol=0, atol=0)
        torch.testing.assert_close(first.ema, second.ema, rtol=0, atol=0)
    stream.synchronize()
