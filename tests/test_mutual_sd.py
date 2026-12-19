"""Demonstration-guided mutual self-distillation: loss algebra, paired step and views."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from openpi.models.tokenizer import PaligemmaTokenizer
from torch import nn

from aefd.arms import ARMS, arm_spec
from aefd.model import CAMERA_SLOTS, PAD_SLOT, WRIST_SLOT, Inputs
from aefd.objective import (
    bidirectional_mse_row,
    demo_row_loss,
    mutual_sd_terms,
    paired_step,
)


class TextEncoder:
    def encode(self, text, *, add_bos=False):
        return ([1] if add_bos else []) + list(text.encode())


@pytest.fixture(autouse=True)
def simple_tokenizer(monkeypatch):
    tokenizer = PaligemmaTokenizer.__new__(PaligemmaTokenizer)
    tokenizer._max_len = 200
    tokenizer._tokenizer = TextEncoder()
    monkeypatch.setattr("aefd.model.make_tokenizer", lambda _: tokenizer)


def make_inputs(*, wrist_mask: bool = False) -> Inputs:
    stats = {
        "state": SimpleNamespace(q01=-np.ones(8), q99=np.ones(8)),
        "actions": SimpleNamespace(q01=-np.ones(7), q99=np.ones(7)),
    }
    return Inputs(stats, action_dim=32, max_token_len=200, discrete_state=False,
                  wrist_mask=wrist_mask)


def batch(rows: int = 2, *, cameras: int = 2) -> dict:
    clean = np.full((rows, cameras, 3, 4, 4), 10, dtype=np.uint8)
    perturbed = np.full((rows, cameras, 3, 4, 4), 210, dtype=np.uint8)
    return {
        "images_clean": clean,
        "images_perturbed": perturbed,
        "state": np.zeros((rows, 8), dtype=np.float32),
        "actions": np.zeros((rows, 4, 7), dtype=np.float32),
        "prompt": ["move the block"] * rows,
        "prompt_perturbed": ["shift the block"] * rows,
    }


class FakeModel:
    def __init__(self):
        self.noise_calls = 0
        self.time_calls = 0

    def sample_noise(self, shape, device):
        self.noise_calls += 1
        return torch.full(shape, 0.25, device=device)

    def sample_time(self, rows, device):
        self.time_calls += 1
        return torch.full((rows,), 0.5, device=device)


class ViewVelocity(nn.Module):
    """Tiny shared-parameter model whose velocity depends on the agent-view pixels."""

    def __init__(self, scale: float = 0.5):
        super().__init__()
        self.scale = scale
        self.calls: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        self.linear = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.linear.weight, 0.01)

    def forward(self, observation, x_t, time):
        assert torch.is_grad_enabled()
        self.calls.append((x_t.shape[0], x_t, time))
        feature = observation.images[CAMERA_SLOTS[0]].mean(dim=(1, 2, 3)).unsqueeze(-1)
        return x_t + self.scale * self.linear(feature).unsqueeze(-1)


# --------------------------------------------------------------------------- loss algebra

def test_two_dimensional_example_uses_the_projection_weight():
    """Doc example: c=(1,0), p=(0,2), u=(0,0) -> w=0.2, gap=2.5, sd=5.0."""
    c = torch.tensor([[[1.0, 0.0]]], requires_grad=True)
    p = torch.tensor([[[0.0, 2.0]]], requires_grad=True)
    u = torch.zeros(1, 1, 2)
    terms = mutual_sd_terms(c, p, u, channels=2)
    assert terms.weight.item() == pytest.approx(0.2)
    assert terms.gap_row.item() == pytest.approx(2.5)
    assert terms.sd_row.item() == pytest.approx(5.0)
    assert terms.active.tolist() == [True]
    terms.sd_row.sum().backward()
    # g_c = 4 w (c - p) / m, g_p = 4 (1 - w) (p - c) / m, m = 2
    torch.testing.assert_close(c.grad, torch.tensor([[[0.4, -0.8]]]))
    torch.testing.assert_close(p.grad, torch.tensor([[[-1.6, 3.2]]]))


def test_weight_shares_the_gradient_between_endpoints():
    u = torch.tensor([[[10.0]]])
    for clean, perturbed, expected in ((9.0, 3.0, 0.0), (12.0, 8.0, 0.5), (3.0, 9.0, 1.0)):
        c = torch.tensor([[[clean]]], requires_grad=True)
        p = torch.tensor([[[perturbed]]], requires_grad=True)
        terms = mutual_sd_terms(c, p, u, channels=1)
        assert terms.weight.item() == pytest.approx(expected)
        terms.sd_row.sum().backward()
        torch.testing.assert_close(c.grad, torch.tensor([[[expected * 4 * (clean - perturbed)]]]))
        torch.testing.assert_close(p.grad, torch.tensor([[[(1 - expected) * 4 * (perturbed - clean)]]]))
    # at w = 0 only the clean branch learns from the perturbed one, at w = 1 the reverse
    c = torch.tensor([[[3.0]]], requires_grad=True)
    p = torch.tensor([[[9.0]]], requires_grad=True)
    mutual_sd_terms(c, p, u, channels=1).sd_row.sum().backward()
    assert torch.count_nonzero(p.grad) == 0
    assert torch.count_nonzero(c.grad) > 0
    c = torch.tensor([[[9.0]]], requires_grad=True)
    p = torch.tensor([[[3.0]]], requires_grad=True)
    mutual_sd_terms(c, p, u, channels=1).sd_row.sum().backward()
    assert torch.count_nonzero(c.grad) == 0
    assert torch.count_nonzero(p.grad) > 0


def test_half_weight_matches_plain_mse_gradient():
    torch.manual_seed(0)
    c = torch.randn(3, 4, 7, requires_grad=True)
    p = torch.randn(3, 4, 7, requires_grad=True)
    mean = c.detach() + p.detach()
    u = mean / 2  # projection of the midpoint is exactly the midpoint: w = 0.5
    terms = mutual_sd_terms(c, p, u)
    assert terms.weight.tolist() == pytest.approx([0.5] * 3)
    gradient_c = torch.autograd.grad(terms.sd_row.sum(), c, retain_graph=True)[0]
    gradient_p = torch.autograd.grad(terms.sd_row.sum(), p, retain_graph=True)[0]
    mse = bidirectional_mse_row(c, p)
    mse_c = torch.autograd.grad(mse.sum(), c, retain_graph=True)[0]
    mse_p = torch.autograd.grad(mse.sum(), p)[0]
    torch.testing.assert_close(gradient_c, mse_c)
    torch.testing.assert_close(gradient_p, mse_p)


def test_inner_product_weight_equals_squared_error_expression():
    torch.manual_seed(1)
    c, p, u = torch.randn(5, 3, 7), torch.randn(5, 3, 7), torch.randn(5, 3, 7)
    d = p - c
    direct = ((u - c) * d).mean(dim=(1, 2)) / d.square().mean(dim=(1, 2)).clamp_min(1e-12)
    expected = 0.5 + ((c - u).square().mean(dim=(1, 2)) - (p - u).square().mean(dim=(1, 2))) / (
        2 * d.square().mean(dim=(1, 2)))
    terms = mutual_sd_terms(c.clone().requires_grad_(True), p.clone().requires_grad_(True), u)
    torch.testing.assert_close(terms.weight, expected.clamp(0, 1))
    assert torch.allclose(direct.clamp(0, 1), terms.weight)


def test_projection_form_has_the_same_first_order_gradient():
    torch.manual_seed(2)
    c = torch.randn(4, 5, 7, requires_grad=True)
    p = (c.detach() + 1.5 * torch.randn(4, 5, 7)).requires_grad_(True)
    u = torch.randn(4, 5, 7)
    terms = mutual_sd_terms(c, p, u)
    grad_c = torch.autograd.grad(terms.sd_row.sum(), c, retain_graph=True)[0]
    grad_p = torch.autograd.grad(terms.sd_row.sum(), p)[0]
    weight = terms.weight.detach()
    projection = (c.detach() + weight[:, None, None] * (p.detach() - c.detach())).detach()
    alternative = 2 * ((c - projection).square().mean(dim=(1, 2))
                       + (p - projection).square().mean(dim=(1, 2)))
    alt_c = torch.autograd.grad(alternative.sum(), c, retain_graph=True)[0]
    alt_p = torch.autograd.grad(alternative.sum(), p)[0]
    torch.testing.assert_close(grad_c, alt_c)
    torch.testing.assert_close(grad_p, alt_p)
    # the two expressions differ in value: the auxiliary readout is 2 * gap regardless of w
    assert not torch.allclose(terms.sd_row, alternative.detach())


def test_identical_predictions_are_inactive_and_contribute_nothing():
    velocity = torch.randn(2, 4, 7, requires_grad=True)
    terms = mutual_sd_terms(velocity, velocity.clone(), torch.zeros(2, 4, 7))
    assert terms.active.tolist() == [False, False]
    assert torch.equal(terms.sd_row, torch.zeros(2))
    assert torch.equal(terms.weight, torch.zeros(2))
    assert torch.equal(terms.gap_row, torch.zeros(2))
    terms.sd_row.sum().backward()
    assert torch.count_nonzero(velocity.grad) == 0


def test_swapping_branches_with_complementary_weight_is_symmetric():
    torch.manual_seed(3)
    c = torch.randn(2, 3, 7, requires_grad=True)
    p = torch.randn(2, 3, 7, requires_grad=True)
    u = torch.randn(2, 3, 7)
    forward = mutual_sd_terms(c, p, u)
    backward = mutual_sd_terms(p, c, u)
    torch.testing.assert_close(forward.weight + backward.weight, torch.ones(2))
    torch.testing.assert_close(forward.sd_row, backward.sd_row)
    grad_c = torch.autograd.grad(forward.sd_row.sum(), c, retain_graph=True)[0]
    grad_c_swapped = torch.autograd.grad(backward.sd_row.sum(), c, retain_graph=True)[0]
    grad_p = torch.autograd.grad(forward.sd_row.sum(), p, retain_graph=True)[0]
    grad_p_swapped = torch.autograd.grad(backward.sd_row.sum(), p)[0]
    # each branch receives the same gradient after swapping roles and complementing the weight
    torch.testing.assert_close(grad_c, grad_c_swapped)
    torch.testing.assert_close(grad_p, grad_p_swapped)


def test_mask_excludes_invalid_elements_from_weight_and_gradient():
    torch.manual_seed(4)
    c = torch.randn(2, 3, 7, requires_grad=True)
    p = torch.randn(2, 3, 7, requires_grad=True)
    u = torch.randn(2, 3, 7)
    mask = torch.ones(2, 3, 7, dtype=torch.bool)
    mask[0, 1, :] = False
    mask[1, :, 2:] = False
    terms = mutual_sd_terms(c, p, u, mask=mask)
    m = mask.float()
    n = m.sum(dim=(1, 2))
    d = p.detach() - c.detach()
    gap = (d * d * m).sum(dim=(1, 2)) / n
    weight = (((u - c.detach()) * d) * m).sum(dim=(1, 2)) / n / gap
    torch.testing.assert_close(terms.weight, weight.clamp(0, 1))
    torch.testing.assert_close(terms.gap_row, gap)
    grad_c = torch.autograd.grad(terms.sd_row.sum(), c)[0]
    expected = 4 * terms.weight[:, None, None] * (c.detach() - p.detach()) * m / n[:, None, None]
    torch.testing.assert_close(grad_c, expected)
    # a masked-out junk entry cannot change anything
    c2, p2, u2 = c.detach().clone(), p.detach().clone(), u.clone()
    c2[0, 1] = 1e6
    p2[0, 1] = -1e6
    u2[0, 1] = 0
    terms2 = mutual_sd_terms(c2, p2, u2, mask=mask)
    torch.testing.assert_close(terms2.weight, terms.weight)
    torch.testing.assert_close(terms2.gap_row, terms.gap_row)


def test_all_empty_mask_gives_zero_rows_and_no_nan():
    c = torch.randn(2, 3, 7, requires_grad=True)
    p = torch.randn(2, 3, 7, requires_grad=True)
    u = torch.randn(2, 3, 7)
    mask = torch.zeros(2, 3, 7, dtype=torch.bool)
    terms = mutual_sd_terms(c, p, u, mask=mask)
    assert terms.active.tolist() == [False, False]
    assert torch.isfinite(terms.sd_row).all()
    assert torch.equal(terms.sd_row, torch.zeros(2))
    terms.sd_row.sum().backward()
    assert torch.isfinite(c.grad).all()
    assert torch.count_nonzero(c.grad) == 0


def test_padding_channels_never_enter_the_auxiliary_term():
    c = torch.randn(2, 3, 32, requires_grad=True)
    p = torch.randn(2, 3, 32, requires_grad=True)
    u = torch.randn(2, 3, 32)
    terms = mutual_sd_terms(c, p, u)
    terms.sd_row.sum().backward()
    assert torch.count_nonzero(c.grad[..., 7:]) == 0
    assert torch.count_nonzero(p.grad[..., 7:]) == 0
    changed = c.detach().clone()
    changed[..., 7:] = 100.0
    again = mutual_sd_terms(changed.requires_grad_(True), p.detach(), u)
    torch.testing.assert_close(again.weight, terms.weight)
    torch.testing.assert_close(again.sd_row, terms.sd_row.detach())


def test_plain_bidirectional_mse_keeps_gradients_on_both_branches():
    c = torch.randn(2, 3, 32, requires_grad=True)
    p = torch.randn(2, 3, 32, requires_grad=True)
    row = bidirectional_mse_row(c, p)
    assert row.shape == (2,)
    row.sum().backward()
    assert torch.count_nonzero(c.grad[..., :7]) > 0
    assert torch.count_nonzero(p.grad[..., :7]) > 0
    assert torch.count_nonzero(c.grad[..., 7:]) == 0
    assert torch.count_nonzero(p.grad[..., 7:]) == 0
    mask = torch.ones(2, 3, 7, dtype=torch.bool)
    mask[:, :, 3:] = False
    masked = bidirectional_mse_row(c.detach(), p.detach(), mask=mask)
    expected = ((c.detach() - p.detach())[..., :3].square()).mean(dim=(1, 2))
    torch.testing.assert_close(masked, expected)


# --------------------------------------------------------------------------- paired step

def test_paired_step_runs_both_branches_in_one_shared_forward():
    inputs = make_inputs()
    model = ViewVelocity()
    terms = paired_step(model, FakeModel(), inputs, batch(rows=2), "cpu",
                        views=("clean", "perturbed"), paired_loss="msd", weight=0.07)
    assert len(model.calls) == 1
    rows, x_in, t_in = model.calls[0]
    assert rows == 4
    torch.testing.assert_close(x_in[:2], x_in[2:])
    torch.testing.assert_close(t_in[:2], t_in[2:])
    assert terms.fm_row.shape == (2,)
    assert terms.clean_row.shape == (2,)
    assert terms.perturbed_row.shape == (2,)
    torch.testing.assert_close(terms.fm_row, 0.5 * (terms.clean_row + terms.perturbed_row))
    assert terms.views == 2
    assert terms.sd_row.shape == (2,)


@pytest.mark.parametrize("objective", [None, "mse", "msd"])
def test_microbatch_size_preserves_paired_objective_and_gradient_at_fixed_flow(objective):
    inputs = make_inputs(wrist_mask=True)
    raw = batch(rows=32, cameras=1)
    rng = np.random.default_rng(147)
    raw["actions"] = rng.standard_normal((32, 4, 7), dtype=np.float32)
    raw["action_mask"] = np.arange(4)[None, :, None] <= np.arange(32)[:, None, None] % 4
    raw["images_clean"][:, 0, 0] = np.arange(32)[:, None, None]
    noise = torch.from_numpy(rng.standard_normal((32, 4, 32), dtype=np.float32))
    time = torch.linspace(0.1, 0.9, 32)

    def backward(micro):
        model = ViewVelocity()
        losses = []
        for start in range(0, 32, micro):
            part = slice(start, start + micro)
            terms = paired_step(
                model, FakeModel(), inputs, {key: value[part] for key, value in raw.items()},
                "cpu", views=("clean", "perturbed"), paired_loss=objective, weight=0.07,
                flow=(noise[part], time[part]))
            loss = terms.fm_row + 0.07 * terms.sd_row
            losses.append(loss.detach())
            (loss.mean() / (32 // micro)).backward()
        return torch.cat(losses), model.linear.weight.grad

    expected = backward(8)
    for micro in (16, 32):
        torch.testing.assert_close(backward(micro), expected)


def test_paired_fm_only_has_no_auxiliary_and_still_updates_both_branches():
    inputs = make_inputs()
    model = ViewVelocity()
    terms = paired_step(model, FakeModel(), inputs, batch(rows=2), "cpu",
                        views=("clean", "perturbed"), paired_loss=None)
    assert torch.equal(terms.sd_row, torch.zeros(2))
    assert (terms.gap_row > 0).all()
    assert not terms.gap_row.requires_grad
    assert terms.sd_row.requires_grad is False
    terms.fm_row.mean().backward()
    assert model.linear.weight.grad is not None
    assert torch.count_nonzero(model.linear.weight.grad) > 0


def test_paired_step_matches_separate_branch_outputs_and_auxiliary():
    inputs = make_inputs()
    model = ViewVelocity()
    batch_data = batch(rows=3)
    terms = paired_step(model, FakeModel(), inputs, batch_data, "cpu",
                        views=("clean", "perturbed"), paired_loss="msd", weight=0.07)
    from aefd.objective import flow_terms, view_observation

    torch_actions = inputs.actions(batch_data, "cpu")
    noise = torch.full(torch_actions.shape, 0.25)
    time = torch.full((3,), 0.5)
    x_t, u_t = flow_terms(torch_actions, noise, time)
    clean_obs = view_observation(inputs, batch_data, "cpu", "clean")
    perturbed_obs = view_observation(inputs, batch_data, "cpu", "perturbed")
    clean = model(clean_obs, x_t, time)
    perturbed = model(perturbed_obs, x_t, time)
    torch.testing.assert_close(terms.clean_row, demo_row_loss(clean, u_t))
    torch.testing.assert_close(terms.perturbed_row, demo_row_loss(perturbed, u_t))
    expected = mutual_sd_terms(clean, perturbed, u_t)
    torch.testing.assert_close(terms.sd_row, expected.sd_row)
    torch.testing.assert_close(terms.weight_row, expected.weight)
    torch.testing.assert_close(terms.gap_row, expected.gap_row)


def test_clean_and_perturbed_only_arms_read_their_own_view():
    inputs = make_inputs()
    for view in ("clean", "perturbed"):
        model = ViewVelocity()
        terms = paired_step(model, FakeModel(), inputs, batch(rows=2), "cpu",
                            views=(view,), paired_loss=None)
        assert len(model.calls) == 1
        assert model.calls[0][0] == 2
        assert terms.views == 1
        assert torch.equal(terms.sd_row, torch.zeros(2))
        if view == "clean":
            assert torch.count_nonzero(terms.clean_row) > 0
            assert torch.equal(terms.perturbed_row, torch.zeros(2))
            assert terms.fm_row is terms.clean_row or torch.equal(terms.fm_row, terms.clean_row)
        else:
            assert torch.count_nonzero(terms.perturbed_row) > 0
            assert torch.equal(terms.clean_row, torch.zeros(2))
            assert torch.equal(terms.fm_row, terms.perturbed_row)


def test_paired_step_without_weight_skips_the_auxiliary():
    inputs = make_inputs()
    model = ViewVelocity()
    terms = paired_step(model, FakeModel(), inputs, batch(rows=2), "cpu",
                        views=("clean", "perturbed"), paired_loss="msd", weight=0.0)
    assert torch.equal(terms.sd_row, torch.zeros(2))
    assert torch.equal(terms.weight_row, torch.zeros(2))
    assert terms.active_row.tolist() == [False, False]
    assert len(model.calls) == 1  # both FM views still ran


# --------------------------------------------------------------------------- observations

def test_wrist_masked_observation_clears_the_slot_and_keeps_the_rest():
    inputs = make_inputs(wrist_mask=True)
    raw = batch(rows=2)
    obs = inputs.observation(raw, image_key="images_clean", device="cpu")
    assert torch.count_nonzero(obs.images[WRIST_SLOT]) == 0
    assert obs.image_masks[WRIST_SLOT].tolist() == [False, False]
    assert torch.count_nonzero(obs.images[PAD_SLOT]) == 0
    assert obs.image_masks[PAD_SLOT].tolist() == [False, False]
    expected = torch.full_like(obs.images[CAMERA_SLOTS[0]], 10 / 127.5 - 1.0)
    torch.testing.assert_close(obs.images[CAMERA_SLOTS[0]], expected)
    assert obs.image_masks[CAMERA_SLOTS[0]].tolist() == [True, True]
    # a single-camera batch is the canonical wrist-masked input
    single = {key: value for key, value in raw.items() if not key.startswith("images_")}
    single["images_clean"] = raw["images_clean"][:, :1]
    obs_single = inputs.observation(single, image_key="images_clean", device="cpu")
    torch.testing.assert_close(obs_single.images[CAMERA_SLOTS[0]], obs.images[CAMERA_SLOTS[0]])


def test_two_camera_observation_keeps_the_wrist():
    inputs = make_inputs(wrist_mask=False)
    obs = inputs.observation(batch(rows=2), image_key="images_clean", device="cpu")
    assert obs.image_masks[WRIST_SLOT].tolist() == [True, True]
    assert torch.count_nonzero(obs.images[WRIST_SLOT]) > 0


def test_paired_observation_stacks_clean_then_perturbed_with_own_prompts():
    inputs = make_inputs(wrist_mask=True)
    raw = batch(rows=3)
    obs = inputs.paired_observation(raw, device="cpu")
    assert obs.state.shape == (6, 32)
    assert torch.equal(obs.state[:3], obs.state[3:])
    assert obs.images[CAMERA_SLOTS[0]].shape[0] == 6
    torch.testing.assert_close(obs.images[CAMERA_SLOTS[0]][:3],
                               obs.images[CAMERA_SLOTS[0]][:3].clone())
    assert not torch.equal(obs.images[CAMERA_SLOTS[0]][:3], obs.images[CAMERA_SLOTS[0]][3:])
    assert obs.image_masks[WRIST_SLOT].tolist() == [False] * 6
    clean_tokens, clean_mask = inputs.prompt(raw["prompt"], "cpu")
    perturbed_tokens, perturbed_mask = inputs.prompt(raw["prompt_perturbed"], "cpu")
    assert torch.equal(obs.tokenized_prompt[:3], clean_tokens)
    assert torch.equal(obs.tokenized_prompt[3:], perturbed_tokens)
    assert torch.equal(obs.tokenized_prompt_mask[:3], clean_mask)
    assert torch.equal(obs.tokenized_prompt_mask[3:], perturbed_mask)
    assert not torch.equal(clean_tokens, perturbed_tokens)


@pytest.mark.parametrize("discrete_state", [False, True])
def test_packed_observation_preserves_both_prompts_state_and_masks(discrete_state):
    from openpi.models.model import Observation

    from aefd.model import repeat_observation

    inputs = Inputs(make_inputs().norm_stats, wrist_mask=True, discrete_state=discrete_state)
    raw = batch(rows=3, cameras=1)
    raw["state"][:, 0] = [-0.1, 0.2, 0.3]
    expected = inputs.paired_observation(raw, device="cpu")
    raw["images_paired"] = torch.from_numpy(np.concatenate((raw.pop("images_clean"), raw.pop("images_perturbed"))))
    packed = inputs.paired_observation(raw, device="cpu")
    assert isinstance(packed, Observation)
    repeated = repeat_observation(packed, 2)
    for key in ("state", "tokenized_prompt", "tokenized_prompt_mask"):
        assert torch.equal(getattr(expected, key), getattr(packed, key))
        assert torch.equal(getattr(repeated, key), getattr(expected, key).repeat_interleave(2, dim=0))
    for key in expected.images:
        assert torch.equal(expected.images[key], packed.images[key])
        assert torch.equal(expected.image_masks[key], packed.image_masks[key])
    raw["images_paired"] = raw["images_paired"][:-1]
    with pytest.raises(ValueError, match="pixels"):
        inputs.paired_observation(raw, device="cpu")


def test_arm_registry_declares_the_protocol_properties():
    assert ARMS[:3] == ("aefd", "augfm", "same_view")
    assert arm_spec("aefd").uses_teacher
    assert arm_spec("aefd").needs_clean
    assert not arm_spec("augfm").needs_sd
    assert not arm_spec("augfm").needs_clean
    assert not arm_spec("aefd").wrist_mask
    for name in ("clean_fm", "pert_fm", "paired_fm", "paired_mse", "paired_msd"):
        spec = arm_spec(name)
        assert spec.wrist_mask
        assert not spec.online_aug
        assert spec.fixed_pairing
        assert not spec.uses_teacher
        assert spec.needs_sd == (name in ("paired_mse", "paired_msd"))
    assert arm_spec("paired_fm").views == ("clean", "perturbed")
    assert arm_spec("clean_fm").views == ("clean",)
    assert arm_spec("pert_fm").views == ("perturbed",)
    assert arm_spec("paired_mse").paired_loss == "mse"
    assert arm_spec("paired_msd").paired_loss == "msd"


# --------------------------------------------------------------------------- diagnostics

class PairInputs:
    def __init__(self):
        self.norm_stats = {"actions": {"q01": -np.ones(7), "q99": np.ones(7)}}

    def actions(self, batch, device):
        return torch.zeros(len(batch["prompt"]), 4, 32, device=device)

    def paired_observation(self, batch, *, device):
        return ("paired", tuple(batch["prompt"]), tuple(batch["prompt_perturbed"]))

    def observation(self, batch, *, image_key, device, augment=None):
        assert augment is None
        return (image_key, tuple(batch["prompt"]))


class PairStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))

    def sample_noise(self, shape, device):
        return torch.full(shape, 0.25, device=device)

    def sample_time(self, rows, device):
        return torch.full((rows,), 0.5, device=device)

    def forward(self, observation, x_t, time):
        if observation[0] == "paired":
            rows = x_t.shape[0] // 2
            values = torch.cat((torch.full((rows,), 1.0, device=x_t.device),
                                torch.full((rows,), 3.0, device=x_t.device)))
        else:
            base = 1.0 if observation[0] == "images_clean" else 3.0
            values = torch.full((x_t.shape[0],), base, device=x_t.device)
        return x_t + self.weight * values[:, None, None]


def pair_batches(count: int, rows: int = 2):
    for _ in range(count):
        yield {"prompt": ["move the block"] * rows,
               "prompt_perturbed": ["shift the block"] * rows}


@pytest.mark.parametrize(("objective", "weight", "expected_sd"),
                         [(None, 0, 0), ("msd", 0, 0), ("mse", 0.07, 1), ("msd", 0.07, 2)])
def test_recorded_steps_only_define_paired_divergence(objective, weight, expected_sd):
    model = PairStudent()
    raw = next(pair_batches(1, rows=1))
    raw["action_mask"] = np.array([[[1], [0], [0], [0]]], dtype=bool)
    velocity = torch.zeros(2, 4, 32)
    velocity[1, 0] = 1
    velocity[1, 1:] = 100
    velocity.requires_grad_()
    terms = paired_step(lambda *_: velocity, model, PairInputs(), raw, "cpu",
                        views=("clean", "perturbed"), paired_loss=objective, weight=weight)
    assert terms.gap_row.item() == 1.0
    assert terms.sd_row.item() == expected_sd
    assert terms.perturbed_row.item() > 1000  # Full 32-D FM retains the original tail.
    if expected_sd:
        terms.sd_row.sum().backward()
        assert torch.count_nonzero(velocity.grad[:, 1:]) == 0
        assert torch.count_nonzero(velocity.grad[:, :1, 7:]) == 0
        if objective == "msd":
            assert terms.weight_row.item() == pytest.approx(0.25)


def test_paired_errors_exclude_repeated_tail_actions():
    from aefd.diagnostics import paired_view_errors, prepare_paired_batch, sampled_action_errors

    model = PairStudent()
    raw = next(pair_batches(1, rows=1))
    raw["action_mask"] = torch.tensor([[[True], [False], [False], [False]]])
    prepared = prepare_paired_batch(iter([raw]), accum=1, model=model, inputs=PairInputs(),
                                    device="cpu", views=("clean", "perturbed"))

    def predict(observation, x, t):
        out = x.clone()
        out[:, 1:] = 99.0
        out[1, 0] += 1.0
        return out

    velocities = paired_view_errors(predict, prepared, device="cpu")
    assert velocities["gap_mse7"] == pytest.approx(1)
    assert velocities["clean_mse7"] == pytest.approx(0.125**2)
    actions = sampled_action_errors(predict, prepared, device="cpu", num_steps=1)
    assert actions["clean_sampled_mse7"] == 0
    assert actions["perturbed_sampled_mse6"] == pytest.approx(1)


@pytest.mark.parametrize("loss", [None, "msd", "mse"])
@pytest.mark.parametrize("accum", [1, 2])
def test_diagnostics_keep_zeroed_bucket_views_for_accumulation(monkeypatch, loss, accum):
    from aefd import diagnostics

    student = PairStudent()
    prepared = diagnostics.prepare_paired_batch(
        pair_batches(accum), accum=accum, model=student, inputs=PairInputs(), device="cpu",
        views=("clean", "perturbed"))
    weight = 0.07 if loss else 0.0
    expected = diagnostics.paired_gradient_geometry(
        student, student, prepared, paired_loss=loss, weight=weight, device="cpu", world=1)

    # Model two identical ranks. An old value in the DDP view must never
    # contribute to either diagnostic, or carry over into the next update.
    monkeypatch.setattr(diagnostics.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(diagnostics.dist, "get_rank", lambda: 0)
    # Both ranks contribute the same gradient, only rank zero owns the dot product.
    bucket = torch.full((3,), 19.0)
    monkeypatch.setattr(diagnostics.dist, "all_reduce",
                        lambda value: value.mul_(2) if value.data_ptr() == bucket[1].data_ptr() else None)
    student.weight.grad = bucket[1]
    observed = []
    student.weight.register_post_accumulate_grad_hook(lambda p: observed.append(p.grad.data_ptr()))
    actual = diagnostics.paired_gradient_geometry(
        student, student, prepared, paired_loss=loss, weight=weight, device="cpu", world=2)
    assert actual == expected | {"rows": 2 * expected["rows"]}
    assert observed == [bucket[1].data_ptr()] * accum * (2 if loss else 1)
    if accum > 1:
        assert student.weight.grad.data_ptr() == bucket[1].data_ptr()
        assert student.weight.grad.item() == 0
    else:
        assert student.weight.grad is None


def test_paired_diagnostics_report_weights_gradients_and_restore_rng():
    from aefd.diagnostics import run_paired_diagnostics

    student = PairStudent()
    torch.manual_seed(5)
    np.random.seed(5)
    before = (torch.get_rng_state().clone(), np.random.get_state())
    report = run_paired_diagnostics(
        student=student, student_net=student, model=student, inputs=PairInputs(),
        batches=pair_batches(4), device="cpu", world=1, accum=2,
        views=("clean", "perturbed"), paired_loss="msd", weight=0.07)
    assert set(report) == {"views", "sampled", "gradient"}
    views = report["views"]
    assert views["rows"] == 4
    # both branches have a nonzero velocity error and the branches diverge
    assert views["clean_mse7"] > 0
    assert views["perturbed_mse7"] > 0
    assert views["clean_mse7"] != pytest.approx(views["perturbed_mse7"])
    assert views["gap_mse7"] > 0
    assert views["active_rows"] == 4
    assert 0.0 <= views["weight_mean"] <= 1.0
    assert views["weight_zero_share"] + views["weight_one_share"] + views["weight_interior_share"] \
        == pytest.approx(1.0)
    assert report["sampled"]["clean_sampled_mse6"] > 0
    gradient = report["gradient"]
    assert gradient["rows"] == 4
    assert gradient["grad_norm_fm"] > 0
    assert gradient["grad_norm_sd_raw"] > 0
    assert gradient["grad_norm_sd_weighted"] == pytest.approx(0.07 * gradient["grad_norm_sd_raw"])
    assert gradient["cosine_defined"] is True
    assert -1.0 <= gradient["cosine"] <= 1.0
    assert torch.equal(torch.get_rng_state(), before[0])
    np.testing.assert_array_equal(np.random.get_state()[1], before[1][1])
    assert all(parameter.grad is None for parameter in student.parameters())


def test_single_backward_diagnostics_reuse_training_graph_with_no_live_gradients():
    from aefd.diagnostics import run_paired_diagnostics

    student = PairStudent()
    forwards = []

    def inference(*args):
        assert not torch.is_grad_enabled()
        forwards.append("inference")
        return student(*args)

    def training(*args):
        assert torch.is_grad_enabled()
        # Neither the previous update nor the FM diagnostic should overlap
        # the activation peak of the next forward.
        assert student.weight.grad is None
        forwards.append("training")
        return student(*args)

    def run(net, grad_net=None):
        return run_paired_diagnostics(
            student=student, student_net=net, gradient_net=grad_net, model=student,
            inputs=PairInputs(), batches=pair_batches(1), device="cpu", world=1, accum=1,
            views=("clean", "perturbed"), paired_loss="msd", weight=0.07)

    expected = run(student)
    student.weight.grad = torch.tensor(7.0)
    assert run(inference, training) == expected
    assert forwards == ["inference"] * (1 + expected["sampled"]["num_steps"]) + ["training"] * 2
    assert student.weight.grad is None


def test_paired_diagnostics_for_fm_only_mark_consistency_undefined():
    from aefd.diagnostics import run_paired_diagnostics

    student = PairStudent()
    report = run_paired_diagnostics(
        student=student, student_net=student, model=student, inputs=PairInputs(),
        batches=pair_batches(2), device="cpu", world=1, accum=1,
        views=("clean", "perturbed"), paired_loss=None, weight=0.0)
    gradient = report["gradient"]
    assert gradient["grad_norm_fm"] > 0
    assert gradient["grad_norm_sd_raw"] == 0.0
    assert gradient["cosine"] is None
    assert gradient["cosine_defined"] is False
    assert report["sampled"]["clean_sampled_mse6"] > 0


def test_paired_diagnostics_handle_a_single_view_arm():
    from aefd.diagnostics import run_paired_diagnostics

    student = PairStudent()
    report = run_paired_diagnostics(
        student=student, student_net=student, model=student, inputs=PairInputs(),
        batches=pair_batches(2), device="cpu", world=1, accum=1,
        views=("perturbed",), paired_loss=None, weight=0.0)
    views = report["views"]
    assert "clean_mse7" not in views
    assert views["perturbed_mse7"] > 0
    assert "gap_mse7" not in views
    assert report["sampled"]["perturbed_sampled_mse6"] > 0
    assert "clean_sampled_mse6" not in report["sampled"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_paired_step_and_mutual_terms_run_on_cuda():
    inputs = make_inputs(wrist_mask=True)
    raw = batch(rows=2, cameras=1)
    model = ViewVelocity().cuda()
    terms = paired_step(model, FakeModel(), inputs, raw, "cuda",
                        views=("clean", "perturbed"), paired_loss="msd", weight=0.07)
    assert terms.fm_row.device.type == "cuda"
    assert terms.sd_row.device.type == "cuda"
    (terms.fm_row.mean() + 0.07 * terms.sd_row.mean()).backward()
    assert model.linear.weight.grad is not None
    assert torch.isfinite(model.linear.weight.grad).all()
    c = torch.tensor([[[1.0, 0.0]]], device="cuda", requires_grad=True)
    p = torch.tensor([[[0.0, 2.0]]], device="cuda", requires_grad=True)
    u = torch.zeros(1, 1, 2, device="cuda")
    gpu = mutual_sd_terms(c, p, u, channels=2)
    assert gpu.weight.item() == pytest.approx(0.2)
    assert gpu.sd_row.item() == pytest.approx(5.0)
    gpu.sd_row.sum().backward()
    torch.testing.assert_close(c.grad, torch.tensor([[[0.4, -0.8]]], device="cuda"))
