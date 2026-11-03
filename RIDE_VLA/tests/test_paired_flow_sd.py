"""CPU tests for ``train_variant=paired_flow_sd`` (dual-view FM + one-sided SD).

Four properties decide whether the new branch means what ``docs/PAIRED_FLOW_SD.md``
says it means, and each has a case here. No CUDA, no checkpoint, no starVLA forward:
the 3.3B ``__init__`` is skipped and the policy is replaced by ``v = w * x * c``, so
the gradient has a closed form.

1. **The clean branch trains.** ``output_consistency`` runs it under
   ``torch.no_grad()``, so its flow-matching term is a constant. On the same toy the
   two variants must produce *different* gradients, and the new one must match the
   analytic dual-view FM gradient.
2. **The consistency term is one-sided.** With a stop-gradient target the objective is
   not the gradient of any potential, so the gradient and the value-derivative differ:
   one-sided gives ``5 + 2*lam*(v_p-v_c)*x_p``, two-sided ``5 + 2*lam*(v_p-v_c)*(x_p-x_c)``.
   The test pins the one-sided number.
3. **It only touches real action channels.** pi0.5 pads LIBERO's 7 dims into a 32-wide
   head, and the padded targets are view-independent noise; a term over them would
   measure nothing and rescale the loss by 32/7.
4. **Both branches share the flow coordinates.** One ``(noise, time)`` draw, duplicated
   across the joint batch -- never two independent draws.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ride_vla.frameworks.pi05_intent import _UNSET, PI05Intent


class ToyHead:
    """``prepare_flow_targets`` with the upstream convention (``u = noise - action``)."""

    def __init__(self):
        self.action_out_proj = torch.nn.Linear(1, 1)

    def prepare_flow_targets(self, actions, noise=None, time=None):
        x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
        return x_t, noise - actions, noise, time


class ToyPolicy(PI05Intent):
    """A real subclass (so the methods under test resolve) with the model skipped."""

    def __init__(self, *, weight, joint_batch=True, real_action_dim=7, channel=None):
        self.sd_weight = weight
        self.sd_joint_batch = joint_batch
        self._sd_real_dim_override = real_action_dim
        self._sd_real_dim_cache = _UNSET
        self.sd_calib_steps = 0
        self._sd_calib_left = 0
        self._sd_calib_disabled = True
        self._pfsd_steps = 0
        self.training = False
        self.vlm = None
        self.action_dim = 32
        self.action_head = ToyHead()
        self.perturb_sampler = SimpleNamespace(
            effective_perturbation_rate=1.0, language_perturbation_rate=1.0
        )
        # ``w`` is the single shared parameter both branches use.
        self.w = torch.tensor(1.0, requires_grad=True)
        # Per-channel scale: 1.0 everywhere unless a test wants the padding to differ.
        self.c = torch.ones(1, 1, 32) if channel is None else channel
        self.calls = []
        # Used only by the output_consistency contrast test.
        self.w_action_student = 1.0
        self.w_action_teacher = 0.3
        self.w_output_consistency = 0.5

    # -- data plumbing ------------------------------------------------------
    def _prepare_batch(self, examples):
        obs = torch.tensor([[[float(ex["obs"])]] for ex in examples], requires_grad=True)
        actions = torch.stack([ex["action"] for ex in examples])
        return obs, actions

    def _perturb_examples(self, examples):
        return [dict(ex, obs=ex["obs"] * self.perturb_scale) for ex in examples]

    def _sample_shared_flow(self, actions):
        self.flow_draws += 1
        # noise == actions makes u_t exactly zero, so the target is a constant.
        return actions.clone(), torch.zeros(actions.shape[0])

    def _policy_forward(self, vlm, action_head, observation, actions, noise, time, record):
        self.calls.append({"observation": observation, "actions": actions, "noise": noise, "time": time})
        velocity = (self.w * observation * self.c).expand(-1, actions.shape[1], actions.shape[2])
        # Stands in for ``mse(u_t, v_t)``; the toy's u_t is exactly zero.
        return velocity.pow(2).mean(), velocity, None

    perturb_scale = 2.0

    @property
    def flow_draws(self):
        return self.__dict__.setdefault("_flow_draws", 0)

    @flow_draws.setter
    def flow_draws(self, value):
        self.__dict__["_flow_draws"] = value


def make(**kwargs):
    model = ToyPolicy(**kwargs)
    actions = torch.zeros(1, 8, 32)
    return model, [{"obs": 1.0, "action": actions[0]}]


def grad_of(model, examples):
    model.calls = []
    model.flow_draws = 0
    out = model._forward_paired_flow_sd(examples)
    return float(torch.autograd.grad(out["loss"], model.w)[0]), out


# --------------------------------------------------------------------- 1 + 2
def test_clean_branch_trains_and_distillation_is_one_sided():
    """w=1, x_c=1, x_p=2, u=0, lam=0.1 -> d/dw = 5 + 2*0.1*1*2 = 5.4."""
    model, examples = make(weight=0.1)
    grad, out = grad_of(model, examples)
    assert torch.isclose(out["fm_clean"], torch.tensor(1.0)), out["fm_clean"]
    assert torch.isclose(out["fm_perturbed"], torch.tensor(4.0)), out["fm_perturbed"]
    assert torch.isclose(out["distill_loss"], torch.tensor(1.0)), out["distill_loss"]
    # 5.4 is the one-sided (stop-gradient) number. Two-sided would be 5.2, and a
    # clean branch with no gradient at all would be 4.0.
    assert grad == pytest.approx(5.4, abs=1e-5)


def test_without_distillation_both_branches_contribute():
    model, examples = make(weight=0.0)
    grad, _ = grad_of(model, examples)
    assert grad == pytest.approx(5.0, abs=1e-5)


def test_output_consistency_does_not_train_the_clean_branch():
    """The historical variant's clean FM term is a constant: 4.0, not 5.0.

    Weights are matched to ``paired_flow_sd``'s 0.5/0.5 split so the two numbers are
    directly comparable: dual-view FM would be 0.5*(2 + 8) = 5.0, and only 0.5*8 = 4.0
    survives when the clean branch runs under ``no_grad``.
    """
    model, examples = make(weight=0.0)
    model.w_action_student = 0.5
    model.w_action_teacher = 0.5
    model.w_output_consistency = 0.0
    out = model._forward_output_consistency(examples)
    grad = float(torch.autograd.grad(out["loss"], model.w)[0])
    assert grad == pytest.approx(4.0, abs=1e-5)


# ------------------------------------------------------------------------- 3
def test_distillation_only_covers_real_action_channels():
    """c = [1]*7 + [0]*25: the padded channels must not enter the consistency term."""
    channel = torch.zeros(1, 1, 32)
    channel[..., :7] = 1.0
    model, examples = make(weight=0.1, real_action_dim=7, channel=channel)
    grad_real, out = grad_of(model, examples)
    # fm = 0.5 * (7/32) * w^2 * (x_c^2 + x_p^2)  -> d/dw = 2 * 0.5 * (7/32) * 5 = 1.09375
    # SD = 2*lam*(v_p-v_c)*x_p             -> 0.4 over the 7 real channels
    assert grad_real == pytest.approx(2 * 0.5 * (7 / 32) * 5 + 0.4, abs=1e-5)
    assert torch.isclose(out["distill_loss"], torch.tensor(1.0)), out["distill_loss"]

    model_all, examples_all = make(weight=0.1, real_action_dim=32, channel=channel)
    grad_all, _ = grad_of(model_all, examples_all)
    # Over all 32 channels the same term is diluted by 7/32 -> 0.0875 instead of 0.4.
    assert grad_all == pytest.approx(grad_real - 0.4 + 0.4 * 7 / 32, abs=1e-5)
    assert grad_real > grad_all


def test_real_dim_resolution():
    stub = SimpleNamespace(
        _sd_real_dim_cache=_UNSET,
        _sd_real_dim_override=None,
        action_dim=32,
        output_action_dim=lambda: 7,
    )
    assert PI05Intent._resolve_sd_real_dim(stub) == 7
    assert stub._sd_real_dim_cache == 7  # cached, not re-derived per step

    overridden = SimpleNamespace(
        _sd_real_dim_cache=_UNSET,
        _sd_real_dim_override=5,
        action_dim=32,
        output_action_dim=lambda: 7,
    )
    assert PI05Intent._resolve_sd_real_dim(overridden) == 5

    unresolvable = SimpleNamespace(
        _sd_real_dim_cache=_UNSET,
        _sd_real_dim_override=None,
        action_dim=32,
        output_action_dim=lambda: None,
    )
    assert PI05Intent._resolve_sd_real_dim(unresolvable) is None


# ------------------------------------------------------------------------- 4
def test_both_branches_share_one_flow_draw():
    model, examples = make(weight=0.1, joint_batch=True)
    model.calls = []
    model.flow_draws = 0
    model._forward_paired_flow_sd(examples)
    assert model.flow_draws == 1
    assert len(model.calls) == 1, "joint batch must be a single forward"
    call = model.calls[0]
    assert call["observation"].shape[0] == 2
    assert call["noise"].shape[0] == 2 and call["time"].shape[0] == 2
    assert torch.equal(call["noise"][:1], call["noise"][1:])
    assert torch.equal(call["time"][:1], call["time"][1:])


def test_split_forward_matches_joint_batch():
    joint, examples = make(weight=0.1, joint_batch=True)
    split, _ = make(weight=0.1, joint_batch=False)
    g_joint, out_joint = grad_of(joint, examples)
    g_split, out_split = grad_of(split, examples)
    assert g_joint == pytest.approx(g_split, abs=1e-6)
    for key in ("fm_clean", "fm_perturbed", "distill_loss"):
        assert torch.isclose(out_joint[key], out_split[key]), key


# --------------------------------------------------------------- invariants
def test_perturbation_may_not_change_action_labels():
    model, examples = make(weight=0.1)
    model._perturb_examples = lambda exs: [dict(ex, action=ex["action"] + 1.0) for ex in exs]
    with pytest.raises(RuntimeError, match="must never change action labels"):
        model._forward_paired_flow_sd(examples)


def test_missing_weight_is_refused_not_guessed():
    from ride_vla.frameworks.pi05_intent import _self_distillation_weight

    with pytest.raises(ValueError, match="self_distillation.weight"):
        _self_distillation_weight("paired_flow_sd", {"weight": None})
    with pytest.raises(ValueError, match="must be >= 0"):
        _self_distillation_weight("paired_flow_sd", {"weight": -0.1})
    # 0.0 is the documented way to run the paired-FM arm with the term switched off.
    assert _self_distillation_weight("paired_flow_sd", {"weight": 0.0}) == 0.0
    assert _self_distillation_weight("paired_flow_sd", {"weight": 0.1}) == 0.1
    # The other variants keep working without the block at all.
    assert _self_distillation_weight("ecsd", {}) == 0.0
