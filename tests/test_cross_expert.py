"""The AEFD interface: the teacher's action expert decoding another model's prefix.

``cross_velocity`` rests on two claims, and both are cheap to check on a real pi0.5 layer stack:

1. ``joint_layers`` computes what openpi's joint pass computes -- statement for statement, so the
   student's prefix stack is the prefix the model actually read.
2. Feeding a model *its own* prefix through the key/value cache gives the same velocity as running
   it in the joint pass. AEFD compares ``D_T(z_S)`` against ``D_T(z_T)``, so the two decode paths
   have to agree when the prefixes agree, or the loss would be measuring this module's plumbing.

The third claim is the one that would make the term vacuous if it failed: the decode has to move
when a *different* model's prefix goes in.

The model is the ``dummy`` gemma config on the card. It is built once per seed and shared: the
constructor spends 20-30 s initialising a 412M-parameter vision tower that nothing here calls -- the
test feeds prefix embeddings directly, which is where the layers start. The tests are GPU-only for
the mirror-image reason: bf16 arithmetic on the CPU is a different arithmetic, and a forward there
takes longer than the whole file does here.
"""
from __future__ import annotations

import functools

import pytest
import torch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks

from ecsd.flow import cross_velocity, denoise_step, joint_layers, prefix_cache, set_attention
from ecsd.model import model_config
from ecsd.train import aefd_row_loss

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the arithmetic under test is the card's")

DEVICE = "cuda"
BATCH, PREFIX, HORIZON = 2, 24, 8


@functools.lru_cache(maxsize=4)
def built_model(seed: int) -> PI0Pytorch:
    """A pi0.5 of the ``dummy`` config on the card, built the way ``build_model`` builds it."""
    torch.manual_seed(seed)
    config = model_config(action_horizon=HORIZON, paligemma_variant="dummy", action_expert_variant="dummy")
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(DEVICE):
            model = PI0Pytorch(config)
    finally:
        torch.set_default_dtype(default)
    model.to(dtype=torch.bfloat16)  # openpi's loader leaves one dtype on the model, as build_model does
    set_attention(model)
    return model.eval()


def pass_inputs(model: PI0Pytorch, device: str = DEVICE, *, seed: int = 0):
    """A prefix and the flow state its suffix is embedded from, in pi0.5's widths and masks."""
    generator = torch.Generator().manual_seed(seed)
    width = model.paligemma_with_expert.paligemma.config.text_config.hidden_size
    prefix = torch.randn(BATCH, PREFIX, width, generator=generator).to(device=device, dtype=torch.bfloat16)
    # a padded tail: position ids and the attention mask have to survive it on both paths
    pad = torch.ones(BATCH, PREFIX, dtype=torch.bool, device=device)
    pad[1, -3:] = False
    att = torch.zeros(BATCH, PREFIX, dtype=torch.bool, device=device)
    x_t = torch.randn(BATCH, HORIZON, model.config.action_dim, generator=generator).to(device=device)
    time = torch.rand(BATCH, generator=generator).to(device=device)
    return prefix, pad, att, x_t, time


def suffix_of(model: PI0Pytorch, x_t: torch.Tensor, time: torch.Tensor):
    """The suffix half of a joint pass: the flow state and timestep through ``embed_suffix``."""
    dtype = model.action_in_proj.weight.dtype
    suffix, suffix_pad, suffix_att, cond = model.embed_suffix(None, x_t.to(dtype), time.to(dtype))
    return suffix.to(torch.bfloat16), suffix_pad, suffix_att, cond


def decoded(model: PI0Pytorch, suffix_out: torch.Tensor) -> torch.Tensor:
    """The velocity a suffix hidden state decodes to, as ``flow_pass`` does it."""
    head = model.action_out_proj.weight.dtype
    return model.action_out_proj(suffix_out[:, -HORIZON:].to(head)).float()


def openpi_joint(model: PI0Pytorch, prefix, pad, att, suffix, suffix_pad, suffix_att, cond):
    """openpi's own joint pass, called directly: the reference ``joint_layers`` is pinned against."""
    pad_masks = torch.cat([pad, suffix_pad], dim=1)
    att_masks = torch.cat([att, suffix_att], dim=1)
    att_2d_masks_4d = model._prepare_attention_masks_4d(make_att_2d_masks(pad_masks, att_masks))
    position_ids = torch.cumsum(pad_masks, dim=1) - 1
    (_, suffix_out), _ = model.paligemma_with_expert.forward(
        attention_mask=att_2d_masks_4d, position_ids=position_ids, past_key_values=None,
        inputs_embeds=[prefix, suffix], use_cache=False, adarms_cond=[None, cond])
    return suffix_out


def openpi_cached(model: PI0Pytorch, prefix, pad, att):
    """openpi's own prefix cache, the way ``sample_actions`` builds it."""
    att_2d_masks_4d = model._prepare_attention_masks_4d(make_att_2d_masks(pad, att))
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
    _, cache = model.paligemma_with_expert.forward(
        attention_mask=att_2d_masks_4d, position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None,
        inputs_embeds=[prefix, None], use_cache=True)
    return cache


def trunk(model: PI0Pytorch, prefix, pad, att, x_t, time):
    """One student-shaped pass: the joint decode and the prefix stack it read."""
    suffix, suffix_pad, suffix_att, cond = suffix_of(model, x_t, time)
    prefix_out, suffix_out, states = joint_layers(model, prefix, pad, att, suffix, suffix_pad, suffix_att,
                                                 [None, cond], keep_prefix=True)
    return prefix_out, suffix_out, states


@pytest.mark.parametrize("keep_prefix", [False, True])
def test_the_layer_loop_is_openpis_joint_pass(keep_prefix):
    """Both outputs come out of one loop, and that loop is openpi's."""
    model = built_model(0)
    prefix, pad, att, x_t, time = pass_inputs(model)
    suffix, suffix_pad, suffix_att, cond = suffix_of(model, x_t, time)
    with torch.no_grad():
        _, suffix_out, states = joint_layers(model, prefix, pad, att, suffix, suffix_pad, suffix_att,
                                            [None, cond], keep_prefix=keep_prefix)
        reference = openpi_joint(model, prefix, pad, att, suffix, suffix_pad, suffix_att, cond)
    assert torch.equal(suffix_out, reference)
    assert (states is None) == (not keep_prefix)


def test_the_prefix_stack_has_one_entry_per_layer_plus_its_input():
    model = built_model(0)
    prefix, pad, att, x_t, time = pass_inputs(model)
    depth = model.paligemma_with_expert.paligemma.config.text_config.num_hidden_layers
    with torch.no_grad():
        prefix_out, _, states = trunk(model, prefix, pad, att, x_t, time)
    assert len(states) == depth + 1
    assert torch.equal(states[0], prefix)
    # the stack holds the trunk's own states, not a second computation of them
    normed, _ = model.paligemma_with_expert.paligemma.language_model.norm(states[-1], cond=None)
    assert torch.equal(normed, prefix_out)


def test_a_models_own_prefix_decodes_to_its_own_velocity():
    """The cross path with the same prefix in and out: identical bits, not merely close."""
    model = built_model(0)
    prefix, pad, att, x_t, time = pass_inputs(model)
    with torch.no_grad():
        _, suffix_out, states = trunk(model, prefix, pad, att, x_t, time)
        joint = decoded(model, suffix_out)
        cross = cross_velocity(model, states, pad, x_t, time)
        openpi_cache = denoise_step(model, pad, openpi_cached(model, prefix, pad, att), x_t, time)
    assert torch.equal(cross, joint)
    assert torch.equal(openpi_cache, joint)
    # and the cache holds what the joint loop projected, layer for layer
    cache = prefix_cache(model, states, pad)
    for index, (key, value) in enumerate(cache):
        assert key.shape[0] == BATCH, index
        assert key.shape[-2] == PREFIX, index
        assert key.dtype == torch.bfloat16, index
        assert value.dtype == torch.bfloat16, index


def test_another_models_prefix_moves_the_decode():
    """If it did not, AEFD would be a constant: the teacher's expert would never see the student."""
    teacher, student = built_model(0), built_model(1)
    teacher_inputs, student_inputs = pass_inputs(teacher), pass_inputs(student, seed=7)
    prefix, pad, att, x_t, time = teacher_inputs
    with torch.no_grad():
        _, suffix_out, own_states = trunk(teacher, prefix, pad, att, x_t, time)
        reference = decoded(teacher, suffix_out)
        other_states = trunk(student, *student_inputs)[2]
        same = cross_velocity(teacher, own_states, pad, x_t, time)
        other = cross_velocity(teacher, other_states, pad, x_t, time)
    assert torch.equal(same, reference)
    assert not torch.allclose(other, reference)
    assert torch.isfinite(other).all()


def test_a_padded_prefix_is_not_read_as_content():
    """Extra padded tokens carry no key/value: padding a prefix leaves the decode alone."""
    model = built_model(0)
    prefix, pad, att, x_t, time = pass_inputs(model)
    filler = torch.randn(BATCH, 3, prefix.shape[-1], device=DEVICE).to(prefix.dtype)
    padded = torch.cat([prefix, filler], dim=1)
    padded_pad = torch.cat([pad, torch.zeros(BATCH, 3, dtype=torch.bool, device=DEVICE)], dim=1)
    padded_att = torch.cat([att, torch.zeros(BATCH, 3, dtype=torch.bool, device=DEVICE)], dim=1)
    with torch.no_grad():
        _, _, states = trunk(model, prefix, pad, att, x_t, time)
        _, _, padded_states = trunk(model, padded, padded_pad, padded_att, x_t, time)
        plain = cross_velocity(model, states, pad, x_t, time)
        grown = cross_velocity(model, padded_states, padded_pad, x_t, time)
    torch.testing.assert_close(grown, plain, rtol=0, atol=1e-6)


def test_the_distillation_gradient_reaches_the_other_models_prefix_only():
    """The teacher is frozen: the gradient of the AEFD term lands on the prefix it read."""
    teacher, student = built_model(0), built_model(1)
    teacher.requires_grad_(False)
    student.requires_grad_(False)
    prefix, pad, att, x_t, time = pass_inputs(student)
    states = [state.detach().requires_grad_(True) for state in trunk(student, prefix, pad, att, x_t, time)[2]]
    with torch.no_grad():
        reference = cross_velocity(teacher, trunk(teacher, prefix, pad, att, x_t, time)[2], pad, x_t, time)
    cross = cross_velocity(teacher, states, pad, x_t, time)
    aefd_row_loss(cross, reference).mean().backward()

    assert any(state.grad is not None and state.grad.abs().sum() > 0 for state in states)
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert all(parameter.grad is None for parameter in student.parameters())
