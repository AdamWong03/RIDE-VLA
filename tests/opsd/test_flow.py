"""``opsd.flow`` against openpi on a small pi0.5 (gemma "dummy" variants). Needs the openpi env.

* ``velocity`` at openpi's own (noise, time) reproduces ``PI0Pytorch.forward``'s loss;
* ``sample_with_path`` returns openpi's ``sample_actions`` chunk, and its path is consistent
  with the Euler update;
* the reference slot with its mask off leaves the velocity unchanged (the student really
  cannot see the reference), and with its mask on it changes it.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("openpi")

from openpi.models import model as _model  # noqa: E402
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch  # noqa: E402

from opsd import REFERENCE_SLOT  # noqa: E402
from opsd.flow import sample_with_path, velocity  # noqa: E402
from opsd.inputs import model_config, with_reference_mask  # noqa: E402


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = model_config(4, paligemma_variant="dummy", action_expert_variant="dummy", dtype="float32")
    return PI0Pytorch(cfg).eval()


def _observation(cfg, batch=2, reference_on=False):
    torch.manual_seed(1)
    images = {k: torch.rand(batch, 3, 224, 224) * 2 - 1 for k in _model.IMAGE_KEYS}
    masks = {k: torch.ones(batch, dtype=torch.bool) for k in _model.IMAGE_KEYS}
    masks[REFERENCE_SLOT] = torch.full((batch,), reference_on)
    tokens = torch.randint(0, 100, (batch, cfg.max_token_len))
    token_mask = torch.ones(batch, cfg.max_token_len, dtype=torch.bool)
    token_mask[:, 20:] = False
    return _model.Observation(images=images, image_masks=masks, state=torch.zeros(batch, cfg.action_dim),
                              tokenized_prompt=tokens, tokenized_prompt_mask=token_mask)


def test_velocity_matches_openpi_forward(model):
    cfg = model.config
    obs = _observation(cfg)
    actions = torch.randn(2, cfg.action_horizon, cfg.action_dim)
    noise = torch.randn_like(actions)
    time = torch.tensor([0.3, 0.8])
    # train=True draws image augmentations; the same seed gives both calls the same draws
    torch.manual_seed(5)
    expected = model(obs, actions, noise=noise, time=time)  # openpi: mse(u_t, v_t), no reduction
    x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
    torch.manual_seed(5)
    v = velocity(model, obs, x_t, time, train=True)
    torch.testing.assert_close((noise - actions - v) ** 2, expected, rtol=1e-4, atol=1e-5)


def test_sample_with_path_matches_openpi(model):
    cfg = model.config
    obs = _observation(cfg)
    noise = torch.randn(2, cfg.action_horizon, cfg.action_dim)
    expected = model.sample_actions("cpu", obs, noise=noise, num_steps=10)
    x0, path, times = sample_with_path(model, obs, noise, num_steps=10)
    torch.testing.assert_close(x0, expected)
    assert path.shape == (10, 2, cfg.action_horizon, cfg.action_dim)
    torch.testing.assert_close(path[0], noise)
    torch.testing.assert_close(times[0], torch.tensor(1.0))
    # the recorded state and velocity reproduce the next state
    v = velocity(model, obs, path[3], times[3].expand(2), train=False)
    torch.testing.assert_close(path[3] - 0.1 * v, path[4], rtol=1e-4, atol=1e-4)


def test_reference_is_invisible_when_masked(model):
    cfg = model.config
    obs = _observation(cfg, reference_on=False)
    x_t = torch.randn(2, cfg.action_horizon, cfg.action_dim)
    time = torch.tensor([0.5, 0.5])
    v_off = velocity(model, obs, x_t, time, train=False)
    changed = dict(obs.images)
    changed[REFERENCE_SLOT] = torch.rand_like(changed[REFERENCE_SLOT])
    import dataclasses

    v_off_other_frame = velocity(model, dataclasses.replace(obs, images=changed), x_t, time, train=False)
    torch.testing.assert_close(v_off, v_off_other_frame)
    v_on = velocity(model, with_reference_mask(obs, torch.tensor([True, True])), x_t, time, train=False)
    assert (v_on - v_off).abs().max() > 1e-6
