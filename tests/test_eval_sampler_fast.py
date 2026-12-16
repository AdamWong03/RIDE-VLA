"""Small CPU checks for the Euler loop and batch output conversion."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aefd import flow
from aefd.eval.libero_plus import unnormalize_actions
from aefd.model import CAMERA_SLOTS


@pytest.mark.parametrize("steps", [1, 2, 3, 5, 7, 10, 16, 23, 50])
def test_euler_times_and_results_match_the_scalar_loop(monkeypatch, steps):
    noise = torch.arange(24, dtype=torch.float32).reshape(3, 4, 2)
    model = SimpleNamespace(embed_prefix=lambda *_: (None, None, None))
    seen = []

    def prepare(_model, _obs, *, image_keys, trim_masked):
        seen.append((image_keys, trim_masked))
        return [None] * 5

    def denoise(_model, _pad, _cache, x, t):
        return x * 0.25 + t[:, None, None]

    monkeypatch.setattr(flow, "preprocess", prepare)
    monkeypatch.setattr(flow, "prefix_cache", lambda *_: None)
    monkeypatch.setattr(flow, "denoise_step", denoise)
    dt, t = torch.tensor(-1.0 / steps, dtype=torch.float32), torch.tensor(1.0, dtype=torch.float32)
    x, path, times = noise, [], []
    while t >= -dt / 2:
        path.append(x)
        times.append(t.clone())
        x = x + dt * denoise(None, None, None, x, t.expand(len(x)))
        t = t + dt
    actual, states, ticks = flow.sample_with_path(model, None, noise, num_steps=steps)
    assert torch.equal(states, torch.stack(path))
    assert torch.equal(ticks, torch.stack(times))
    assert torch.equal(actual, x)
    result, states, ticks = flow.sample_with_path(
        model, None, noise, num_steps=steps, collect_path=False, image_keys=CAMERA_SLOTS)
    assert seen == [(None, True), (CAMERA_SLOTS, False)]
    assert states is None
    assert ticks is None
    assert torch.equal(result, x)


@pytest.mark.parametrize("steps", [0, -1])
def test_bad_flow_steps_are_rejected_before_preprocessing(steps):
    with pytest.raises(ValueError, match="num_steps"):
        flow.sample_with_path(None, None, torch.zeros(1), num_steps=steps)


@pytest.mark.parametrize("batch", [1, 4, 7, 16])
def test_unnormalize_batch_matches_rows(batch):
    rng = np.random.default_rng(71)
    values = rng.standard_normal((batch, 10, 32)).astype(np.float32)[..., :7]
    stats = {"actions": SimpleNamespace(q01=-rng.random(7), q99=rng.random(7))}
    expected = np.stack([unnormalize_actions(x, stats) for x in values])
    np.testing.assert_array_equal(unnormalize_actions(values, stats), expected)
