"""pi0.5 slices its padded action dims back to the dataset's action width.

Regression test for the first ``eval_action_model`` call of a pi0.5 run:

    ValueError: operands could not be broadcast together with shapes (4, 8, 32) (4, 8, 7)

``framework.action_dim: 32`` is the *head* width (the released pi0.5
``action_in_proj``/``action_out_proj`` are 32-wide and actions are zero-padded to
fit), while LIBERO's chunks, its q99 statistics and the trainer's ``mse_score``
all speak 7 channels.  ``predict_action`` therefore has to truncate.

These cases are CPU-only and never build the 3.3B model: the attr-only methods are
called unbound on a stub, and the flow sampler is monkeypatched away.
"""

from __future__ import annotations

import numpy as np
import pytest
from omegaconf import OmegaConf

from ride_vla.frameworks.pi05_intent import PI05Intent, _mixture_action_dim


def fake_model(action_dim=32, data_mix="openpi_libero_all", action_dim_output=None):
    """Only the attributes ``output_action_dim`` / ``predict_action`` touch."""
    framework = {"action_dim": action_dim}
    if action_dim_output is not None:
        framework["action_dim_output"] = action_dim_output
    return OmegaConf.create({"framework": framework, "datasets": {"vla_data": {"data_mix": data_mix}}})


class Stub(PI05Intent):
    """A real subclass (so ``super()`` resolves) with the 3.3B ``__init__`` skipped."""

    def __init__(self, config, action_dim=32):
        self.config = config
        self.action_dim = action_dim


def test_libero_mixture_reports_seven_actions():
    assert _mixture_action_dim("openpi_libero_all") == 7


def test_unknown_mixture_does_not_guess():
    assert _mixture_action_dim(None) is None
    assert _mixture_action_dim("not_a_registered_mix") is None


def test_output_dim_comes_from_the_data_mix():
    assert PI05Intent.output_action_dim(Stub(fake_model())) == 7


def test_explicit_config_wins_over_the_mixture():
    stub = Stub(fake_model(data_mix="not_a_registered_mix", action_dim_output=7))
    assert PI05Intent.output_action_dim(stub) == 7


def test_output_width_above_the_head_is_rejected():
    stub = Stub(fake_model(action_dim_output=64))
    with pytest.raises(ValueError, match="outside"):
        PI05Intent.output_action_dim(stub)


def test_unresolved_width_keeps_the_padded_head(monkeypatch):
    stub = Stub(fake_model(data_mix=None))
    assert PI05Intent.output_action_dim(stub) is None


def test_predict_action_truncates_padded_dims(monkeypatch):
    from starVLA.model.framework.VLM4A.PI0 import PI0

    padded = np.zeros((2, 8, 32), dtype=np.float32)
    padded[..., :7] = np.arange(2 * 8 * 7, dtype=np.float32).reshape(2, 8, 7)
    monkeypatch.setattr(PI0, "predict_action", lambda self, examples=None, **kw: {"normalized_actions": padded})

    out = PI05Intent.predict_action(Stub(fake_model()), examples=[{}, {}])

    assert out["normalized_actions"].shape == (2, 8, 7)
    # The truncation keeps the real channels, in order, and nothing else.
    assert np.array_equal(out["normalized_actions"], padded[..., :7])
    # The caller's array is not mutated in place.
    assert padded.shape == (2, 8, 32)


def test_predict_action_is_a_noop_when_the_head_is_already_unpadded(monkeypatch):
    from starVLA.model.framework.VLM4A.PI0 import PI0

    exact = np.zeros((1, 8, 7), dtype=np.float32)
    monkeypatch.setattr(PI0, "predict_action", lambda self, examples=None, **kw: {"normalized_actions": exact})

    out = PI05Intent.predict_action(Stub(fake_model(action_dim=7)), examples=[{}])

    assert out["normalized_actions"].shape == (1, 8, 7)
