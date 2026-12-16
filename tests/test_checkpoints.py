"""The released checkpoint's interface, and the two foreign layouts it has to load from.

Both tests exist because the same pi0.5 reaches this repository in three different containers and a
loader that silently accepts the wrong one produces a plausible score under the wrong contract.
"""

import pytest
import safetensors.torch
import torch

from aefd import model as model_api
from aefd.model import model_config, strip_root_prefix


class _Model:
    """Just enough of a model for :func:`strip_root_prefix`: the names it would load."""

    def __init__(self, names):
        self._names = names

    def state_dict(self):
        return {name: torch.zeros(1) for name in self._names}


def test_the_released_entry_decides_whether_the_state_prompt_is_on():
    """``Pi0Config(pi05=True)`` turns the state prompt on; OpenPI's LIBERO entry turns it off.

    An override in :func:`model_config` used to re-decide this for every checkpoint this repository
    staged, so released weights carried a contract the released entry does not use -- and, because
    the choice is saved into ``aefd.json`` and honoured unchanged at evaluation, the evaluation
    disagreed with the published one without anything looking wrong.
    """
    from openpi.training import config as _config

    released = _config.get_config("pi05_libero").model
    assert released.discrete_state_input is False
    config = model_config()
    assert config.discrete_state_input is released.discrete_state_input
    assert (config.action_horizon, config.max_token_len) == (10, 200)


def test_an_explicit_choice_still_wins():
    """The prompt stays addressable as an experiment, it just stops being the default."""
    assert model_config(discrete_state_input=True).discrete_state_input is True
    assert model_config(discrete_state_input=False).discrete_state_input is False


@pytest.mark.parametrize("layout", ["head", "embedding", "both"])
def test_mapped_checkpoint_restores_the_tied_embedding(tmp_path, monkeypatch, layout):
    class TinyPaligemma(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.embed_tokens = torch.nn.Embedding(4, 2)
            self.lm_head = torch.nn.Linear(2, 4, bias=False)

        def tie_weights(self):
            self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def construct(_config):
        net = torch.nn.Module()
        net.paligemma_with_expert = torch.nn.Module()
        net.paligemma_with_expert.paligemma = TinyPaligemma()
        return net

    monkeypatch.setattr(model_api, "PI0Pytorch", construct)
    monkeypatch.setattr(model_api, "set_attention", lambda *_: None)
    values = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    prefix = "paligemma_with_expert.paligemma."
    state = {}
    if layout != "embedding":
        state[prefix + "lm_head.weight"] = values.clone()
    if layout != "head":
        state[prefix + "model.language_model.embed_tokens.weight"] = values
    path = tmp_path / "model.safetensors"
    safetensors.torch.save_file(state, path)
    loaded = model_api.build_model(None, path, "cpu")
    tower = loaded.paligemma_with_expert.paligemma
    assert tower.lm_head.weight is tower.model.language_model.embed_tokens.weight
    assert tower.lm_head.weight.dtype == torch.bfloat16
    assert torch.equal(tower.lm_head.weight, values.bfloat16())
    safetensors.torch.save_file({}, path)
    with pytest.raises(ValueError, match="does not define"):
        model_api.build_model(None, path, "cpu")


def test_a_checkpoint_under_one_model_root_is_re_rooted():
    """``lerobot/pi05_libero*`` is the same 812 tensors under a single ``model.`` root."""
    model = _Model(["paligemma_with_expert.paligemma.lm_head.weight"])
    state = {"model.paligemma_with_expert.paligemma.lm_head.weight": torch.zeros(1),
             "model.action_in_proj.weight": torch.zeros(1)}
    stripped = strip_root_prefix(state, model)
    assert "paligemma_with_expert.paligemma.lm_head.weight" in stripped


def test_openpis_own_layout_is_left_alone():
    """Bare names already match, and a key that matches must not be rewritten."""
    model = _Model(["action_in_proj.weight"])
    state = {"action_in_proj.weight": torch.zeros(1)}
    assert strip_root_prefix(state, model) is state


def test_a_mismatch_is_not_papered_over():
    """Re-rooting is only for a root; a genuinely wrong checkpoint must stay wrong."""
    model = _Model(["action_in_proj.weight"])
    state = {"something.else.weight": torch.zeros(1)}
    assert strip_root_prefix(state, model) is state


def test_openpi_transformers_replacements_are_served_from_the_pinned_submodule():
    from transformers.models.gemma import modeling_gemma
    from transformers.models.siglip import check

    import aefd  # noqa: F401

    assert "third_party/openpi" in modeling_gemma.__file__
    assert "transformers_replace" in modeling_gemma.__file__
    assert "third_party/openpi" in check.__file__
