import json

import numpy as np
import pytest
import safetensors.torch
import torch
from torch import nn

from aefd import model
from aefd.checkpoint import export
from aefd.data.cache import sha256
from aefd.recipe import INPUT_CONTRACT, STATS


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.paligemma_with_expert = nn.Module()
        self.paligemma_with_expert.paligemma = nn.Module()
        pali = self.paligemma_with_expert.paligemma
        pali.language_model = nn.Module()
        embed = nn.Embedding(50, 16, padding_idx=0)
        pali.language_model.embed_tokens = embed
        pali.lm_head = nn.Linear(16, 50, bias=False)
        pali.lm_head.weight = embed.weight
        self.head = nn.Linear(16, 7)


def test_compact_tokens_roundtrip_and_restore_unseen_rows(tmp_path, monkeypatch):
    init = tmp_path / "init"
    (init / STATS).parent.mkdir(parents=True)
    (init / STATS).write_text('{"norm_stats": {}}')
    ids = np.array([[49, 2, 0, 0], [7, 11, 2, 0]])
    monkeypatch.setattr(model, "tokenize", lambda _: (ids, ids > 0))
    policy = Tiny().bfloat16()
    pali = policy.paligemma_with_expert.paligemma
    original = pali.lm_head.weight.detach().clone()
    bank, vocabulary = model.prepare_prompts(policy, ["red cup", "plate"])
    assert bank.protected.tolist() == [True, False]
    assert bank.ids.shape == (2, 3)
    assert len(vocabulary.weight) == 5
    assert torch.equal(vocabulary.weight[bank.ids], original[ids[:, :3]])
    for folder, value in (("final", 3), ("final_ema", 8)):
        with torch.no_grad():
            vocabulary.weight[bank.ids[0, 0]] = value
        path = tmp_path / folder
        export(path, policy, vocabulary, init, {"arm": "G1"})
        restored = Tiny().bfloat16()
        safetensors.torch.load_model(restored, path / "model.safetensors", strict=True)
        table = restored.paligemma_with_expert.paligemma.lm_head.weight
        expected = original.clone()
        expected[49] = value
        assert torch.equal(table, expected)
        assert (path / STATS).read_bytes() == (init / STATS).read_bytes()
        meta = json.loads((path / "aefd.json").read_text())
        assert meta["input_contract"] == INPUT_CONTRACT
        assert meta["weights_sha256"] == sha256(path / "model.safetensors")
    with pytest.raises(FileExistsError):
        export(tmp_path / "final", policy, vocabulary, init, {})
