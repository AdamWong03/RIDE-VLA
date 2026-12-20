"""Training/evaluation contract, exercised through the real dataset and tokenizer formatting."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from openpi.models.tokenizer import PaligemmaTokenizer

from aefd.data.pairset import PairedDataset, collate
from aefd.data.space import DatasetSpace
from aefd.eval.libero_plus import policy_batch
from aefd.model import CAMERA_SLOTS, CLEAN, PERTURBED, Augmentation, Inputs
from tests.test_pairset import HORIZON, SIZE, SPACE, build_cache


class TextEncoder:
    """Replace only SentencePiece's file-backed encoding; keep OpenPI's prompt/discretisation."""

    def encode(self, text, *, add_bos=False):
        return ([1] if add_bos else []) + list(text.encode())


def statistics():
    return {"state": SimpleNamespace(q01=SPACE.state_q01, q99=SPACE.state_q99),
            "actions": SimpleNamespace(q01=SPACE.action_q01, q99=SPACE.action_q99)}


@pytest.mark.parametrize("discrete", [True, False])
def test_training_and_eval_produce_identical_state_tokens(tmp_path, monkeypatch, discrete):
    episodes = build_cache(tmp_path, episodes=1)
    sample = PairedDataset(tmp_path, space=SPACE, horizon=HORIZON, image_size=SIZE)[1]
    raw = episodes[0].proprio[sample["meta"]["frame"]].astype(np.float32)
    training = collate([sample])
    evaluation = policy_batch([(sample[CLEAN], raw, sample["prompt"])])
    tokenizer = PaligemmaTokenizer.__new__(PaligemmaTokenizer)
    tokenizer._max_len = 200
    tokenizer._tokenizer = TextEncoder()
    monkeypatch.setattr("aefd.model.make_tokenizer", lambda _: tokenizer)
    inputs = Inputs(statistics(), discrete_state=discrete)
    train_obs = inputs.observation(training, image_key=CLEAN, device="cpu")
    eval_obs = inputs.observation(evaluation, image_key=PERTURBED, device="cpu")
    torch.testing.assert_close(train_obs.state, eval_obs.state, rtol=0, atol=0)
    assert torch.equal(train_obs.tokenized_prompt, eval_obs.tokenized_prompt)
    assert torch.equal(train_obs.tokenized_prompt_mask, eval_obs.tokenized_prompt_mask)
    low, high = SPACE.state_q01.astype(np.float32), SPACE.state_q99.astype(np.float32)
    expected = (raw - low) / (high - low + 1e-6) * 2 - 1
    np.testing.assert_allclose(train_obs.state[0, :8].numpy(), expected, rtol=1e-6)
    tokens, _ = tokenizer.tokenize(sample["prompt"], expected if discrete else None)
    np.testing.assert_array_equal(train_obs.tokenized_prompt[0].numpy(), tokens)
    assert torch.count_nonzero(train_obs.state[..., 8:]) == 0
    np.testing.assert_array_equal(training["state"][0], raw)


def test_training_and_eval_build_from_the_same_loaded_norm_stats():
    space = DatasetSpace.from_norm_stats(statistics())
    for name in ("state_q01", "state_q99", "action_q01", "action_q99"):
        np.testing.assert_array_equal(getattr(space, name), getattr(SPACE, name))


@pytest.mark.parametrize("key", ["state", "actions"])
def test_dataset_space_rejects_invalid_norm_stats(key):
    stats = statistics()
    stats[key].q99 = np.array(stats[key].q99, copy=True)
    stats[key].q99[0] = stats[key].q01[0] - 1.0
    with pytest.raises(ValueError, match="q99 < q01"):
        DatasetSpace.from_norm_stats(stats)


def test_the_online_augmentation_reaches_the_pixels_only_when_it_is_passed(tmp_path, monkeypatch):
    build_cache(tmp_path, episodes=1)
    batch = collate([PairedDataset(tmp_path, space=SPACE, horizon=HORIZON, image_size=SIZE)[0]])
    tokenizer = PaligemmaTokenizer.__new__(PaligemmaTokenizer)
    tokenizer._max_len = 200
    tokenizer._tokenizer = TextEncoder()
    monkeypatch.setattr("aefd.model.make_tokenizer", lambda _: tokenizer)
    inputs = Inputs(statistics())
    plain = inputs.observation(batch, image_key=PERTURBED, device="cpu")
    # the default is None, and that path must stay bit-for-bit what evaluation and the reference see
    again = inputs.observation(batch, image_key=PERTURBED, device="cpu")
    drawn = Augmentation(rows=torch.tensor([True]), color_protected=torch.tensor([False]))
    augmented = inputs.observation(batch, image_key=PERTURBED, device="cpu", augment=drawn)
    for slot in CAMERA_SLOTS:
        assert torch.equal(plain.images[slot], again.images[slot])
        assert not torch.equal(plain.images[slot], augmented.images[slot])


def test_training_token_limit_keeps_valid_tokens_and_rejects_truncation(monkeypatch):
    def make_tokenizer(limit):
        tokenizer = PaligemmaTokenizer.__new__(PaligemmaTokenizer)
        tokenizer._max_len = limit
        tokenizer._tokenizer = TextEncoder()
        return tokenizer

    monkeypatch.setattr("aefd.model.make_tokenizer", make_tokenizer)
    inputs = Inputs(statistics(), discrete_state=False, max_token_len=48, reject_truncation=True)
    tokens, mask = inputs.prompt(["move the block"], "cpu")
    assert tokens.shape == (1, 48)
    assert int(mask.sum()) < 48
    full = Inputs(statistics(), discrete_state=False, max_token_len=200)
    full_tokens, full_mask = full.prompt(["move the block"], "cpu")
    valid = int(mask.sum())
    assert torch.equal(tokens[:, :valid], full_tokens[:, :valid])
    assert int(full_mask.sum()) == valid
    # BOS and the newline add two tokens. A full 32-token row is present
    # in the real paraphrase bank and must survive both training paths.
    exact = Inputs(statistics(), discrete_state=False, max_token_len=32, reject_truncation=True)
    text = "x" * 30
    exact.bank_arrays({"move": [text]}, check_limit=True)
    with pytest.raises(ValueError, match="training limit"):
        exact.bank_arrays({"move": [text + "x"]}, check_limit=True)
    for encoder in (exact, exact.with_packed_prompts({"move": [text, text + "x"]})):
        x, m = encoder.prompt([text, "move"], "cpu")
        assert x.is_contiguous()
        assert m.is_contiguous()
        assert m[0].all()
        assert torch.equal(x[0], full.prompt([text], "cpu")[0][0, :32])
        with pytest.raises(ValueError, match="training limit"):
            encoder.prompt([text + "x"], "cpu")
    with pytest.raises(ValueError, match="training limit"):
        inputs.prompt(["x" * 60], "cpu")

    packed = inputs.with_packed_prompts({"move the block": ["move it"]})
    assert packed.packed_token_len == 16
    short, short_mask = packed.prompt(["move the block"], "cpu")
    assert torch.equal(short, tokens[:, :16])
    assert torch.equal(short_mask, mask[:, :16])
    with pytest.raises(ValueError, match="fixed bank width"):
        packed.prompt(["x" * 16], "cpu")
    with pytest.raises(ValueError, match="training limit"):
        packed.prompt(["x" * 60], "cpu")
