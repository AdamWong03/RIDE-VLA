"""Synthetic data checks for the optional training input changes. No model is built."""
import numpy as np
import pytest
import torch

from aefd.data.cache import write_episode
from aefd.data.pairset import WRIST_MASKED_CAMERAS, PairedDataset, collate
from aefd.model import device_tensor
from aefd.train import _tensor_collate, paired_loader
from tests.test_pairset import HORIZON, SIZE, SPACE, TASK, make_episode


@pytest.mark.parametrize("quality", [0, 95])
def test_clean_fm_omits_perturbed_and_wrist_streams_without_changing_samples(tmp_path, quality):
    for i in range(2):
        write_episode(tmp_path, make_episode(), i, quality=quality)
    options = {"space": SPACE, "image_size": SIZE, "fixed_pairing": True,
               "camera_names": WRIST_MASKED_CAMERAS, "paraphrases": {TASK: ["one", "two"]}}
    full = PairedDataset(tmp_path, **options)
    clean = PairedDataset(tmp_path, **options, include_perturbed=False)
    for i in (1, 4, 7, 10):
        expected, actual = full[i], clean[i]
        expected.pop("images_perturbed")
        assert expected.keys() == actual.keys()
        for key, value in actual.items():
            np.testing.assert_equal(value, expected[key])
    assert clean.stats() == full.stats()
    for episode in clean.cache.resident.values():
        assert tuple(episode.images) == WRIST_MASKED_CAMERAS
        assert all(not variant["images"] for variant in episode.variants)
    assert clean.cache.resident_bytes < full.cache.resident_bytes
    for part in clean.split_by_episode(0.5, seed=8):
        assert "images_perturbed" not in _tensor_collate([part[0]])
    with pytest.raises(ValueError, match="cannot mix"):
        collate([full[0], clean[0]])
    with pytest.raises(ValueError, match="both image views"):
        collate([clean[0]], pack_views=True)
    with pytest.raises(ValueError, match="at least one"):
        PairedDataset(tmp_path, **options, include_clean=False, include_perturbed=False)


@pytest.mark.parametrize("workers", [0, 1])
def test_packed_loader_stacks_clean_then_perturbed_before_pinning(tmp_path, workers):
    write_episode(tmp_path, make_episode(), 0, quality=95)
    dataset = PairedDataset(tmp_path, space=SPACE, image_size=SIZE, fixed_pairing=True,
                            camera_names=WRIST_MASKED_CAMERAS)
    loader = paired_loader(dataset, 4, workers=workers, seed=31, pack_views=True)
    batch = next(loader)
    assert "images_clean" not in batch
    assert "images_perturbed" not in batch
    expected = collate([dataset[m["frame"]] for m in batch["meta"]])
    pixels = batch["images_paired"]
    original = torch.cat([torch.from_numpy(expected[key]) for key in ("images_clean", "images_perturbed")])
    assert torch.equal(pixels, original)
    assert pixels.stride() == original.stride()
    assert pixels.dtype == torch.uint8
    if torch.cuda.is_available():
        assert pixels.is_pinned()
    for key in ("state", "actions", "prompt", "prompt_perturbed", "meta"):
        np.testing.assert_equal(np.asarray(batch[key]), np.asarray(expected[key]))


def test_fixed_collation_masks_only_synthetic_tail_steps(tmp_path):
    write_episode(tmp_path, make_episode(frames=5), 0, quality=95)
    dataset = PairedDataset(tmp_path, space=SPACE, image_size=SIZE, fixed_pairing=True, horizon=3)
    assert "action_mask" not in collate([dataset[0], dataset[2]], pack_views=True)
    packed = _tensor_collate([dataset[0], dataset[3], dataset[4]], pack_views=True)
    assert packed["action_mask"].dtype == torch.bool
    assert packed["action_mask"].squeeze(-1).tolist() == [[1, 1, 1], [1, 1, 0], [1, 0, 0]]
    assert torch.equal(packed["actions"][2, 0], packed["actions"][2, -1])


@pytest.mark.parametrize("quality", [0, 95])
def test_optional_nominal_arrays_preserve_student_stream(tmp_path, quality):
    for i in range(2):
        write_episode(tmp_path, make_episode(), i, quality=quality)
    args = {"space": SPACE, "horizon": HORIZON, "image_size": SIZE, "seed": 7,
                "paraphrases": {TASK: ["one", "two"]}, "paraphrase_prob": 0.6}
    full = PairedDataset(tmp_path, **args)
    reduced = PairedDataset(tmp_path, **args, include_clean=False)
    assert bool(reduced.cache.encoded()) == bool(quality)
    assert len(full) == len(reduced)
    for i in [0, 5, 10, 1, 0, 4, 6, 7, 11] * 3:
        expected, actual = full[i], reduced[i]
        assert "images_clean" in expected
        assert "images_clean" not in actual
        assert actual.keys() == expected.keys() - {"images_clean"}
        for key, value in actual.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, expected[key])
            else:
                assert value == expected[key]
    assert reduced.cache.resident_bytes < full.cache.resident_bytes
    assert all(not e.images for e in reduced.cache.resident.values())
    assert full.stats() == reduced.stats()
    for part in reduced.split_by_episode(0.5, seed=8):
        assert "images_clean" not in collate([part[0]])
    with pytest.raises(ValueError, match="cannot mix"):
        collate([full[0], reduced[0]])


@pytest.mark.parametrize("include_clean", [False, True])
def test_collate_tensors_and_prompts(tmp_path, include_clean):
    write_episode(tmp_path, make_episode(), 0, quality=95)
    data = PairedDataset(tmp_path, space=SPACE, image_size=SIZE, include_clean=include_clean)
    samples = [data[i] for i in (0, 1, 5)]
    arrays, batch = collate(samples), _tensor_collate(samples)
    assert batch.keys() == arrays.keys()
    for key, value in arrays.items():
        if isinstance(value, np.ndarray):
            assert isinstance(batch[key], torch.Tensor)
            assert batch[key].dtype == torch.from_numpy(value).dtype
            assert torch.equal(device_tensor(batch[key], "cpu", torch.float32),
                               device_tensor(value, "cpu", torch.float32))
        else:
            assert batch[key] == value
    assert batch["images_perturbed"].dtype == torch.uint8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pinning")
def test_loader_pins_and_preserves_pixels(tmp_path):
    write_episode(tmp_path, make_episode(), 0, quality=95)
    dataset = PairedDataset(tmp_path, space=SPACE, image_size=SIZE)
    batch = next(paired_loader(dataset, 2, workers=0, seed=9))
    for key in ("images_clean", "images_perturbed", "state", "actions"):
        assert batch[key].is_pinned()
        actual = device_tensor(batch[key], "cuda", torch.float32)
        expected = device_tensor(batch[key].numpy(), "cuda", torch.float32)
        assert torch.equal(actual, expected)
        assert actual.stride() == expected.stride()


@pytest.mark.parametrize("include_clean", [True, False])
def test_worker_ipc_preserves_numpy_layout_and_sample_order(tmp_path, include_clean):
    write_episode(tmp_path, make_episode(), 0, quality=95)

    def first_batch(fn):
        data = PairedDataset(tmp_path, space=SPACE, image_size=SIZE, seed=7,
                             include_clean=include_clean)
        loader = torch.utils.data.DataLoader(data, batch_size=3, num_workers=1, collate_fn=fn)
        return next(iter(loader))

    old, new = first_batch(collate), first_batch(_tensor_collate)
    assert old.keys() == new.keys()
    for key, original in old.items():
        if isinstance(original, np.ndarray):
            expected = torch.from_numpy(original)
            assert torch.equal(expected, new[key])
            assert expected.stride() == new[key].stride()
        else:
            assert original == new[key]
