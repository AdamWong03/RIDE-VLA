import json
from types import SimpleNamespace

import numpy as np
import pytest

from aefd.data.cache import CAMERAS, FORMAT, QUALITY, ROW, FrameWriter, Shard, manifest, sha256
from aefd.data.pairset import Batches, Pairs
from aefd.data.scene import SIDE
from aefd.recipe import Arm


@pytest.fixture
def cache(tmp_path):
    folder = tmp_path / "libero_goal" / "open_drawer"
    folder.mkdir(parents=True)
    rows = np.zeros(5, dtype=ROW)
    rows["last"] = [2, 2, 2, 4, 4]
    rows["action"] = np.arange(5)[:, None]
    clean = np.zeros((SIDE, SIDE, 3), dtype=np.uint8)
    clean[:60] = [255, 0, 0]
    wrist = np.full_like(clean, [0, 255, 0])
    moved = np.full_like(clean, [0, 0, 255])
    with (folder / "frames.bin").open("wb") as stream:
        writer = FrameWriter(stream)
        for row in rows:
            writer.write(
                [(clean, wrist), (moved, wrist), (moved, clean), (moved, wrist), (moved, wrist)], row["images"]
            )
    np.save(folder / "index.npy", rows)
    meta = {
        "key": "libero_goal/open_drawer",
        "prompt": "open drawer",
        "frames": len(rows),
        "bytes": writer.pos,
        "index_sha256": sha256(folder / "index.npy"),
    }
    payload = {
        "format": FORMAT,
        "quality": QUALITY,
        "side": SIDE,
        "variants": 4,
        "cameras": list(CAMERAS),
        "tasks": [meta],
        "frames": len(rows),
        "smoke": True,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(payload))
    stats = {"actions": SimpleNamespace(q01=-np.ones(7), q99=np.ones(7))}
    return tmp_path, meta, stats


def test_dual_rgb_order_rotation_and_wrist_reuse(cache, monkeypatch):
    root, meta, _ = cache
    shard = Shard(root / meta["key"], meta)
    calls = []
    original = shard.image

    def read(address):
        calls.append(address[0])
        return original(address)

    monkeypatch.setattr(shard, "image", read)
    pixels, clean = shard.views(0, 1, teacher=True)
    assert len(calls) == len(set(calls)) == 3
    assert pixels.shape == (2, 3, 224, 224)
    assert np.argmax(pixels[0, :, 0, 0]) == 2
    assert np.argmax(clean[0, :, -1, -1]) == 0
    assert clean[0, :, 0, 0].max() < 5
    np.testing.assert_array_equal(pixels[1], clean[1])
    calls.clear()
    shard.views(0, 2, teacher=True)
    assert len(calls) == 4
    calls.clear()
    shard.views(0, 0, teacher=True)
    assert len(calls) == 2


@pytest.mark.parametrize("arm", list(Arm))
def test_terminal_chunk_stays_in_episode_and_only_g2_loads_reference(cache, arm):
    root, _, stats = cache
    data = Pairs(root, manifest(root)[0], stats, arm)
    sample = data[1, 3]
    assert ("reference" in sample) == (arm is Arm.DIRECT_VEL)
    assert not sample["clean"]
    assert sample["actions"].shape == (10, 7)
    np.testing.assert_allclose(sample["actions"][:, 1], [1] + [2] * 9, atol=2e-6)
    np.testing.assert_allclose(data[4, 0]["actions"], 4, atol=3e-6)
    if arm is Arm.DIRECT_VEL:
        clean = data[0, 0]
        np.testing.assert_array_equal(clean["reference"], clean["images"])


def test_invalid_manifest_and_tampered_indices_are_rejected(cache):
    root, meta, stats = cache
    inventory, digest = manifest(root)
    assert digest == sha256(root / "manifest.json")
    (root / meta["key"] / "index.npy").write_bytes(b"broken")
    with pytest.raises(ValueError, match="digest"):
        Pairs(root, inventory, stats, Arm.FM)
    inventory["cameras"] = ["agentview"]
    (root / "manifest.json").write_text(json.dumps(inventory))
    with pytest.raises(ValueError, match="dual-camera"):
        manifest(root)


def test_clean_mix_is_stratified_replayable_and_independent_by_rank():
    def draw(rank):
        return list(Batches(frames=400, batch=8, steps=1000, seed=42, rank=rank))

    batches = draw(0)
    assert batches == draw(0)
    assert batches != draw(1)
    slots = np.array(batches)[:, :, 1]
    assert set(slots.ravel()) == set(range(5))
    assert set((slots == 0).sum(axis=1)) == {2, 3}
    assert (slots == 0).mean() == pytest.approx(0.3, abs=0.01)
