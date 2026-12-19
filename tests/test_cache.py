"""Tests for the offline episode cache: the training process must not need a simulator.

Everything here runs on CPU with synthetic arrays and no EGL — which is the point of the
cache. The generator that fills it is exercised by `aefd.data.render_cache`, whose output
is validated here by a round trip through `write_episode`/`read_episode`.
"""
from __future__ import annotations

import weakref
from dataclasses import dataclass

import numpy as np
import pytest

from aefd.data.cache import (
    EpisodeCache,
    read_episode,
    write_episode,
)

CAMS = ("agentview_image", "robot0_eye_in_hand_image")


@dataclass
class FakeDemo:
    suite: str
    task: str
    source: str
    seed: int
    proprio: np.ndarray
    actions: np.ndarray
    images: dict
    perturbed_variants: list


def frames_like_video(rng, count: int, size: int, offset: int = 0) -> np.ndarray:
    """Smooth gradient + light noise: a render, not sensor noise, which JPEG keeps well."""
    ramp = np.linspace(0, 255, size, dtype=np.float64)
    base = ramp[None, :] * 0.6 + ramp[:, None] * 0.4          # (size, size)
    base = np.repeat(base[:, :, None], 3, axis=2)            # (size, size, 3)
    out = np.empty((count, size, size, 3), dtype=np.uint8)
    for index in range(count):
        frame = np.clip(base + offset + index * 2, 0, 255)
        noise = rng.normal(0, 1.5, size=(size, size, 3))
        out[index] = np.clip(frame + noise, 0, 255).astype(np.uint8)
    return out


def make_demo(frames: int = 12, variants: int = 2, seed: int = 0, size: int = 4) -> FakeDemo:
    rng = np.random.default_rng(seed)
    proprio = np.tile(np.array([0.0, 0.0, 1.0, 3.14, 0.0, 0.0, 0.039, -0.039]), (frames, 1))
    actions = np.tile(np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]), (frames, 1))
    actions[:, 0] += 0.01 * np.arange(frames)
    images = {key: frames_like_video(rng, frames, size) for key in CAMS}
    variant_list = [
        {"images": {key: frames_like_video(rng, frames, size, offset=20)
                    for key in CAMS},
         "perturbation": {"category": category, "severity": "mild"}}
        for category in ("camera", "lighting")[:variants]
    ]
    return FakeDemo(suite="libero_goal", task="put the cream cheese in the bowl",
                    source="robot_init", seed=seed, proprio=proprio, actions=actions,
                    images=images, perturbed_variants=variant_list)


def test_write_then_read_is_lossless(tmp_path):
    demo = make_demo()
    path = write_episode(tmp_path, demo, 0)
    episode = read_episode(path)
    np.testing.assert_allclose(episode.proprio, demo.proprio)
    np.testing.assert_allclose(episode.actions, demo.actions)
    for key in CAMS:
        # JPEG by default: decode the frame a sample would use, not the whole stream
        decoded = np.asarray(episode.images[key].frame(3))
        assert decoded.shape == demo.images[key][3].shape
        assert np.abs(decoded.astype(int) - demo.images[key][3].astype(int)).mean() < 8
    assert episode.task == demo.task
    assert episode.source == demo.source
    assert len(episode.variants) == 2
    assert [v["perturbation"]["category"] for v in episode.variants] == ["camera", "lighting"]
    variant_frame = np.asarray(episode.variants[0]["images"][CAMS[0]].frame(3))
    assert np.abs(variant_frame.astype(int)
                  - demo.perturbed_variants[0]["images"][CAMS[0]][3].astype(int)).mean() < 8


def test_a_cache_of_the_wrong_width_is_refused(tmp_path):
    demo = make_demo()
    demo.actions = demo.actions[:, :6]
    path = write_episode(tmp_path, demo, 0, quality=0)
    with pytest.raises(ValueError, match="actions must be"):
        read_episode(path)


def test_missing_cache_directory_says_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="generate_episodes"):
        EpisodeCache(tmp_path / "nope")


def test_empty_cache_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"no \.npz"):
        EpisodeCache(tmp_path)


def test_cache_keeps_only_the_resident_window(tmp_path):
    for index in range(5):
        write_episode(tmp_path, make_demo(seed=index), index)
    cache = EpisodeCache(tmp_path, max_resident=2)
    assert len(cache) == 5
    for path in cache.paths:
        cache.get(path)
    assert cache.summary()["resident"] == 2


@pytest.mark.parametrize("compressed", [False, True])
def test_cached_jpeg_views_survive_eviction_and_match_full_read(tmp_path, compressed):
    path = write_episode(tmp_path, make_demo(size=48), 0)
    if compressed:
        with np.load(path, allow_pickle=False) as handle:
            payload = dict(handle)
        np.savez_compressed(path, **payload)
    other = write_episode(tmp_path, make_demo(seed=2), 1)
    cache = EpisodeCache(tmp_path, max_resident=1)
    actual = cache.get(path)
    expected = read_episode(path)
    cache.get(other)
    assert path not in cache.resident
    assert actual.nbytes == expected.nbytes
    for view, ref in zip([actual.images, *(v["images"] for v in actual.variants)],
                         [expected.images, *(v["images"] for v in expected.variants)], strict=True):
        for key in CAMS:
            if not compressed:
                assert not view[key].blob.flags.writeable
            np.testing.assert_array_equal(view[key].blob, ref[key].blob)
            for i in (0, 4, actual.length - 1):
                np.testing.assert_array_equal(np.asarray(view[key].frame(i)), np.asarray(ref[key].frame(i)))


def test_cached_jpeg_rejects_truncated_offsets(tmp_path):
    path = write_episode(tmp_path, make_demo(), 0)
    with np.load(path, allow_pickle=False) as handle:
        payload = dict(handle)
    payload[f"img_{CAMS[0]}offsets"][-1] -= 1
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="invalid JPEG stream"):
        EpisodeCache(tmp_path).get(path)


@pytest.mark.parametrize(("clean", "perturbed"), [(True, False), (False, True), (True, True)])
def test_fixed_cache_reopens_only_selected_jpegs_without_an_open_mapping(
        tmp_path, monkeypatch, clean, perturbed):
    demo = make_demo(size=24)
    demo.states = np.arange(24, dtype=np.float64).reshape(12, 2)
    path = write_episode(tmp_path, demo, 0)
    other = write_episode(tmp_path, make_demo(seed=2), 1)
    cache = EpisodeCache(tmp_path, max_resident=1, include_clean=clean,
                         include_perturbed=perturbed, camera_names=CAMS[:1], retain_index=True)
    expected = read_episode(path)
    episode = cache.get(path)
    assert set(episode.images) == ({CAMS[0]} if clean else set())
    assert all(set(v["images"]) == ({CAMS[0]} if perturbed else set()) for v in episode.variants)
    mapping = weakref.ref((episode.images if clean else episode.variants[0]["images"])[CAMS[0]].blob.base.obj)
    del episode
    cache.get(other)
    assert mapping() is None

    def unexpected_read(*args, **kwargs):
        pytest.fail("reopening an indexed episode should not parse the NPZ again")

    monkeypatch.setattr(np, "load", unexpected_read)
    reopened = cache.get(path)
    assert cache.get(path) is reopened
    assert reopened.seed == expected.seed
    np.testing.assert_array_equal(reopened.proprio, expected.proprio)
    np.testing.assert_array_equal(reopened.actions, expected.actions)
    np.testing.assert_array_equal(reopened.states, expected.states)
    assert [v["perturbation"] for v in reopened.variants] == [v["perturbation"] for v in expected.variants]
    for views, full, enabled in [(reopened.images, expected.images, clean), *[
        (v["images"], ref["images"], perturbed)
        for v, ref in zip(reopened.variants, expected.variants, strict=True)
    ]]:
        assert set(views) == ({CAMS[0]} if enabled else set())
        if enabled:
            assert not views[CAMS[0]].blob.flags.writeable
            np.testing.assert_array_equal(views[CAMS[0]].blob, full[CAMS[0]].blob)
            np.testing.assert_array_equal(views[CAMS[0]].frame(3), full[CAMS[0]].frame(3))


@pytest.mark.parametrize("compressed", [True, False])
def test_retained_index_falls_back_to_reader_for_raw_or_deflated_members(tmp_path, compressed):
    path = write_episode(tmp_path, make_demo(), 0, quality=95 if compressed else 0)
    if compressed:
        with np.load(path, allow_pickle=False) as archive:
            payload = dict(archive)
        np.savez_compressed(path, **payload)
    other = write_episode(tmp_path, make_demo(seed=2), 1)
    cache = EpisodeCache(tmp_path, max_resident=1, retain_index=True)
    expected = cache.get(path).images[CAMS[0]].frame(0)
    cache.get(other)
    assert not cache._indices
    np.testing.assert_array_equal(cache.get(path).images[CAMS[0]].frame(0), expected)


def test_retained_index_is_bounded_and_charged_to_worker_budget(tmp_path):
    paths = [write_episode(tmp_path, make_demo(seed=i), i) for i in range(6)]
    cache = EpisodeCache(tmp_path, max_resident=1, max_bytes=80_000, retain_index=True)
    for path in paths * 2:
        cache.get(path)
        assert cache._index_bytes == sum(index.nbytes for index in cache._indices.values())
        assert cache._index_bytes <= cache._index_budget
        assert cache._index_bytes + cache.resident_bytes <= cache.max_bytes
    assert 0 < len(cache._indices) < len(paths) - 1
    assert paths[-2] in cache._indices
    assert paths[-1] not in cache._indices


def test_only_accepted_episodes_are_in_the_cache(tmp_path):
    """The cache is written from successes only; nothing here may resurrect a failure."""
    write_episode(tmp_path, make_demo(), 0)
    cache = EpisodeCache(tmp_path)
    assert all(path.exists() for path in cache.paths)
    assert len(cache) == 1


def test_cache_reads_the_sharded_layout_of_the_parallel_generator(tmp_path):
    """`generate_episode_cache.sh` writes shard_XX/; there is deliberately nothing to merge."""
    (tmp_path / "shard_00").mkdir()
    (tmp_path / "shard_01").mkdir()
    write_episode(tmp_path / "shard_00", make_demo(seed=0), 0)
    write_episode(tmp_path / "shard_01", make_demo(seed=1), 0)
    cache = EpisodeCache(tmp_path)
    assert len(cache) == 2
    assert cache.summary()["tasks"] == 1


def test_compressed_storage_is_much_smaller_and_still_lossless_enough(tmp_path):
    """114 MB per episode is what made a random pick cost 333 ms over the filesystem."""
    demo = make_demo(frames=40, variants=2, size=96)
    raw = write_episode(tmp_path / "raw", demo, 0, quality=0)
    jpeg = write_episode(tmp_path / "jpeg", demo, 0, quality=95)
    raw_size, jpeg_size = raw.stat().st_size, jpeg.stat().st_size
    assert jpeg_size < raw_size / 5, f"{jpeg_size} vs {raw_size}: compression did nothing"
    # the same frame, within JPEG noise
    a = np.asarray(read_episode(raw).images[CAMS[0]].frame(7)).astype(int)
    b = np.asarray(read_episode(jpeg).images[CAMS[0]].frame(7)).astype(int)
    assert np.abs(a - b).mean() < 8
    # and both encode the same number of frames
    assert read_episode(jpeg).images[CAMS[0]].length == 40


def test_a_raw_cache_still_loads(tmp_path):
    """Caches written before compression existed must not be invalidated."""
    demo = make_demo(variants=1)
    path = write_episode(tmp_path, demo, 0, quality=0)
    episode = read_episode(path)
    assert episode.images[CAMS[0]].encoded is False
    np.testing.assert_array_equal(np.asarray(episode.images[CAMS[0]].frame(2)),
                                  demo.images[CAMS[0]][2])
    assert episode.variants[0]["images"][CAMS[0]].encoded is False


def test_the_whole_cache_stays_resident_by_default(tmp_path):
    """With a byte budget instead of a 16-episode window, a random pick is a decode, not a read."""
    for index in range(40):
        write_episode(tmp_path, make_demo(seed=index), index)
    cache = EpisodeCache(tmp_path)
    cache.preload()
    assert cache.summary()["resident"] == 40
    path = cache.paths[7]
    before = cache.summary()["resident_mib"]
    cache.get(path)
    assert cache.summary()["resident_mib"] == before
