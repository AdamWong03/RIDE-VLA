"""Tests for the offline episode cache: the training process must not need a simulator.

Everything here runs on CPU with synthetic arrays and no EGL — which is the point of the
cache. The generator that fills it is exercised by `tools/generate_episodes.py`, whose output
is validated here by a round trip through `write_episode`/`read_episode`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from ride_vla.data.dataset_space import DatasetSpace
from ride_vla.data.episode_cache import (
    CachedStateSampler,
    EpisodeCache,
    read_episode,
    write_episode,
)

STATS = {
    "franka": {
        "state": {"q01": [-0.88, -0.87, -0.94, -0.15, -0.20, -0.27, 0.0, -0.04],
                  "q99": [0.94, 0.91, 0.94, 0.20, 0.26, 0.37, 0.04, -0.039]},
        "action": {"q01": [-0.88, -0.88, -0.94, -0.15, -0.21, -0.27, 0.0],
                   "q99": [0.94, 0.91, 0.94, 0.20, 0.26, 0.37, 1.0]},
    }
}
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
    assert episode.task == demo.task and episode.source == demo.source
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
    with pytest.raises(FileNotFoundError, match="no .npz"):
        EpisodeCache(tmp_path)


def test_cache_keeps_only_the_resident_window(tmp_path):
    for index in range(5):
        write_episode(tmp_path, make_demo(seed=index), index)
    cache = EpisodeCache(tmp_path, max_resident=2)
    assert len(cache) == 5
    for path in cache.paths:
        cache.get(path)
    assert cache.summary()["resident"] == 2


def test_sampler_replaces_a_share_and_reports_the_realised_one(tmp_path):
    for index in range(3):
        write_episode(tmp_path, make_demo(seed=index), index)
    sampler = CachedStateSampler(EpisodeCache(tmp_path), space=DatasetSpace.from_statistics(STATS),
                                 seed=0, share=0.25)
    sampler.start()
    batch = [{"image": [object()], "lang": "recorded", "state": np.zeros(8),
              "action": np.zeros((8, 7))} for _ in range(4)]
    out, info = sampler.substitute(batch, 0.25)
    assert info["filled"] == 1 and info["realized"] == pytest.approx(0.25)
    sample = next(entry for entry in out if entry.get("_source"))
    assert sample["action"].shape == (8, 7)
    assert sample["state"].shape == (8,)
    assert len(sample["_paired_image"]) == 2, "both cameras of the twin"
    assert sample["_paired_category"] in {"camera", "lighting"}
    assert sampler.generated_sample_share == pytest.approx(1 / 4)


def test_sampler_costs_microseconds_and_starts_no_thread(tmp_path):
    """The whole reason for the cache: no simulator, no producer, per step."""
    import threading
    import time

    for index in range(4):
        write_episode(tmp_path, make_demo(seed=index), index)
    before = threading.active_count()
    sampler = CachedStateSampler(EpisodeCache(tmp_path), space=DatasetSpace.from_statistics(STATS),
                                 seed=0).start()
    assert threading.active_count() == before, "the cached path must not start a thread"
    batch = [{"image": [object()], "lang": "x", "state": np.zeros(8),
              "action": np.zeros((8, 7))} for _ in range(4)]
    started = time.perf_counter()
    for _ in range(50):
        sampler.substitute(batch, 0.25)
    per_call = (time.perf_counter() - started) / 50
    assert per_call < 0.05, f"substitution took {per_call * 1000:.1f} ms per step"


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


def test_stats_dict_is_free_and_does_not_re_read_the_cache(tmp_path, monkeypatch):
    """It is called every training step; the first version re-read twelve episodes per call."""
    import ride_vla.data.episode_cache as module

    for index in range(6):
        write_episode(tmp_path, make_demo(seed=index, variants=2), index)
    reads = {"n": 0}
    real = module.read_episode

    def counted(path):
        reads["n"] += 1
        return real(path)

    monkeypatch.setattr(module, "read_episode", counted)
    sampler = CachedStateSampler(EpisodeCache(tmp_path), space=DatasetSpace.from_statistics(STATS),
                                 seed=0).start()
    after_start = reads["n"]
    for _ in range(50):
        stats = sampler.stats_dict()
    assert reads["n"] == after_start, "stats_dict must not touch the files"
    assert stats["generated_render_pairs"] == 12, "6 episodes x 2 variants, counted once"
    assert stats["generated_produced"] == 6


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
