"""numpy-only tests: episode store round trip and reference selection/alignment."""
from __future__ import annotations

import numpy as np
import pytest

from opsd.reference import AlignScale, OnlineReference, ReferenceLibrary, align, hindsight_index, index_after
from opsd.store import Episode, StoredEpisode, episode_exists, load_episodes, write_episode


def _trajectory(n: int, *, start=(0.0, 0.0, 0.0), end=(0.3, 0.0, 0.0), stride: int = 5) -> dict:
    pos = np.linspace(start, end, n)
    state = np.zeros((n, 8), dtype=np.float32)
    state[:, :3] = pos
    state[:, 6:8] = 0.02
    base = np.zeros((n, 4, 4, 3), dtype=np.uint8)
    base[:, 0, 0, 0] = np.arange(n)  # frame id in a pixel
    return {"state": state, "base": base, "step": (np.arange(n) * stride).astype(np.int32)}


def _write(root, key, *, prompt="put the bowl on the plate", success=True, group=None, source="rollout", **kw):
    arrays = _trajectory(**kw) if kw else _trajectory(20)
    meta = {"key": key, "prompt": prompt, "success": success, "group": group, "source": source,
            "num_frames": len(arrays["step"])}
    return write_episode(root, Episode(meta=meta, arrays=arrays))


def test_store_round_trip(tmp_path):
    _write(tmp_path, "a", n=7)
    assert episode_exists(tmp_path, "a")
    episode = StoredEpisode(tmp_path / "a")
    assert episode.length == 7 and episode.success
    assert episode["state"].shape == (7, 8)
    assert sorted(episode.meta["fields"]) == ["base", "state", "step"]
    assert not list(tmp_path.glob(".tmp_*"))


def test_load_filters(tmp_path):
    _write(tmp_path / "x", "ok", success=True)
    _write(tmp_path / "y", "bad", success=False)
    assert sorted(e.key for e in load_episodes(tmp_path)) == ["bad", "ok"]
    assert [e.key for e in load_episodes(tmp_path, success=False)] == ["bad"]


def test_align_follows_position_not_time():
    ref = _trajectory(31)  # x from 0 to 0.3 over steps 0..150
    state = np.zeros(8)
    state[:3] = (0.1, 0.0, 0.0)
    state[6:8] = 0.02
    # at step 0 the student is already a third of the way: position must win over the time prior
    assert align(ref["state"], ref["step"], state, step=0, scale=AlignScale()) == 10


def test_index_after_clips_to_goal():
    steps = np.array([0, 5, 10, 15])
    assert index_after(steps, 7) == 2
    assert index_after(steps, 1000) == 3
    assert hindsight_index(steps, 1, 5) == 2


def test_tiers_prefer_same_group_then_rollouts_then_demos(tmp_path):
    _write(tmp_path, "demo", source="demo")
    _write(tmp_path, "other_start", group="g2")
    _write(tmp_path, "sibling", group="g1")
    _write(tmp_path, "failed_sibling", group="g1", success=False)
    library = ReferenceLibrary.from_roots([tmp_path])
    rng = np.random.default_rng(0)
    ref, tier = library.choose("put the bowl on the plate", rng, group="g1")
    assert (ref.key, tier) == ("sibling", 0)
    ref, tier = library.choose("put the bowl on the plate", rng, group="g3")
    assert tier == 1 and ref.key in ("other_start", "sibling")  # any successful rollout of another start
    ref, tier = library.choose("put the bowl on the plate", rng, group="g1", exclude_key="sibling")
    assert (ref.key, tier) == ("other_start", 1)
    assert library.choose("unknown task", rng)[0] is None


def test_wrong_task_never_returns_own_task(tmp_path):
    _write(tmp_path, "mine", prompt="task a")
    _write(tmp_path, "theirs", prompt="task b")
    library = ReferenceLibrary.from_roots([tmp_path])
    for seed in range(10):
        ref, tier = library.choose("task a", np.random.default_rng(seed), mode="wrong_task")
        assert ref.key == "theirs" and tier == 3


def test_lookup_returns_frame_ahead_of_match(tmp_path):
    _write(tmp_path, "ref", n=31)
    library = ReferenceLibrary.from_roots([tmp_path])
    state = np.zeros(8)
    state[:3] = (0.1, 0.0, 0.0)
    state[6:8] = 0.02
    frame, key, index, tier = library.lookup("put the bowl on the plate", state, 50, 20, np.random.default_rng(0))
    assert key == "ref" and index == 14  # matched frame 10 (step 50) + 20 steps = step 70 = frame 14
    assert frame[0, 0, 0] == 14


def test_online_reference_keeps_one_trajectory(tmp_path):
    _write(tmp_path, "r1")
    _write(tmp_path, "r2")
    library = ReferenceLibrary.from_roots([tmp_path])
    online = OnlineReference(library, "put the bowl on the plate", 10, np.random.default_rng(1))
    chosen = online.reference.key
    for step in range(0, 100, 5):
        online(np.zeros(8), step)
        assert online.reference.key == chosen


def test_bad_mode_raises(tmp_path):
    _write(tmp_path, "r")
    with pytest.raises(ValueError):
        ReferenceLibrary.from_roots([tmp_path]).choose("put the bowl on the plate", np.random.default_rng(0),
                                                        mode="nope")
