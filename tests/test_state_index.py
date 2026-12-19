"""Tests for the LeRobot-frame -> MuJoCo-state alignment gate.

The point of the gate is that it must be able to **fail**, so most of these cases are
negative controls: an off-by-one mapping has to be reported as an offset, a static window
has to be reported as inconclusive, an offset outside the scanned range has to be reported
as contradictory, and a missing HDF5 has to exit non-zero. A check that returns "aligned"
in all of those is worse than no check at all.

No MuJoCo, no LIBERO, no GPU: the renderer is a fake that encodes the state into pixels,
and the HDF5 is built by the test.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aefd.data.index import (  # noqa: E402
    VERDICT_ALIGNED,
    VERDICT_AMBIGUOUS,
    VERDICT_CONTRADICTORY,
    decide_alignment,
    episodes_for_task,
    expected_hdf5_name,
    frame_store_frames,
    list_demos,
    mean_abs_error,
    motion_energy,
    pair_demos_with_episodes,
    read_env_args,
    read_lerobot_episode_arrays,
    read_lerobot_episodes,
    read_states,
    resolve_hdf5_path,
    resolve_state_window,
    score_offsets,
    select_motion_frames,
    task_from_hdf5_path,
)

TOOL = REPO / "tools" / "verify_state_alignment.py"
_spec = importlib.util.spec_from_file_location("verify_state_alignment", TOOL)
tool = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tool
_spec.loader.exec_module(tool)

try:
    import h5py
except ImportError:  # pragma: no cover - only the HDF5-backed gates need it
    h5py = None

requires_h5py = pytest.mark.skipif(h5py is None, reason="building a demo file needs h5py")

SIZE = 32
OFFSETS = [-2, -1, 0, 1, 2]


#: Pixel change per unit of state[0]. Large enough that one step of offset dominates the
#: orientation marker, which is what makes the +1/+3/+5 cases land on the right verdict.
STEP = 8
MARKER = 3


def fake_render(state: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Whole-image tint from state[0] plus an asymmetric corner marker.

    The tint makes one frame of offset cost a lot of MAE (so the offset window can be
    resolved); the corner marker makes the image non-invariant under the 180-degree
    rotation LIBERO's eval applies, so the orientation scan is testable.
    """
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:] = int((state[0] % SIZE) * STEP)  # no clipping: 31*8 = 248
    image[:MARKER, :MARKER, :] = 255
    return image


def make_states(length: int = 40, dim: int = 4) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    states = np.stack([t % SIZE, (t * 7) % SIZE, (t * 3) % SIZE, t], axis=1)
    assert states.shape == (length, dim)
    return states


def rendered_by_offset(states, indices, offsets=OFFSETS):
    out = {}
    for offset in offsets:
        window = resolve_state_window(states, indices, offset)
        if window is not None:
            out[offset] = [fake_render(state) for state in window]
    return out


def run(frames, states, indices, offsets=OFFSETS, min_contrast=1.5):
    scores, orientation = score_offsets(frames, rendered_by_offset(states, indices, offsets))
    return decide_alignment(
        scores,
        orientation=orientation,
        min_contrast=min_contrast,
        window=(min(offsets), max(offsets)),
    )


# ------------------------------------------------------------------ naming
def test_hdf5_name_is_derived_from_the_lerobot_directory():
    assert expected_hdf5_name("libero_spatial_no_noops_1.0.0_lerobot") == "libero_spatial_no_noops.hdf5"
    assert expected_hdf5_name("libero_10_no_noops_1.0.0_lerobot") == "libero_10_no_noops.hdf5"
    assert expected_hdf5_name("libero_goal_no_noops.hdf5") == "libero_goal_no_noops.hdf5"


# -------------------------------------------------------------------- HDF5
def write_hdf5(path: Path, states: np.ndarray, demos=("demo_0", "demo_1"), images=None) -> Path:
    with h5py.File(path, "w") as handle:
        for demo in demos:
            group = handle.create_group(f"data/{demo}")
            group.create_dataset("states", data=states)
            group.create_dataset("actions", data=np.zeros((len(states), 7), dtype=np.float32))
            if images is not None:
                group.create_dataset("obs/agentview_rgb", data=np.asarray(images, dtype=np.uint8))
        handle.create_dataset(
            "data/env_args",
            data=np.bytes_(
                b'{"model_file": "bddl_files/libero_spatial/task.bddl", "init_states": [[0.0]]}'
            ),
        )
    return path


@requires_h5py
def test_hdf5_reader_reports_what_it_found(tmp_path):
    states = make_states()
    path = write_hdf5(tmp_path / "libero_spatial_no_noops.hdf5", states)
    assert list_demos(path) == ["demo_0", "demo_1"]
    np.testing.assert_allclose(read_states(path, "demo_1"), states)
    assert read_env_args(path)["model_file"].endswith("task.bddl")


@requires_h5py
def test_hdf5_without_states_is_rejected(tmp_path):
    path = tmp_path / "broken.hdf5"
    with h5py.File(path, "w") as handle:
        handle.create_group("data/demo_0")
    with pytest.raises(ValueError, match="missing"):
        read_states(path, "demo_0")


def test_frame_store_layout_resolves(tmp_path):
    frames = np.zeros((5, SIZE, SIZE, 3), dtype=np.uint8)
    target = tmp_path / "libero_spatial_no_noops_1.0.0_lerobot/videos/chunk-000/observation.images.image"
    target.mkdir(parents=True)
    np.save(target / "episode_000003.npy", frames)
    loaded = frame_store_frames(
        tmp_path, "libero_spatial_no_noops_1.0.0_lerobot", "observation.images.image", 3
    )
    assert loaded.shape == frames.shape
    with pytest.raises(FileNotFoundError):
        frame_store_frames(
            tmp_path, "libero_spatial_no_noops_1.0.0_lerobot", "observation.images.image", 9
        )


# --------------------------------------------------------------- the verdict
def test_aligned_mapping_is_reported_with_a_margin():
    states = make_states()
    indices = [10, 12, 14, 16, 18, 20]
    frames = np.stack([fake_render(states[t]) for t in indices])
    report = run(frames, states, indices)
    assert report.verdict == VERDICT_ALIGNED
    assert report.best_offset == 0
    assert report.contrast > 10
    assert report.orientation == "raw"


def test_off_by_one_is_detected_not_silently_passed():
    """The whole reason this gate exists: frames rendered from states[t+1]."""
    states = make_states()
    indices = [10, 12, 14, 16, 18, 20]
    frames = np.stack([fake_render(states[t + 1]) for t in indices])
    report = run(frames, states, indices)
    assert report.verdict == VERDICT_ALIGNED  # the window does bracket the answer...
    assert report.best_offset == 1            # ...and the answer is +1, not 0
    assert report.contrast > 10


def test_offset_just_outside_the_window_is_contradictory():
    """True offset +3 with a [-2, 2] window: +2 wins and sits on the edge, by a margin."""
    states = make_states()
    indices = [10, 12, 14, 16, 18, 20]
    frames = np.stack([fake_render(states[t + 3]) for t in indices])
    report = run(frames, states, indices)
    assert report.best_offset == max(OFFSETS)
    assert report.verdict == VERDICT_CONTRADICTORY


def test_offset_far_outside_the_window_is_inconclusive_not_wrong():
    """True offset +5: nothing in the window matches, so all errors are alike.

    Reporting "contradictory" here would be a false accusation; the honest answer is
    that this window carries no evidence either way.
    """
    states = make_states()
    indices = [10, 12, 14, 16, 18, 20]
    frames = np.stack([fake_render(states[t + 5]) for t in indices])
    report = run(frames, states, indices)
    assert report.verdict == VERDICT_AMBIGUOUS


def test_static_frames_are_inconclusive_never_aligned():
    states = make_states()
    indices = [10, 12, 14, 16]
    still = fake_render(states[0])
    frames = np.stack([still.copy() for _ in indices])
    assert motion_energy(frames) == 0.0
    report = run(frames, states, indices)
    assert report.verdict == VERDICT_AMBIGUOUS
    assert report.discriminative is False
    assert "cannot separate" in report.detail


def test_single_offset_cannot_decide():
    report = decide_alignment({0: 1.0}, min_contrast=1.5)
    assert report.verdict == VERDICT_AMBIGUOUS
    assert report.discriminative is False


def test_rot180_flips_space_not_channels():
    """``[::-1, ::-1]`` on (N, H, W, C) flips W and C, which is not a rotation.

    Pinned because the obvious transcription of LIBERO's eval line
    (``obs["agentview_image"][::-1, ::-1]``, correct for a single HWC image) is wrong the
    moment it is applied to a stacked batch -- and a channels-flipped "rotation" still
    produces plausible-looking numbers.
    """
    from aefd.data.index import ORIENTATIONS

    image = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    image[:, :3, :, :] = 255          # marker along the H axis
    flipped = ORIENTATIONS["rot180"](image)
    assert flipped.shape == image.shape
    assert flipped[:, -3:, :, :].all(), "H must be flipped"
    assert not flipped[:, :3, :, :].any()
    np.testing.assert_array_equal(flipped[:, :, :, 0], image[:, ::-1, ::-1, 0])


def test_orientation_is_scanned_not_assumed():
    """LIBERO's eval rotates the render 180 degrees to match training preprocessing."""
    states = make_states()
    indices = [10, 12, 14, 16, 18, 20]
    frames = np.stack([fake_render(states[t])[::-1, ::-1] for t in indices])
    report = run(frames, states, indices)
    assert report.orientation == "rot180"
    assert report.best_offset == 0
    assert report.verdict == VERDICT_ALIGNED


# ------------------------------------------------------------ frame selection
def test_high_motion_frames_are_selected():
    states = make_states()
    frames = np.stack([fake_render(states[t]) for t in range(len(states))])
    indices, energy = select_motion_frames(frames, 6, offset_window=(min(OFFSETS), max(OFFSETS)))
    assert indices
    assert max(indices) < len(frames)
    assert energy > 0
    # The selected window must itself be discriminative -- that is the point.
    report = run(frames[indices], states, indices)
    assert report.verdict == VERDICT_ALIGNED


def test_state_window_bounds():
    states = make_states()
    assert resolve_state_window(states, [0, 1], -1) is None
    assert resolve_state_window(states, [len(states) - 1], 1) is None
    assert resolve_state_window(states, [5, 6], 0).shape == (2, states.shape[1])


def test_mean_abs_error_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        mean_abs_error(np.zeros((4, 4, 3), np.uint8), np.zeros((5, 4, 3), np.uint8))


# --------------------------------------------- gate 1: demo <-> episode pairing
TASK = "put the cream cheese in the bowl"


def write_lerobot_meta(dataset_dir: Path, lengths, task=TASK) -> Path:
    meta = dataset_dir / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"episode_index": i, "tasks": [task], "length": length})
        for i, length in enumerate(lengths)
    ]
    (meta / "episodes.jsonl").write_text("\n".join(lines) + "\n")
    return dataset_dir


def test_task_name_round_trips_through_the_file_name():
    assert task_from_hdf5_path(Path("x/put_the_cream_cheese_in_the_bowl_demo.hdf5")) == TASK


def test_resolve_hdf5_supports_both_published_layouts(tmp_path):
    suite = "libero_goal_no_noops_1.0.0_lerobot"
    per_task = tmp_path / "libero_goal_no_noops"
    per_task.mkdir()
    (per_task / "put_the_cream_cheese_in_the_bowl_demo.hdf5").write_bytes(b"")
    assert resolve_hdf5_path(tmp_path, suite, TASK).name == "put_the_cream_cheese_in_the_bowl_demo.hdf5"
    with pytest.raises(FileNotFoundError):
        resolve_hdf5_path(tmp_path, suite, "some other task")
    with pytest.raises(FileNotFoundError, match="per-task"):
        resolve_hdf5_path(tmp_path, suite)

    (tmp_path / "libero_goal_no_noops.hdf5").write_bytes(b"")
    assert resolve_hdf5_path(tmp_path, suite).name == "libero_goal_no_noops.hdf5"


def test_episodes_are_filtered_by_task_and_ordered(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "episodes.jsonl").write_text("\n".join([
        json.dumps({"episode_index": 3, "tasks": [TASK], "length": 90}),
        json.dumps({"episode_index": 1, "tasks": ["another task"], "length": 50}),
        json.dumps({"episode_index": 2, "tasks": [TASK], "length": 80}),
    ]) + "\n")
    episodes = read_lerobot_episodes(tmp_path)
    assert [e.episode_index for e in episodes] == [1, 2, 3]
    assert [e.episode_index for e in episodes_for_task(episodes, TASK)] == [2, 3]
    assert episodes_for_task(episodes, "nope") == []


@pytest.mark.parametrize("invalid", [None, "episode_index", "frame_index", "timestamp", "action"])
def test_local_pairing_reads_only_selected_parquet_and_verifies_frame_order(tmp_path, invalid):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(json.dumps({
        "data_path": "data/{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "chunks_size": 3, "fps": 20,
    }))
    # Episode 0 is on another rank. Its file is deliberately absent.
    (meta / "episodes.jsonl").write_text("\n".join(
        json.dumps({"episode_index": i, "tasks": [TASK], "length": 3}) for i in (0, 4)))
    target = tmp_path / "data/001/episode_000004.parquet"
    target.parent.mkdir(parents=True)
    state = np.arange(24, dtype=np.float32).reshape(3, 8)
    action = np.arange(21, dtype=np.float32).reshape(3, 7)
    data = {
        "episode_index": [4, 4, 4], "frame_index": [0, 1, 2], "timestamp": [0.0, 0.05, 0.1],
        "observation.state": pa.array(state.tolist(), type=pa.list_(pa.float32(), 8)), "action": action.tolist(),
    }
    if invalid:
        data[invalid] = [[1.0]] * 3 if invalid == "action" else [0, 2, 1]
    pq.write_table(pa.table(data), target, row_group_size=2)
    selected = read_lerobot_episodes(tmp_path)[1:]
    if invalid:
        with pytest.raises(ValueError, match="indices|timestamps|action"):
            read_lerobot_episode_arrays(tmp_path, selected)
        return
    states, actions = read_lerobot_episode_arrays(tmp_path, selected)
    assert set(states) == set(actions) == {4}
    np.testing.assert_array_equal(states[4], state)
    np.testing.assert_array_equal(actions[4], action)


def test_pairing_accepts_equal_lengths_and_rejects_a_mismatch():
    from aefd.data.index import LeRobotEpisode

    eps = [LeRobotEpisode(i, length, (TASK,)) for i, length in enumerate([10, 20, 30])]
    pairs, bad_demos, bad_eps = pair_demos_with_episodes({"demo_0": 10, "demo_1": 20, "demo_2": 30}, eps)
    assert len(pairs) == 3
    assert bad_demos == []
    assert bad_eps == []

    pairs, bad_demos, bad_eps = pair_demos_with_episodes({"demo_0": 10, "demo_1": 21, "demo_2": 30}, eps)
    assert len(pairs) == 2
    assert any("demo_1" in problem for problem in bad_demos)
    assert any("episode 1" in problem for problem in bad_eps)

    # Index pairing is a different question: order-based, no reordering allowed.
    pairs, problems, _ = pair_demos_with_episodes(
        {"demo_0": 10, "demo_1": 21, "demo_2": 30}, eps, by="index")
    assert len(pairs) == 3
    assert len(problems) == 1


def test_same_length_demos_are_resolved_by_the_recorded_state():
    """Frame count alone cannot tell two same-length rollouts apart; the state can.

    The regeneration can list same-length demos in a different order from the LeRobot conversion,
    so `candidates.pop(0)` can hand a cache episode another rollout's state and actions while the
    metadata still names the right episode. The HDF5 proprio is that episode's identity.
    """
    from aefd.data.index import LeRobotEpisode

    eps = [LeRobotEpisode(0, 10, (TASK,)), LeRobotEpisode(1, 10, (TASK,))]
    left = np.zeros((10, 8))
    right = np.ones((10, 8)) * 3.0
    pairs, bad_demos, bad_eps = pair_demos_with_episodes(
        {"demo_0": 10, "demo_1": 10}, eps,
        demo_proprio={"demo_0": left, "demo_1": right},
        episode_states={0: right, 1: left})
    assert bad_demos == []
    assert bad_eps == []
    assert {(demo, episode.episode_index) for demo, episode in pairs} == {
        ("demo_0", 1), ("demo_1", 0)}

    # Actions are the stronger identity: same-length rollouts of one task can start from almost
    # the same state, but their OSC commands are frame-exact. The gripper is excluded.
    similar_left, similar_right = np.zeros((10, 8)), np.full((10, 8), 1e-3)
    action_left, action_right = np.zeros((10, 7)), np.ones((10, 7))
    action_pairs, _, _ = pair_demos_with_episodes(
        {"demo_0": 10, "demo_1": 10}, eps,
        demo_proprio={"demo_0": similar_left, "demo_1": similar_right},
        episode_states={0: similar_right, 1: similar_left},
        demo_actions={"demo_0": action_left, "demo_1": action_right},
        episode_actions={0: action_right, 1: action_left})
    assert {(demo, episode.episode_index) for demo, episode in action_pairs} == {
        ("demo_0", 1), ("demo_1", 0)}

    # Without the states the old first-candidate order is retained, explicitly.
    fallback, _, _ = pair_demos_with_episodes({"demo_0": 10, "demo_1": 10}, eps)
    assert [episode.episode_index for _, episode in fallback] == [0, 1]


def test_length_pairing_survives_a_permutation_and_a_missing_demo():
    """The real case: a replayed regeneration is 1-2 frames off on a few episodes.

    Index pairing reports four wrong pairs; length pairing keeps the ones that agree and
    hands the rest back instead of guessing.
    """
    from aefd.data.index import LeRobotEpisode

    eps = [LeRobotEpisode(i, length, (TASK,)) for i, length in enumerate([92, 113, 103, 104, 95])]
    demos = {"demo_0": 103, "demo_1": 92, "demo_2": 104, "demo_3": 95}
    pairs, bad_demos, bad_eps = pair_demos_with_episodes(demos, eps)
    assert len(pairs) == 4
    assert bad_demos == []
    assert [episode.length for _, episode in pairs] == [103, 92, 104, 95]
    assert any("113" in problem for problem in bad_eps)


# ------------------------------------------------------------------- the CLI
def test_cli_refuses_to_conclude_without_the_hdf5(tmp_path):
    """Today's actual state of the machine: the demo files are absent. Must exit 3."""
    code = tool.main([
        "--hdf5-root", str(tmp_path),
        "--lerobot-root", str(write_lerobot_meta(tmp_path / "libero_goal_no_noops_1.0.0_lerobot", [10])),
        "--skip-render",
    ])
    assert code == tool.EXIT_MISSING


@requires_h5py
def test_cli_gates_1_and_2_end_to_end(tmp_path):
    """A synthetic episode that is genuinely aligned must pass; a shifted one must not."""
    suite = "libero_goal_no_noops_1.0.0_lerobot"
    states = make_states(30)
    images = np.stack([fake_render(state) for state in states])
    target = tmp_path / "libero_goal_no_noops"
    target.mkdir()
    write_hdf5(target / "put_the_cream_cheese_in_the_bowl_demo.hdf5", states,
               demos=("demo_0",), images=images)
    lerobot = write_lerobot_meta(tmp_path / suite, [30])

    # LeRobot frames are the 180-degree rotation of what MuJoCo recorded.
    store = tmp_path / "frames" / suite / "videos" / "chunk-000" / "observation.images.image"
    store.mkdir(parents=True)
    np.save(store / "episode_000000.npy", np.flip(images, axis=(-3, -2)))

    common = [
        "--hdf5-root", str(tmp_path),
        "--lerobot-root", str(lerobot),
        "--frame-store", str(tmp_path / "frames"),
        "--task", TASK,
        "--skip-render",
        "--frames", "6",
    ]
    assert tool.main(common) == tool.EXIT_ALIGNED

    # Same length, content that is not any time shift of the recording: gate 2 must
    # refuse rather than call it aligned. (A roll *is* a valid offset, so it would
    # legitimately report offset +/-1 -- a reversed episode is the honest negative.)
    np.save(store / "episode_000000.npy", np.flip(images, axis=0))
    assert tool.main(common) != tool.EXIT_ALIGNED

    # A length disagreement is caught one gate earlier.
    write_lerobot_meta(lerobot, [29])
    assert tool.main(common) == tool.EXIT_CONTRADICTORY


def test_cli_offset_parser():
    assert tool.parse_offsets("-2..2") == [-2, -1, 0, 1, 2]
    assert tool.parse_offsets("-1,0,3") == [-1, 0, 3]


def test_a_length_only_pair_is_rejected_when_the_actions_do_not_match():
    """The evidence a pair exists is the recorded trajectory, not the frame count.

    Two demos of one task can share a length exactly, and a task can be replayed so its LeRobot
    episode has no counterpart in the HDF5 copy at all. Both end up "paired" by length; only the
    recorded actions say whether the pair is real, and a rejected pair has to be reported rather
    than kept, because keeping it teaches one demonstration's actions on another's frames.
    """
    import numpy as np

    from aefd.data.index import LeRobotEpisode, pair_demos_with_episodes

    def episode(index: int, length: int) -> LeRobotEpisode:
        return LeRobotEpisode(episode_index=index, length=length, tasks=("task",))

    demos = {"demo_0": 5, "demo_1": 5}
    good = np.zeros((5, 7))
    first, second = good.copy(), good.copy()
    first[:, 0] = 0.9                      # neither demo is this episode's trajectory
    second[:, 1] = 0.8
    states = {d: np.zeros((5, 8)) for d in demos}
    pairs, unmatched_demos, unmatched_episodes = pair_demos_with_episodes(
        demos, [episode(1, 5)],
        demo_proprio=states, episode_states={1: np.zeros((5, 8))},
        demo_actions={"demo_0": first, "demo_1": second}, episode_actions={1: good},
        action_tolerance=0.05,
    )
    assert pairs == [], "the best-scoring pair still reproduces the actions only to 0.9"
    assert any("action residual" in reason or "reproduces" in reason for reason in unmatched_episodes)
    assert len(unmatched_demos) >= 1

    # the same data with the tolerance relaxed keeps the pair: the filter is an evidence check,
    # not a heuristic that silently changes what the cache contains
    pairs, _, _ = pair_demos_with_episodes(
        demos, [episode(1, 5)],
        demo_proprio=states, episode_states={1: np.zeros((5, 8))},
        demo_actions={"demo_0": first, "demo_1": second}, episode_actions={1: good},
        action_tolerance=None,
    )
    assert len(pairs) == 1
