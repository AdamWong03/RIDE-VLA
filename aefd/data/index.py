"""Map a LeRobot LIBERO frame back to the MuJoCo state it was rendered from.

Everything that changes the *observation* of an unchanged physical state -- camera pose,
lighting, background, texture -- needs `env.regenerate_obs_from_state(states[t])`, and
everything that changes the *state* (robot init, object layout) needs the original
demonstration to retarget. Both therefore need one thing this dataset does not contain:
the original LIBERO HDF5 `states` array.

The LeRobot conversion keeps `observation.state float32[8]` (end-effector pose + gripper)
and two 256x256 videos. That is not enough to restore a simulator: the object poses and
the joint velocities live only in the HDF5 `states` row, which is exactly
`sim.get_state().flatten()` (see `libero/libero/envs/env_wrapper.py:get_sim_state`).

This module is the index *and* the check. It is not enough to assert
`LeRobot frame t == states[t]`: LIBERO's `create_dataset.py` steps the environment and
records the observation afterwards while the state array is read separately, so the
offset is an empirical question, and an off-by-one is invisible on a near-static opening
frame. So the index is established by re-rendering a window of offsets and requiring the
correct one to win *by a margin* -- a check with no discriminating power is reported as
`ambiguous`, never as `aligned`.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: HDF5 layout written by LIBERO's ``create_dataset.py``.
HDF5_DEMO_GROUP = "data"
HDF5_ENV_ARGS = "data/env_args"

#: A rendered frame is compared in both orientations. LIBERO's own eval harness rotates
#: the render 180 degrees before feeding the policy -- "IMPORTANT: rotate 180 degrees to
#: match train preprocessing" in ``examples/simBenchmarks/LIBERO-plus/eval_files``. A
#: check that forgets this reports a *correct* mapping as misaligned, so the orientation
#: is scanned and reported rather than assumed.
ORIENTATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "raw": lambda image: image,
    # ``np.flip(..., (-3, -2))`` and not ``image[::-1, ::-1]``: the two explicit slices of
    # the latter bind to the *last two* axes, which on (H, W, C) or (N, H, W, C) is (W, C),
    # so it silently rotates the channels instead of the image. Flipping by named axes
    # does the same thing for one render and for a stacked batch.
    "rot180": lambda image: np.flip(image, axis=(-3, -2)),
}

VERDICT_ALIGNED = "aligned"
VERDICT_CONTRADICTORY = "contradictory"
VERDICT_AMBIGUOUS = "ambiguous"


def expected_hdf5_name(lerobot_dir_name: str) -> str:
    """``libero_10_no_noops_1.0.0_lerobot`` -> ``libero_10_no_noops.hdf5``.

    Derived from the LeRobot directory rather than hard-coded, so the two cannot drift
    apart: a renamed or re-versioned dataset names its own source file.
    """
    stem = lerobot_dir_name
    if stem.endswith(".hdf5"):
        return stem
    stem = stem.removesuffix("_lerobot")
    parts = stem.split("_")
    while len(parts) > 1 and parts[-1].replace(".", "").isdigit():
        parts.pop()
    return "_".join(parts) + ".hdf5"


def bddl_suite_name(lerobot_dir_name: str) -> str:
    """``libero_goal_no_noops_1.0.0_lerobot`` -> ``libero_goal``.

    The ``_no_noops`` marker describes how the *data* was regenerated; the bddl task
    files keep the plain suite name (``bddl_files/libero_goal/*.bddl``). Using the data
    name to look up task files silently finds nothing.
    """
    return expected_hdf5_name(lerobot_dir_name)[: -len(".hdf5")].removesuffix("_no_noops")


# ------------------------------------------------------------------ HDF5 side
def list_demos(hdf5: Path) -> list[str]:
    import h5py

    with h5py.File(hdf5, "r") as handle:
        if HDF5_DEMO_GROUP not in handle:
            raise ValueError(f"{hdf5} has no '{HDF5_DEMO_GROUP}' group; not a LIBERO demo file")
        names = [name for name in handle[HDF5_DEMO_GROUP] if name.startswith("demo")]
    if not names:
        raise ValueError(f"{hdf5} has no demo_* groups under '{HDF5_DEMO_GROUP}'")
    return sorted(names, key=lambda name: int(name.split("_")[-1]))


def read_states(hdf5: Path, demo: str) -> np.ndarray:
    """``(T, D)`` flattened MuJoCo state per recorded frame, ``D = len(sim.get_state())``."""
    import h5py

    with h5py.File(hdf5, "r") as handle:
        path = f"{HDF5_DEMO_GROUP}/{demo}/states"
        if path not in handle:
            raise ValueError(f"{hdf5}::{path} missing")
        return np.asarray(handle[path][()], dtype=np.float64)


#: HDF5 ``obs`` key per LeRobot camera column (OpenVLA's regeneration stores the frames
#: next to the states, which makes the frame<->state mapping checkable without MuJoCo).
HDF5_CAMERAS = {
    "observation.images.image": "agentview_rgb",
    "observation.images.wrist_image": "eye_in_hand_rgb",
}


def hdf5_frames(hdf5: Path, demo: str, camera_key: str) -> np.ndarray:
    """``(T, H, W, 3)`` uint8 frames recorded alongside ``states`` in the same demo."""
    import h5py

    key = HDF5_CAMERAS.get(camera_key)
    if key is None:
        raise ValueError(f"unknown camera {camera_key!r}; known: {sorted(HDF5_CAMERAS)}")
    with h5py.File(hdf5, "r") as handle:
        path = f"{HDF5_DEMO_GROUP}/{demo}/obs/{key}"
        if path not in handle:
            raise ValueError(f"{hdf5}::{path} missing")
        return np.asarray(handle[path][()], dtype=np.uint8)


def read_env_args(hdf5: Path) -> dict:
    """The ``env_args`` block for the file, whichever way it was written.

    LIBERO's own ``create_dataset.py`` stores it as a dataset at ``data/env_args``; the regenerated
    no-noops files on the public mirrors store the same JSON as an *attribute* of ``data``. Both
    carry the scene the demo was recorded from and the task's init states, so both are read.
    """
    import h5py

    with h5py.File(hdf5, "r") as handle:
        raw = None
        if HDF5_ENV_ARGS in handle:
            raw = handle[HDF5_ENV_ARGS][()]
        elif "env_args" in handle[HDF5_DEMO_GROUP].attrs:
            raw = handle[HDF5_DEMO_GROUP].attrs["env_args"]
        if raw is None:
            return {}
    if isinstance(raw, np.ndarray):
        raw = raw.item()
    if isinstance(raw, bytes | np.bytes_):
        raw = bytes(raw).decode("utf-8")
    if not isinstance(raw, str):
        return {}
    try:
        return json.loads(raw)
    except ValueError:
        return {}


def frame_store_frames(
    frame_store_root: Path,
    suite_dir_name: str,
    camera_key: str,
    episode_index: int,
) -> np.ndarray:
    """One pre-decoded episode as ``(T, H, W, 3)`` uint8.

    Mirrors the layout of ``tools/convert_videos_to_frames.py`` /
    ``starVLA/dataloader/gr00t_lerobot/datasets.py``: ``<root>/<suite>/videos/<chunk>/
    <camera_key>/episode_<idx:06d>.npy``. The chunk directory is globbed rather than
    assumed so a re-chunked dataset still resolves.
    """
    base = Path(frame_store_root) / suite_dir_name / "videos"
    candidates = list(base.glob(f"*/{camera_key}/episode_{episode_index:06d}.npy"))
    if not candidates:
        raise FileNotFoundError(
            f"no frame store entry for episode {episode_index} under {base}/*/{camera_key}/ "
            f"(build it with tools/convert_videos_to_frames.py)"
        )
    return np.asarray(np.load(candidates[0]))


# ------------------------------------------------------------- comparison side
def mean_abs_error(left: np.ndarray, right: np.ndarray) -> float:
    """Mean absolute per-pixel difference in uint8 units."""
    if left.shape != right.shape:
        raise ValueError(f"shape mismatch: {left.shape} vs {right.shape}")
    return float(np.abs(left.astype(np.float32) - right.astype(np.float32)).mean())


def motion_energy(frames: np.ndarray) -> float:
    """Mean absolute frame-to-frame change over the sampled window.

    This is the guard against the trap that makes the whole check worthless: on a
    near-static opening frame an off-by-one is indistinguishable from the truth, so any
    threshold is passed by a wrong mapping. Low energy means the window cannot decide,
    and the caller must report that instead of a verdict.
    """
    if len(frames) < 2:
        return 0.0
    return float(np.abs(np.diff(frames.astype(np.float32), axis=0)).mean())


def score_offsets(
    frames: np.ndarray,
    rendered: Mapping[int, np.ndarray],
    *,
    orientations: Mapping[str, Callable[[np.ndarray], np.ndarray]] = ORIENTATIONS,
) -> tuple[dict[int, float], str]:
    """``({offset: mean_abs_error}, best_orientation)`` over the scanned offsets.

    ``rendered[offset]`` must be aligned with ``frames`` element by element: entry ``i``
    of both is the same recorded moment. The orientation is chosen once, globally, so a
    per-frame flip-flop cannot manufacture a good score.
    """
    if not rendered:
        raise ValueError("no offsets to score")
    frames = np.asarray(frames, dtype=np.uint8)
    best: tuple[float, str, dict[int, float]] | None = None
    for name, transform in orientations.items():
        scores = {
            int(offset): mean_abs_error(transform(np.asarray(images, dtype=np.uint8)), frames)
            for offset, images in rendered.items()
        }
        candidate = (min(scores.values()), name, scores)
        if best is None or candidate[0] < best[0]:
            best = candidate
    assert best is not None
    return best[2], best[1]


@dataclass(frozen=True)
class AlignmentReport:
    best_offset: int
    contrast: float
    discriminative: bool
    orientation: str
    verdict: str
    scores: Mapping[int, float]
    detail: str = ""

    def as_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "best_offset": self.best_offset,
            "contrast": round(self.contrast, 3),
            "orientation": self.orientation,
            "discriminative": self.discriminative,
            "scores": {int(k): round(float(v), 3) for k, v in sorted(self.scores.items())},
            "detail": self.detail,
        }


def decide_alignment(
    scores: Mapping[int, float],
    *,
    orientation: str = "raw",
    min_contrast: float = 1.5,
    window: tuple[int, int] | None = None,
) -> AlignmentReport:
    """Turn an offset->error curve into a verdict.

    ``contrast`` is runner-up error / best error: how much better the winner is than the
    next candidate. Below ``min_contrast`` the curve does not pin anything down and the
    verdict is ``ambiguous`` -- deliberately a *third* state, because "the check passed"
    and "the check could not fail" must never look the same in a log.

    A winner at the edge of the scanned window means the true offset lies outside it:
    ``contradictory``, not ``aligned``.
    """
    if len(scores) < 2:
        best = int(next(iter(scores))) if scores else 0
        return AlignmentReport(
            best_offset=best,
            contrast=float("inf"),
            discriminative=False,
            orientation=orientation,
            verdict=VERDICT_AMBIGUOUS,
            scores=dict(scores),
            detail="fewer than two offsets scanned: nothing to compare against",
        )

    ordered = sorted(scores.items(), key=lambda item: item[1])
    (best_offset, best_error), (_, runner_up) = ordered[0], ordered[1]
    contrast = (runner_up + 1e-9) / (best_error + 1e-9)
    discriminative = contrast >= min_contrast
    # Compare against the *requested* window, not the offsets that happened to be
    # renderable: a truncated scan would otherwise make the last available offset look
    # like an edge case and mislabel a correct mapping.
    bounds = window if window is not None else (min(scores), max(scores))
    at_edge = best_offset in bounds

    if not discriminative:
        verdict = VERDICT_AMBIGUOUS
        detail = (
            f"contrast {contrast:.2f} < {min_contrast}: the window cannot separate "
            f"offset {best_offset} from its neighbours (static frames, wrong episode, or "
            "a renderer that does not reproduce the recorded view)"
        )
    elif at_edge:
        verdict = VERDICT_CONTRADICTORY
        detail = (
            f"best offset {best_offset} is at the edge of the scanned window {bounds}: "
            "the true offset is outside it, so this mapping is wrong"
        )
    else:
        verdict = VERDICT_ALIGNED
        detail = f"offset {best_offset} beats the runner-up by {contrast:.2f}x"

    return AlignmentReport(
        best_offset=int(best_offset),
        contrast=float(contrast),
        discriminative=discriminative,
        orientation=orientation,
        verdict=verdict,
        scores=dict(scores),
        detail=detail,
    )


def select_motion_frames(
    frames: np.ndarray,
    count: int,
    offset_window: tuple[int, int] | None = None,
) -> tuple[list[int], float]:
    """Pick the ``count`` most-active frame indices and report their motion energy.

    The alignment check is only meaningful where the scene moves: LIBERO episodes open
    with the arm settling, so a window taken from the start would let an off-by-one pass
    any threshold. Selecting the highest-motion frames is the cheapest way to guarantee
    the check *can* fail, and returning the energy lets the caller reject the episode
    when even the best frames are static.
    """
    if len(frames) < 2 or count <= 0:
        return [], 0.0
    low, high = offset_window if offset_window else (0, 0)
    usable = np.arange(max(0, -low), len(frames) - max(0, high))
    if usable.size < 2:
        return [], 0.0
    deltas = np.abs(np.diff(frames.astype(np.float32), axis=0)).mean(axis=(1, 2, 3))
    # A frame is "active" if either neighbouring transition is; keep whole pairs so the
    # selection never mixes a busy frame with a still one at the same state distance.
    activity = np.maximum(
        np.concatenate([[0.0], deltas]),
        np.concatenate([deltas, [0.0]]),
    )
    order = usable[np.argsort(activity[usable])[::-1][: max(1, count)]]
    indices = sorted({int(i) + 1 for i in order if i + 1 in usable} | {int(i) for i in order})
    return indices, float(activity[order].mean())


# ------------------------------------------------------- LeRobot episode side
@dataclass(frozen=True)
class LeRobotEpisode:
    episode_index: int
    length: int
    tasks: tuple[str, ...]


def read_lerobot_episodes(dataset_dir: Path) -> list[LeRobotEpisode]:
    """``meta/episodes.jsonl`` -> episodes ordered by ``episode_index``."""
    path = Path(dataset_dir) / "meta" / "episodes.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing; not a LeRobot v2 dataset")
    episodes = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        episodes.append(
            LeRobotEpisode(
                episode_index=int(record["episode_index"]),
                length=int(record["length"]),
                tasks=tuple(record.get("tasks") or ()),
            )
        )
    return sorted(episodes, key=lambda episode: episode.episode_index)


def read_lerobot_episode_arrays(
        dataset_dir: Path,
        episodes: Sequence[LeRobotEpisode]) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """The local suite's per-episode states and actions, for the pairing tie-break.

    Frame counts alone cannot tell two same-length demos apart, and the HDF5 copy and the LeRobot
    conversion do not always list them in the same order. The recorded arrays are the identity
    that survives that reordering: the correct demo's ``obs/ee_states`` and first six action
    channels follow the episode's ``observation.state`` and ``action`` frame by frame.
    """
    # Local v2 suites store each episode in its own Parquet file. Opening the
    # full LeRobotDataset here reads every episode and loads the video stack,
    # even on a rank resuming a single unfinished task.
    meta = Path(dataset_dir) / "meta" / "info.json"
    if meta.is_file():
        info = json.loads(meta.read_text())
        if "{episode_index" in info.get("data_path", "") and info["data_path"].endswith(".parquet"):
            return _read_episode_parquet(Path(dataset_dir), episodes, info)

    from lerobot.common.datasets import lerobot_dataset as _lerobot

    dataset = _lerobot.LeRobotDataset(str(dataset_dir))
    states: dict[int, np.ndarray] = {}
    actions: dict[int, np.ndarray] = {}
    for episode in episodes:
        start = int(dataset.episode_data_index["from"][episode.episode_index])
        end = int(dataset.episode_data_index["to"][episode.episode_index])
        rows = dataset.hf_dataset.select(range(start, end))
        states[episode.episode_index] = np.stack(
            [np.asarray(value, dtype=np.float64) for value in rows["observation.state"]])
        actions[episode.episode_index] = np.stack(
            [np.asarray(value, dtype=np.float64) for value in rows["action"]])
    return states, actions


def _read_episode_parquet(root: Path, episodes: Sequence[LeRobotEpisode], info: dict):
    import pyarrow as pa
    import pyarrow.parquet as pq

    columns = ["episode_index", "frame_index", "timestamp", "observation.state", "action"]
    states, actions = {}, {}
    for episode in episodes:
        index = episode.episode_index
        path = root / info["data_path"].format(episode_index=index, episode_chunk=index // info["chunks_size"])
        with pq.ParquetFile(path) as parquet:
            rows = parquet.read(columns=columns, use_threads=False)
        if (rows.num_rows != episode.length or not np.all(rows["episode_index"].to_numpy() == index)
                or not np.array_equal(rows["frame_index"].to_numpy(), np.arange(episode.length))):
            raise ValueError(f"{path}: episode or frame indices disagree with LeRobot metadata")
        timestamps = rows["timestamp"].to_numpy()
        if not np.isfinite(timestamps).all() or not np.allclose(np.diff(timestamps), 1 / info["fps"],
                                                              rtol=0, atol=1e-4):
            raise ValueError(f"{path}: timestamps disagree with the recorded frame rate")
        for key, target, width in (("observation.state", states, 8), ("action", actions, 7)):
            column = rows[key].combine_chunks()
            if pa.types.is_fixed_size_list(column.type):
                values = column.flatten().to_numpy().reshape(len(column), column.type.list_size)
            else:
                values = column.to_pylist()
            array = np.asarray(values, dtype=np.float64)
            if array.shape != (episode.length, width) or not np.isfinite(array).all():
                raise ValueError(f"{path}: invalid {key} array")
            target[index] = array
    return states, actions


def episodes_for_task(episodes: Sequence[LeRobotEpisode], task: str) -> list[LeRobotEpisode]:
    """Episodes whose (single) task is ``task``, in ``episode_index`` order."""
    wanted = task.strip().lower()
    return [episode for episode in episodes if any(name.strip().lower() == wanted for name in episode.tasks)]


def task_from_hdf5_path(path: Path) -> str:
    """``.../put_the_cream_cheese_in_the_bowl_demo.hdf5`` -> ``put the cream cheese in the bowl``.

    LIBERO names the demo file after the bddl task, and the LeRobot task string is the same
    words with spaces, so the two sides can be matched without a hand-written table. ``libero_10``
    and ``libero_90`` prefix the file with a scene name (``STUDY_SCENE1_...``), which is not part
    of the task.
    """
    stem = Path(path).stem.removesuffix("_demo")
    scene = re.match(r"^[A-Z]+(?:_[A-Z]+)*_SCENE[0-9]+_", stem)
    if scene:
        stem = stem[scene.end():]
    return stem.replace("_", " ")


def resolve_hdf5_path(hdf5_root: Path, suite_dir_name: str, task: str | None = None) -> Path:
    """Locate the demo file for a suite, in either published layout.

    * **suite layout** (official LIBERO release, and what the file names in this repo's
      configs assume): one ``<suite>.hdf5`` whose ``demo_k`` are global across the suite.
    * **per-task layout** (OpenVLA's ``regenerate_libero_dataset.py`` output, i.e. the
      actual upstream of ``openvla/modified_libero_rlds`` and therefore of the local
      training data): one ``<task>_demo.hdf5`` per task, 256x256 images, no-ops removed.

    The per-task layout is the one that can be byte-exact with the LeRobot frames, so it
    is preferred when present.
    """
    root = Path(hdf5_root)
    suite = root / f"{expected_hdf5_name(suite_dir_name)[:-len('.hdf5')]}.hdf5"
    suite_alt = root / expected_hdf5_name(suite_dir_name)
    per_task_dir = root / expected_hdf5_name(suite_dir_name)[:-len(".hdf5")]
    if task and per_task_dir.is_dir():
        stem = task.replace(" ", "_")
        candidate = per_task_dir / f"{stem}_demo.hdf5"
        if candidate.is_file():
            return candidate
        # libero_10 and libero_90 name the file after the scene ("STUDY_SCENE1_<task>_demo.hdf5"),
        # so the task identifies the file as a suffix and the task string alone cannot name it.
        matches = sorted(per_task_dir.glob(f"*_{stem}_demo.hdf5"))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise FileNotFoundError(
                f"{per_task_dir}: {len(matches)} files end with {stem!r}: {[match.name for match in matches]}")
        raise FileNotFoundError(f"{candidate} missing (per-task layout under {per_task_dir})")
    for candidate in (suite, suite_alt):
        if candidate.is_file():
            return candidate
    if per_task_dir.is_dir():
        raise FileNotFoundError(
            f"{per_task_dir} holds per-task files; pass --task to choose one "
            f"(found: {sorted(p.name for p in per_task_dir.glob('*_demo.hdf5'))[:3]}...)"
        )
    raise FileNotFoundError(f"no demo file for {suite_dir_name} under {root}")


def _mean_frame_distance(left: np.ndarray, right: np.ndarray, *, width: int | None = None,
                         samples: int = 32) -> float:
    """Mean absolute difference over up to ``samples`` frames at the same indices."""
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    frames = min(len(left), len(right))
    if frames < 1:
        return float("inf")
    indices = np.linspace(0, frames - 1, min(frames, samples)).astype(int)
    width = min(left.shape[-1], right.shape[-1]) if width is None else min(
        width, left.shape[-1], right.shape[-1])
    return float(np.abs(left[indices, :width] - right[indices, :width]).mean())


def _state_distance(left: np.ndarray, right: np.ndarray) -> float:
    return _mean_frame_distance(left, right)


def _action_distance(left: np.ndarray, right: np.ndarray) -> float:
    """The six OSC channels only: the local gripper convention is deliberately not compared here."""
    return _mean_frame_distance(left, right, width=6)


def pair_demos_with_episodes(
    demo_lengths: Mapping[str, int],
    episodes: Sequence[LeRobotEpisode],
    *,
    by: str = "length",
    demo_proprio: Mapping[str, np.ndarray] | None = None,
    episode_states: Mapping[int, np.ndarray] | None = None,
    demo_actions: Mapping[str, np.ndarray] | None = None,
    episode_actions: Mapping[int, np.ndarray] | None = None,
    action_tolerance: float | None = None,
) -> tuple[list[tuple[str, LeRobotEpisode]], list[str], list[str]]:
    """Match demos to LeRobot episodes and report what could not be matched.

    ``by="index"`` assumes demo order survived (true for a single-file suite HDF5).
    ``by="length"`` matches on the frame count, which is what the real data needs: the
    OpenVLA regeneration was replayed, so a handful of episodes end up one or two frames
    longer or shorter than in the copy that produced the LeRobot dataset, and a few are
    missing entirely. Measured on ``libero_goal/put_the_cream_cheese_in_the_bowl``:
    39 demos vs 40 episodes, 36 lengths in common -- so index pairing is wrong for four
    episodes and right for thirty-six, which is exactly the kind of "mostly works"
    mapping that silently poisons a dataset.

    Unmatched demos are returned, never dropped silently: they are the ones whose frame
    count disagrees, i.e. the ones whose frame->state mapping cannot be trusted.

    Same-length demos are ambiguous to frame count alone, and the regeneration can list them in a
    different order. When ``demo_proprio``/``episode_states`` (and, when available,
    ``demo_actions``/``episode_actions``) are supplied, the candidates of one length are resolved
    by the recorded arrays: the demo whose proprio and six OSC action channels follow the
    episode's ``observation.state``/``action`` is the pair. Actions dominate the score because
    they are frame-exact while two states of the same task can be similar; the gripper is excluded
    from the action distance because the local suite stores it inverted. Without them the first
    candidate is used, as before.

    Returns ``(pairs, unmatched_demos, unmatched_episodes)``.
    """
    demos = sorted(demo_lengths, key=lambda name: int(name.split("_")[-1]))
    if by == "index":
        pairs = list(zip(demos, episodes, strict=False))
        problems = [
            f"{demo}: {demo_lengths[demo]} states vs episode {episode.episode_index}: "
            f"{episode.length} frames"
            for demo, episode in pairs
            if demo_lengths[demo] != episode.length
        ]
        return pairs, problems, []

    if by != "length":
        raise ValueError(f"unknown pairing mode {by!r}")

    by_length: dict[int, list[LeRobotEpisode]] = {}
    for episode in episodes:
        by_length.setdefault(episode.length, []).append(episode)
    by_demo_length: dict[int, list[str]] = {}
    for demo in demos:
        by_demo_length.setdefault(demo_lengths[demo], []).append(demo)

    assignment: dict[str, LeRobotEpisode] = {}
    for length, group in sorted(by_demo_length.items()):
        candidates = by_length.get(length, [])
        if not candidates:
            continue
        if demo_proprio is None or episode_states is None:
            # The historical order pairing: first demo takes the first episode of that length.
            for demo in group:
                if candidates:
                    assignment[demo] = candidates.pop(0)
            continue
        # A per-demo greedy choice is not enough: an earlier demo can claim the episode that a
        # later demo matches exactly (actions), leaving both mispaired. Score the whole length
        # group and take the globally cheapest pairs first.
        scored = []
        for demo in group:
            for episode in candidates:
                score = float("inf")
                measured = False
                if demo in demo_proprio and episode.episode_index in episode_states:
                    score = _state_distance(demo_proprio[demo],
                                            episode_states[episode.episode_index])
                    measured = True
                if (demo_actions is not None and episode_actions is not None
                        and demo in demo_actions
                        and episode.episode_index in episode_actions):
                    score = (0.0 if score == float("inf") else score) + 10.0 * _action_distance(
                        demo_actions[demo], episode_actions[episode.episode_index])
                    measured = True
                scored.append((score, demo, episode, measured))
        scored.sort(key=lambda item: (item[0], item[1], item[2].episode_index))
        used_episodes: set[int] = set()
        for _score, demo, episode, _measured in scored:
            if demo in assignment or episode.episode_index in used_episodes:
                continue
            assignment[demo] = episode
            used_episodes.add(episode.episode_index)

    pairs = [(demo, assignment[demo]) for demo in demos if demo in assignment]

    # A length group with no exact counterpart still gets an assignment, and that assignment teaches
    # one demonstration's actions on another demonstration's frames. The recorded arrays are the only
    # evidence available, so a pair whose actions they do not reproduce is reported instead of kept:
    # correct pairs score ~1e-8 and mismatches 0.6-1.8, so the tolerance separates them by orders of
    # magnitude rather than by a tuned margin.
    rejected: list[tuple[str, LeRobotEpisode, float]] = []
    if action_tolerance is not None and demo_actions is not None and episode_actions is not None:
        kept: list[tuple[str, LeRobotEpisode]] = []
        for demo, episode in pairs:
            if demo in demo_actions and episode.episode_index in episode_actions:
                residual = _action_distance(demo_actions[demo], episode_actions[episode.episode_index])
            else:
                residual = float("inf")
            if residual <= action_tolerance:
                kept.append((demo, episode))
            else:
                rejected.append((demo, episode, residual))
        pairs = kept
    unmatched_demos = [
        f"{demo}: {demo_lengths[demo]} states, no unassigned episode of that length"
        for demo in demos if demo not in assignment
    ]
    matched = {episode.episode_index for _, episode in pairs}
    unmatched_episodes = [
        f"episode {episode.episode_index}: {episode.length} frames, no unassigned demo of that length"
        for episode in episodes
        if episode.episode_index not in matched
    ]
    for demo, episode, residual in rejected:
        unmatched_episodes.append(
            f"episode {episode.episode_index}: {episode.length} frames, best demo {demo} reproduces "
            f"its actions only to {residual:.3g} (tolerance {action_tolerance:g})")
        unmatched_demos.append(
            f"{demo}: paired with episode {episode.episode_index} by length only, action residual "
            f"{residual:.3g} (tolerance {action_tolerance:g})")
    return pairs, unmatched_demos, unmatched_episodes


def lerobot_episode_frames(
    dataset_dir: Path,
    camera_key: str,
    episode_index: int,
) -> np.ndarray:
    """Decode one episode's mp4 straight from the LeRobot dataset (``(T, H, W, 3)`` uint8).

    Fallback for when no pre-decoded frame store exists. LIBERO's mp4s are AV1 and
    libdav1d leaks a thread pool per opened decoder (see ``docs/PI05.md``), which is why
    the training loader uses a frame store -- for a one-off check of a few episodes that
    does not matter.
    """
    import torchvision

    base = Path(dataset_dir) / "videos"
    candidates = list(base.glob(f"*/{camera_key}/episode_{episode_index:06d}.mp4"))
    if not candidates:
        raise FileNotFoundError(f"no video for episode {episode_index} under {base}/*/{camera_key}/")
    video, _, _ = torchvision.io.read_video(str(candidates[0]), pts_unit="sec")
    return video.numpy()


def resolve_state_window(
    states: np.ndarray,
    frame_indices: Sequence[int],
    offset: int,
) -> np.ndarray | None:
    """``states[frame + offset]`` for every frame, or ``None`` if any index is out of range."""
    wanted = np.asarray(frame_indices) + offset
    if wanted.size == 0 or wanted.min() < 0 or wanted.max() >= len(states):
        return None
    return states[wanted]
