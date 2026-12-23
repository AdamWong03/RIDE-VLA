"""Join HDF5 pre-action states to LeRobot proprioception by the full command sequence."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")


@dataclass(frozen=True)
class Task:
    suite: str
    name: str

    @property
    def prompt(self) -> str:
        return re.sub(r"^.*?SCENE\d+_", "", self.name).replace("_", " ")

    @property
    def key(self) -> str:
        return f"{self.suite}/{self.name}"

    def hdf5(self, root: Path) -> Path:
        return root / "hdf5" / f"{self.suite}_no_noops" / f"{self.name}_demo.hdf5"


def tasks(root: Path) -> list[Task]:
    result = []
    for suite in SUITES:
        files = sorted((root / "hdf5" / f"{suite}_no_noops").glob("*_demo.hdf5"))
        if len(files) != 10:
            raise ValueError(f"expected 10 HDF5 tasks in {suite}, found {len(files)}")
        result.extend(Task(suite, f.stem.removesuffix("_demo")) for f in files)
    return result


@dataclass(frozen=True)
class Demo:
    name: str
    episode: int
    proprio: np.ndarray
    actions: np.ndarray


def _episode(path: Path, index: int, length: int, fps: float) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    columns = ["episode_index", "frame_index", "timestamp", "observation.state", "action"]
    with pq.ParquetFile(path) as parquet:
        rows = parquet.read(columns=columns, use_threads=False)
    if (
        rows.num_rows != length
        or not np.all(rows["episode_index"].to_numpy() == index)
        or not np.array_equal(rows["frame_index"].to_numpy(), np.arange(length))
    ):
        raise ValueError(f"{path}: episode or frame indices disagree with metadata")
    ts = rows["timestamp"].to_numpy()
    if not np.isfinite(ts).all() or not np.allclose(np.diff(ts), 1 / fps, rtol=0, atol=1e-4):
        raise ValueError(f"{path}: timestamps disagree with the recorded frame rate")

    def matrix(column: str, width: int) -> np.ndarray:
        values = np.asarray(rows[column].to_pylist(), dtype=np.float32)
        if values.shape != (length, width) or not np.isfinite(values).all():
            raise ValueError(f"{path}: invalid {column}")
        return values

    state, actions = matrix("observation.state", 8), matrix("action", 7)
    # LeRobot uses open=1, closed=0. The controller and the released policy use -1 and +1.
    actions[:, 6] = 1 - 2 * actions[:, 6]
    return state, actions


def read_episodes(root: Path, task: Task) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    folder = root / f"{task.suite}_no_noops_1.0.0_lerobot"
    meta = folder / "meta"
    info = json.loads((meta / "info.json").read_text())
    result = {}
    for line in (meta / "episodes.jsonl").read_text().splitlines():
        record = json.loads(line)
        if record["tasks"] != [task.prompt]:
            continue
        i = record["episode_index"]
        if i in result:
            raise ValueError(f"{folder}: duplicate episode {i}")
        path = folder / info["data_path"].format(episode_index=i, episode_chunk=i // info["chunks_size"])
        result[i] = _episode(path, i, record["length"], info["fps"])
    if not result:
        raise ValueError(f"no LeRobot episodes for {task.key}")
    return result


def match_demos(group, episodes: dict[int, tuple[np.ndarray, np.ndarray]]) -> tuple[list[Demo], dict]:
    """Compare all seven channels at LeRobot precision. Never guess when lengths collide."""
    pairs, skipped = [], []
    used = set()
    for name in sorted(group, key=lambda key: int(key.removeprefix("demo_"))):
        demo = group[name]
        actions = np.asarray(demo["actions"], dtype=np.float32)
        if not len(actions) or actions.shape != (len(demo["states"]), 7) or not np.isfinite(actions).all():
            raise ValueError(f"{name}: invalid actions or state count")
        matches = [i for i, (_, reference) in episodes.items() if np.array_equal(actions, reference)]
        if not matches:
            skipped.append(name)
            continue
        if len(matches) != 1 or matches[0] in used:
            raise ValueError(f"{name}: ambiguous action match {matches}")
        index = matches[0]
        used.add(index)
        pairs.append(Demo(name, index, episodes[index][0], actions))
    if not pairs:
        raise ValueError("no demonstrations match the LeRobot commands")
    return pairs, {"unmatched_demos": skipped, "unmatched_episodes": sorted(episodes.keys() - used)}
