"""Reproduce the RoboTwin v3 timeline checks and optional adjust_bottle spot checks.

Read-only diagnostic for TianxingChen/RoboTwin2.0 at 3dc3b79. Counts stored in
container headers do not certify that all compressed frames can be decoded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CAMERAS = {"cam_high": "cam_head", "cam_left_wrist": "cam_left_wrist", "cam_right_wrist": "cam_right_wrist"}
JOINTS = ("left_arm_joint_states", "left_ee_joint_states", "right_arm_joint_states", "right_ee_joint_states")


def read_table(folder: Path, columns: list[str]) -> pa.Table:
    return pa.concat_tables([pq.read_table(p, columns=columns) for p in sorted(folder.glob("chunk-*/*.parquet"))])


def video_path(root: Path, camera: str, chunk: int, file: int) -> Path:
    return root / "videos" / f"observation.images.{camera}" / f"chunk-{chunk:03d}" / f"file-{file:03d}.mp4"


def timeline(root: Path, camera: str, episodes: pa.Table, fps: int) -> tuple[np.ndarray, dict]:
    prefix = f"videos/observation.images.{camera}/"
    start, end = (episodes[prefix + suffix].to_numpy() * fps for suffix in ("from_timestamp", "to_timestamp"))
    ticks = np.stack((start, end))
    if not np.allclose(ticks, ticks.round(), rtol=0, atol=1e-4):
        raise ValueError(f"{camera} has fractional frame boundaries")
    start, end = ticks.round().astype(np.int64)
    chunk_file = np.stack([episodes[prefix + k].to_numpy() for k in ("chunk_index", "file_index")], axis=1)
    streams = {}
    for chunk, file in np.unique(chunk_file, axis=0):
        rows = np.all(chunk_file == [chunk, file], axis=1)
        lo, hi = start[rows], end[rows]
        if lo[0] != 0 or np.any(hi <= lo) or not np.array_equal(hi[:-1], lo[1:]):
            raise ValueError(f"{camera} has overlapping or discontinuous episodes")
        path = video_path(root, camera, chunk, file)
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            if stream.frames != hi[-1] or stream.average_rate != fps:
                raise ValueError(f"{path} disagrees with episode metadata")
            streams[str(path.relative_to(root))] = stream.frames
    deficit = episodes["length"].to_numpy() - (end - start)
    values, counts = np.unique(deficit, return_counts=True)
    return deficit, {
        "container_frames": sum(streams.values()),
        "episodes_by_missing_frames": {str(k): int(n) for k, n in zip(values, counts, strict=True)},
        "streams": streams,
    }


def first_episode(root: Path, camera: str, episodes: pa.Table, images: np.ndarray, fps: int) -> dict:
    """Compare RGB values at the two plausible offsets, without changing either dataset."""
    prefix = f"videos/observation.images.{camera}/"
    if any(episodes[prefix + k][0].as_py() != 0 for k in ("chunk_index", "file_index", "from_timestamp")):
        raise ValueError("Expected episode 0 at the start of each first video")
    n = round(episodes[prefix + "to_timestamp"][0].as_py() * fps)
    if len(images) - n not in (0, 1):
        raise ValueError("Spot check expects at most one missing frame")
    with av.open(str(video_path(root, camera, 0, 0))) as container:
        frames = container.decode(video=0)
        rgb = np.stack([next(frames).to_ndarray(format="rgb24") for _ in range(n)]).astype(np.int16)
    same = np.abs(rgb - images[:n]).mean(axis=(1, 2, 3))
    result = {"frames": n, "same_index_mae": round(float(same.mean()), 4)}
    if len(images) == n + 1:
        shifted = np.abs(rgb - images[1:]).mean(axis=(1, 2, 3))
        # Cost for omitting HDF5 image k: compare indices before k, then use offset +1.
        costs = (np.r_[0, same.cumsum()] + np.r_[shifted[::-1].cumsum()[::-1], 0]) / n
        result["best_single_skip_h5_index"] = int(costs.argmin())
        result["best_single_skip_mae"] = round(float(costs.min()), 4)
    return result


def sample(root: Path, raw: Path, episodes: pa.Table, state: np.ndarray, action: np.ndarray, fps: int) -> dict:
    # Add RoboTwin/data to PYTHONPATH for the upstream dual-format JPEG reader.
    from decode_image_bit import decode_image_bit

    results = {}
    for index in (0, 16):
        start = episodes["dataset_from_index"][index].as_py()
        stop = start + episodes["length"][index].as_py()
        with h5py.File(raw / f"episode_{index:07d}.hdf5") as h5:
            for key, data in (("state", state), ("action", action)):
                actual = np.concatenate([h5[f"{key}/{part}"][:] for part in JOINTS], axis=1)
                if not np.array_equal(actual, data[start:stop]):
                    raise ValueError(f"adjust_bottle episode {index} has different {key}")
            instructions = json.loads(h5["instructions"][()])
            if episodes["tasks"][index].as_py()[0] not in instructions:
                raise ValueError(f"Unknown v3 prompt for episode {index}")
            entry = {"matched_state_action_rows": stop - start, "candidate_instructions": len(instructions)}
            results[str(index)] = entry
            for camera, source in CAMERAS.items():
                images = decode_image_bit(h5[f"vision/{source}/colors"][:])
                if images.shape != (stop - start, 240, 320, 3):
                    raise ValueError(f"Unexpected {camera} images in episode {index}")
                if index == 0:
                    entry[camera] = first_episode(root, camera, episodes, images, fps)
    return results


def audit(root: Path, raw: Path | None) -> dict:
    info = json.loads((root / "meta/info.json").read_text())
    fields = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    video_keys = [f"videos/observation.images.{camera}/{field}" for camera in CAMERAS for field in fields]
    episodes = read_table(
        root / "meta/episodes",
        ["episode_index", "tasks", "length", "dataset_from_index", "dataset_to_index", *video_keys],
    )
    data = read_table(
        root / "data", ["index", "episode_index", "frame_index", "task_index", "observation.state", "action"]
    )
    lengths = episodes["length"].to_numpy()
    ends = lengths.cumsum()
    starts = ends - lengths
    if info["total_episodes"] != len(episodes) or info["total_frames"] != len(data) or ends[-1] != len(data):
        raise ValueError("Incorrect dataset totals")
    expected = [
        (episodes["episode_index"], np.arange(len(episodes))),
        (episodes["dataset_from_index"], starts),
        (episodes["dataset_to_index"], ends),
        (data["index"], np.arange(len(data))),
        (data["episode_index"], np.repeat(np.arange(len(episodes)), lengths)),
        (data["frame_index"], np.arange(len(data)) - np.repeat(starts, lengths)),
    ]
    if not all(np.array_equal(column.to_numpy(), index) for column, index in expected):
        raise ValueError("Inconsistent row order or episode boundaries")
    tasks = pq.read_table(root / "meta/tasks.parquet")
    prompts = dict(zip(tasks["task_index"].to_pylist(), tasks["__index_level_0__"].to_pylist(), strict=True))
    task_indices = data["task_index"].to_numpy()
    if len(prompts) != info["total_tasks"] or not np.array_equal(
        task_indices, np.repeat(task_indices[starts], lengths)
    ):
        raise ValueError("Incorrect task count or inconsistent task indices inside an episode")
    if any(
        [prompts[index]] != text
        for index, text in zip(task_indices[starts], episodes["tasks"].to_pylist(), strict=True)
    ):
        raise ValueError("Episode prompts do not match task indices")
    state, action = (np.stack(data[key].to_numpy()) for key in ("observation.state", "action"))
    if not all(x.shape == (len(data), 14) and np.isfinite(x).all() for x in (state, action)):
        raise ValueError("Invalid joint data")
    adjacent = np.diff(data["episode_index"].to_numpy()) == 0
    delta = np.abs(action[:-1][adjacent] - state[1:][adjacent])
    cameras = {}
    missing = []
    for camera in CAMERAS:
        deficit, cameras[camera] = timeline(root, camera, episodes, info["fps"])
        missing.append(deficit)
    report = {
        "fps": info["fps"],
        "episodes": len(episodes),
        "rows": len(data),
        "unique_task_indices": len(np.unique(task_indices)),
        "adjacent_pairs": len(delta),
        "action_next_state_max_abs": float(delta.max()),
        "full_50_step_windows": int(np.maximum(lengths - 49, 0).sum()),
        "episodes_any_camera_short": int(np.any(np.stack(missing) > 0, axis=0).sum()),
        "cameras": cameras,
    }
    if raw is not None:
        report["adjust_bottle"] = sample(root, raw, episodes, state, action, info["fps"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="extracted RoboTwin_lerobot_v30 directory")
    parser.add_argument("--adjust-bottle", type=Path, help="demo_clean/adjust_bottle/aloha_agilex/data")
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.adjust_bottle), indent=2))
