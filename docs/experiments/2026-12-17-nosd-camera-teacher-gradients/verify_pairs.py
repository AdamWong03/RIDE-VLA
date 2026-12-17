"""Audit the numeric portion of the local pairs_v2 cache, in read-only mode.

Run from the repo root. Requires NumPy, h5py, and pyarrow. No torch, GPU,
image decoding, videos, model, data loader workers, or simulator are needed.
Only the optional --output argument writes anything, a small per-task CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def meta(folder, name, key):
    items = [json.loads(line) for line in (folder / "meta" / (name + ".jsonl")).read_text().splitlines()]
    out = {item[key]: item for item in items}
    assert len(out) == len(items)
    return out


def numeric_columns(lerobot, info, ep):
    name = info["data_path"].format(episode_index=ep, episode_chunk=ep // info["chunks_size"])
    keys = ["frame_index", "episode_index", "task_index", "observation.state", "action"]
    with pq.ParquetFile(lerobot / name, memory_map=False, pre_buffer=False) as reader:
        record = reader.read(columns=keys, use_threads=False)
        return {k: np.asarray(record[k].to_pylist()) for k in keys}


def motion_key(a):
    # Signed zeros compare equal. All other float32 values must match exactly.
    values = np.array(a[:, :6], dtype="<f4", order="C", copy=True)
    values[values == 0] = 0
    return hashlib.sha256(values.tobytes()).digest()


def verify_static_poses(group, seen, reference):
    """Check per-demo XML placements. No images or simulator needed."""
    keys = reference["fixture_keys"].split()
    assert len(keys) == int(reference["fixtures"])
    count, frames = Counter(), Counter()
    positions = []
    for demo in sorted(seen):
        root = ET.fromstring(group[demo].attrs["model_file"])
        fixed = {
            node.get("name"): node
            for node in root.findall("./worldbody/body")
            if node.get("name", "").endswith("_main") and node.find("joint") is None and node.find("freejoint") is None
        }
        assert set(fixed) == {k + "_main" for k in keys}, (reference["task"], demo, list(fixed), keys)
        sample = []
        for key in keys:
            b = fixed[key + "_main"]
            a = np.fromstring(b.get("pos", "0 0 0") + " " + b.get("quat", "1 0 0 0"), sep=" ")
            assert a.shape == (7,)
            assert np.isclose(np.linalg.norm(a[3:]), 1, atol=1e-5)
            a[3:] /= np.linalg.norm(a[3:])
            sample.append(a)
        values = np.asarray(sample, dtype=float).reshape(-1, 7)
        count[values.tobytes()] += 1
        frames[values.tobytes()] += len(group[demo]["states"])
        positions.append(values[:, :3])
    assert len(count) == int(reference["distinct"])
    assert max(count.values()) == int(reference["max_shared"])
    assert max(frames.values()) == int(reference["max_shared_frames"])
    if keys:
        q = np.stack(positions)
        a, b = np.triu_indices(len(seen), 1)
        d = np.linalg.norm(q[a] - q[b], axis=-1).max(axis=1) * 1000
        assert np.isclose(d.max(), float(reference["max_mm"]))
        assert np.isclose(np.median(d), float(reference["median_mm"]))


def check_task(root, suite, m, prompt, rec, files, info, tasks, episodes, validation, fixture):
    name = Path(rec["hdf5"]).stem.removesuffix("_demo")
    rejected = {r.split(":", 1)[0]: r for r in rec["unmatched_demos"]}
    outside = {k for k, v in rejected.items() if "action residual" in v}
    assert len(rejected) == len(rec["unmatched_demos"])
    assert all("tolerance 0.05)" in rejected[k] for k in outside)
    assert all("no unassigned episode" in rejected[k] for k in rejected.keys() - outside)
    val = validation[(suite, name)]
    assert len(val) == 3
    assert val <= rejected.keys()
    lerobot = root / Path(m["lerobot_root"]).name
    path = root / "hdf5" / (suite + "_no_noops") / Path(rec["hdf5"]).name
    seen = set()
    signed = Counter()
    stats = Counter()
    all_errors = []
    with h5py.File(path, "r", rdcc_nbytes=262144) as h:
        group = h["data"]
        assert len(group) == rec["demos"] == 50
        actions = {k: d["actions"][()].astype(np.float32) for k, d in group.items()}
        index = {motion_key(v): k for k, v in actions.items()}
        assert len(index) == len(actions)
        assert set(rejected) <= actions.keys()
        for k, a in actions.items():
            assert a.ndim == 2
            assert a.shape[1] == 7
            assert np.isfinite(a).all()
            assert len(a) == group[k]["states"].shape[0]
            assert len(a) >= 10
            assert np.isin(a[:, 6], [-1.0, 1.0]).all()
            source = "excluded" if k in rejected else "train"
            stats[source + "_frames"] += len(a)
            stats[source + "_terminal"] += int(group[k]["dones"][-1] == 1 and group[k]["rewards"][-1] == 1)
            if k in val:
                stats["val_frames"] += len(a)
        part_names = set()
        for key in rec["files"]:
            archive = files.pop(key)
            part_names.add(archive.parent)
            ep = int(re.search(r"__([0-9]+)\.npz$", key).group(1))
            with np.load(archive, allow_pickle=False) as z:
                assert str(z["source"]) == "same_state_render"
                assert str(z["task"]) == prompt
                assert str(z["suite"]) == m["suite"]
                assert int(z["n_variants"]) == 4
                a, robot = z["actions"], z["proprio"]
            assert a.dtype == robot.dtype == np.float32
            assert robot.shape == (len(a), 8)
            assert np.isfinite(robot).all()
            demo = index[motion_key(a)]
            assert demo not in seen
            assert demo not in rejected
            seen.add(demo)
            assert np.array_equal(a, actions[demo])
            n = len(a)
            assert episodes[ep]["length"] == n
            assert episodes[ep]["tasks"] == [prompt]
            table = numeric_columns(lerobot, info, ep)
            assert np.array_equal(table["frame_index"], np.arange(n))
            assert np.all(table["episode_index"] == ep)
            labels = np.unique(table["task_index"])
            assert len(labels) == 1
            assert tasks[int(labels[0])]["task"] == prompt
            y = table["action"]
            assert y.shape == a.shape
            assert np.isfinite(y).all()
            assert np.array_equal(table["observation.state"].astype(np.float32), robot)
            # LeRobot uses 1=open and 0=closed. LIBERO stores -1=open and +1=closed.
            assert np.array_equal(a[:, 6], 1.0 - 2.0 * y[:, 6])
            errors = np.abs(a[:, :6] - y[:, :6])
            all_errors.append(errors)
            stats["different_motion_rows"] += int(np.count_nonzero(np.any(errors > 0, axis=1)))
            stats["large_motion_rows"] += int(np.count_nonzero(np.any(errors > 1e-4, axis=1)))
            stats["different_grip_sign"] += int(np.count_nonzero((a[:, 6] > 0) != (y[:, 6] > 0)))
            stats["different_grip_rows"] += int(np.count_nonzero(a[:, 6] != y[:, 6]))
            signed.update(zip((a[:, 6] > 0).astype(int), (y[:, 6] > 0).astype(int), strict=True))
        assert seen == actions.keys() - rejected.keys()
        assert len(seen) == rec["episodes_kept"] == len(rec["files"])
        assert stats["train_frames"] == rec["frames"]
        assert len(part_names) == 1
        verify_static_poses(group, seen, fixture[(suite, name)])
    err = np.concatenate(all_errors, axis=0)
    assert err.shape == (stats["train_frames"], 6)
    return dict(
        suite=suite,
        task=name,
        train=len(seen),
        excluded=len(rejected),
        length_only=len(rejected) - len(outside),
        residual=len(outside),
        val_residual=len(val & outside),
        train_frames=stats["train_frames"],
        excluded_frames=stats["excluded_frames"],
        val_frames=stats["val_frames"],
        train_terminal=stats["train_terminal"],
        excluded_terminal=stats["excluded_terminal"],
        motion_abs_sum=f"{err.sum():.12g}",
        motion_max=f"{err.max():.12g}",
        different_motion_rows=stats["different_motion_rows"],
        large_motion_rows=stats["large_motion_rows"],
        different_grip_sign=stats["different_grip_sign"],
        different_grip_rows=stats["different_grip_rows"],
        **{f"sign_{a}{b}": signed[a, b] for a in [0, 1] for b in [0, 1]},
    )


def main():
    if not __debug__:
        raise RuntimeError("This check needs Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="Parent of pairs_v2, hdf5 and the four LeRobot directories")
    parser.add_argument(
        "--output", type=Path, help="Write a new report here instead of comparing to the checked-in CSV"
    )
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    if args.data_root is None:
        root = Path(load(Path("runs/direct_base_ecsd_s42/args.json"))["data"]).parent
    else:
        root = args.data_root
    val = {}
    with (HERE / "development.csv").open(encoding="utf-8", newline="") as source:
        for r in csv.DictReader(source):
            val.setdefault((r["suite"], r["task"]), set()).add(r["demo"])
    assert len(val) == 40
    with (HERE / "fixture_coverage.csv").open(encoding="utf-8", newline="") as fp:
        fixture = {(r["suite"], r["task"]): r for r in csv.DictReader(fp)}
    assert set(fixture) == set(val)
    results = []
    for suite in SUITES:
        path = root / "pairs_v2" / (suite + "_pairs_v2")
        m = load(path / "manifest.json")
        assert m["commit"] == "cc97ce3"
        assert m["source"] == "same_state_render"
        assert m["resolution"] == 224
        assert m["variants"] == 4
        assert m["suite"].startswith(suite + "_")
        lerobot = root / Path(m["lerobot_root"]).name
        tasks = meta(lerobot, "tasks", "task_index")
        episodes = meta(lerobot, "episodes", "episode_index")
        info = load(lerobot / "meta" / "info.json")
        archives = list(path.glob("part*/*.npz"))
        files = {f.name: f for f in archives}
        assert len(files) == len(archives) == m["totals"]["episodes_kept"]
        for prompt, rec in sorted(m["tasks"].items()):
            r = check_task(root, suite, m, prompt, rec, files, info, tasks, episodes, val, fixture)
            results.append(r)
            print(len(results), r["suite"], r["train"], r["motion_max"], r["different_grip_sign"], flush=True)
        assert not files
    assert len(results) == 40
    assert sum(r["train"] for r in results) == 1488
    assert sum(r["train_frames"] for r in results) == 236713
    if args.output:
        with args.output.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
    else:
        with (HERE / "pair_sources.csv").open(encoding="utf-8", newline="") as source:
            assert list(csv.DictReader(source)) == [{k: str(v) for k, v in r.items()} for r in results]
    print("Verified all cached motion sequences and the excluded-demo list.")


if __name__ == "__main__":
    main()
