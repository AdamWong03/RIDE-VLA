"""Audit LIBERO-Object start positions in demonstrations, paired supervision and the Plus registry."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ecsd.eval.libero_plus import init_state_for, read_tasks
from ecsd.eval.privileged.manifest import NOMINAL, write_csv
from ecsd.eval.privileged.objects import SUITE, rows_for
from ecsd.eval.privileged.stats import rounded


def region(path: Path):
    text = path.read_text()
    target = re.search(r"\(:objects\s+(\w+)_1\s+-\s+", text)[1]
    if f"(In {target}_1 basket_1_contain_region)" not in text:
        raise ValueError(f"Unexpected target in {path}")
    ranges = re.search(r"\(target_object_region\s+\(:target floor\)\s+\(:ranges\s+\(\s*\(([^)]+)\)", text)
    if ranges is None:
        raise ValueError(f"Unknown region in {path}")
    xy = np.fromstring(ranges[1], sep=" ").reshape(2, 2)
    return target, xy


def all_positions(state):
    # Time, 9 robot joints, N free items, then robot and item velocities.
    n, rem = divmod(len(state) - 1 - 2 * 9, 13)
    if rem or n < 7:
        raise ValueError(("Unexpected free joint layout", len(state)))
    positions = state[10 : 10 + n * 7].reshape(n, 7)
    if not np.allclose(np.linalg.norm(positions[:, 3:], axis=1), 1, atol=1e-4):
        raise ValueError("Invalid pose offsets")
    return positions[:, :2]


def summarize(group):
    out = []
    for key, items in sorted(group.items()):
        d = np.array([p["distance_m"] for p in items])
        out.append(
            {
                "group": key,
                "n": len(items),
                "in_region": sum(p["in_region"] for p in items),
                "under_5cm": int((d < 0.05).sum()),
                "over_10cm": int((d > 0.1).sum()),
                "median_m": np.median(d),
                "p95_m": np.quantile(d, 0.95),
                "max_m": np.max(d),
            }
        )
    return rounded(out)


def main():
    import h5py

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    tasks = {r["task"]: r["default"] for r in rows_for(args.docs)}
    files = args.plus / "libero/libero/bddl_files" / SUITE
    cache = args.data / "pairs_v2/libero_object_pairs_v2/manifest.json"
    record = json.loads(cache.read_text())
    rects = {}
    groups = defaultdict(list)
    points = []

    def add(name, group, key, state, **extra):
        xy = all_positions(state)[0]
        box = rects[name]
        center = box.mean(axis=0)
        result = {
            "group": group,
            "item": tasks[name],
            "id": key,
            "x": xy[0],
            "y": xy[1],
            "distance_m": np.linalg.norm(xy - center),
            "in_region": int(((box[0] <= xy) & (xy <= box[1])).all()),
            **extra,
        }
        groups[group].append(result)
        points.append(result)
        return result

    per_task = []
    for name, item in sorted(tasks.items()):
        target, rects[name] = region(files / (name + ".bddl"))
        if target != item:
            raise ValueError((target, item))
        task = record["tasks"][name.replace("_", " ")]
        omitted = {k.partition(":")[0] for k in task["unmatched_demos"]}
        path = args.data / "hdf5/libero_object_no_noops" / Path(task["hdf5"]).name
        with h5py.File(path, "r") as f:
            demos = f["data"]
            if not omitted <= set(demos.keys()) or len(demos) - len(omitted) != task["episodes_kept"]:
                raise ValueError(("Inconsistent pair selection", name))
            xy = []
            for key in sorted(demos):
                data = demos[key]["states"][0]
                p = add(name, "source", key, data, paired=int(key not in omitted))
                if p["paired"]:
                    groups["paired"].append(p)
                    xy.append((p["x"], p["y"]))
            center = rects[name].mean(axis=0)
            distance = np.linalg.norm(np.array(xy) - center, axis=1)
            per_task.append(
                {
                    "item": item,
                    "x": center[0],
                    "y": center[1],
                    "hdf5": len(demos),
                    "lerobot": task["episodes"],
                    "paired": len(xy),
                    "paired_frames": task["frames"],
                    "max_dist_m": np.max(distance),
                }
            )
    print("source", len(points), len(groups["paired"]), flush=True)
    layout = []
    metadata = {}
    for t in read_tasks(args.plus, SUITE):
        fname = Path(t.bddl).stem
        (name,) = [k for k in tasks if fname.startswith(k + "_")]
        target = tasks[name]
        data = init_state_for(args.plus, SUITE, t.bddl, t.task_id)
        group = t.track
        if group == "Objects Layout":
            group = "layout_add" if "_add_" in fname else "layout_level"
            if region(Path(t.bddl))[0] != target:
                raise ValueError("Changed order for target")
        p = add(name, group, str(t.task_id), data, paired=0)
        if group.startswith("layout_"):
            uid = f"{SUITE}-{t.task_id:04d}"
            metadata[uid] = {"bddl": Path(t.bddl).name, "prompt": t.instruction, "state": data.tolist()}
            xy = all_positions(data)
            center = rects[name].mean(axis=0)
            other = np.linalg.norm(xy[1:] - center, axis=1).min()
            layout.append(
                {
                    "order": len(layout),
                    "split": "primary",
                    "uid": uid,
                    "task_id": t.task_id,
                    "suite": SUITE,
                    "task": name,
                    "track": "layout",
                    "subtype": group,
                    "level": 0 if group == "layout_add" else int(re.search(r"_level(\d+)", fname)[1]),
                    "noise": 0,
                    "view": NOMINAL,
                    "target_x": p["x"],
                    "target_y": p["y"],
                    "region_x": center[0],
                    "region_y": center[1],
                    "distance_m": p["distance_m"],
                    "nearest_other_m": other,
                    "canonical": name.replace("_", " "),
                }
            )
    if len(layout) != 403 or len(points) != 3018:
        raise ValueError("Incomplete population")
    counts = Counter(r["task"] for r in layout)
    for r in layout:
        r.update(sample=counts[r["task"]], population=counts[r["task"]])
    tables = summarize(groups)
    write_csv(args.docs / "object_support.csv", tables)
    write_csv(args.docs / "object_regions.csv", rounded(per_task))
    write_csv(args.root / "object_positions.csv", rounded(points))
    write_csv(args.docs / "layout.csv", rounded(layout))
    (args.root / "layout_catalog.json").write_text(json.dumps(metadata, sort_keys=True))
    for r in tables:
        print(r)


if __name__ == "__main__":
    main()
