"""Distances from selected policy states to recorded same-task paired demonstrations, in meters."""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import os
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import NOMINAL, SEED, read, write_csv
from ecsd.eval.privileged.movement import kinematics
from ecsd.eval.privileged.rollout import raw_file
from ecsd.eval.privileged.run import directory
from ecsd.eval.privileged.setup import open_scene
from ecsd.eval.privileged.stats import load_csv, rounded


def nearest(query, library, exclude=None):
    """Minimize a maximum of Euclidean distances at a *single* reference time."""
    from scipy.spatial.distance import cdist

    if query.shape[1] != library.shape[1] or query.shape[1] < 4 or (query.shape[1] - 4) % 3:
        raise ValueError("Wrong geometry")
    values = []
    for start in range(0, len(query), 64):
        q = query[start : start + 64]
        aperture = cdist(q[:, 3:4], library[:, 3:4])
        hand = np.maximum(aperture, cdist(q[:, :3], library[:, :3]))
        absolute = hand.copy()
        relative = aperture.copy()
        for i in range(4, query.shape[1], 3):
            a, b = q[:, i : i + 3], library[:, i : i + 3]
            np.maximum(absolute, cdist(a, b), out=absolute)
            np.maximum(relative, cdist(a - q[:, :3], b - library[:, :3]), out=relative)
        if exclude is not None:
            probe_id, reference_id = exclude
            mask = probe_id[start : start + len(q), None] == reference_id
            hand[mask] = absolute[mask] = relative[mask] = np.inf
        scores = np.column_stack([d.min(axis=1) for d in (hand, absolute, relative)])
        if not np.isfinite(scores).all():
            raise ValueError("No eligible reference")
        values.append(scores)
    return np.concatenate(values)


def check_joints(model, sample):
    world = ET.fromstring(sample.attrs["model_file"]).find("worldbody")
    joints = [j.attrib["name"] for j in world.iter() if j.tag in ("joint", "freejoint")]
    if joints != [model.joint(i).name for i in range(model.njnt)]:
        raise ValueError("Simulator and recorded joint orders differ")
    if sample["states"].shape[1] != 1 + model.nq + model.nv:
        raise ValueError("Unexpected recorded state size")


def paired(tasks, source):
    omitted = {k.partition(":")[0] for k in tasks["unmatched_demos"]}
    demos = sorted(set(source) - omitted)
    if not omitted <= set(source) or len(demos) != tasks["episodes_kept"]:
        raise ValueError("Incomplete demo list")
    return demos


def geometry(env, targets):
    model = env.sim.model._model
    pose = kinematics(env)
    xyz = []
    for name in targets:
        joint = model.joint(name + "_joint0")
        if int(joint.type[0]) != 0:
            raise ValueError("Expected a world-frame free joint")
        xyz.append(1 + int(joint.qposadr[0]))

    def features(states):
        if states.ndim != 2 or states.shape[1] != 1 + model.nq + model.nv:
            raise ValueError("Incompatible state layout")
        aperture = np.abs(states[:, 8] - states[:, 9])
        return np.column_stack([pose(states), aperture, *(states[:, i : i + 3] for i in xyz)])

    return features


def distances(args, scene, task, suite, entries, index):
    import h5py

    spec = args.data / "pairs_v2" / (suite + "_pairs_v2") / "manifest.json"
    (record,) = [r for r in json.loads(spec.read_text())["tasks"].values() if Path(r["hdf5"]).stem == task + "_demo"]
    folder = args.data / "hdf5" / (suite + "_no_noops")
    targets = sorted({atom[1] for atom in scene.env.parsed_problem["goal_state"] if atom[0] in ("in", "on")})
    model = scene.sim.model._model
    free = {model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] == 0}
    if any(t + "_joint0" not in free for t in targets):
        targets = []
    if not targets and args.branches:
        raise ValueError("No placement target")
    features = geometry(scene, targets)
    ref = []
    with h5py.File(folder / Path(record["hdf5"]).name, "r") as f:
        source = f["data"]
        for demo in paired(record, source):
            check_joints(scene.sim.model._model, source[demo])
            ref.append(features(source[demo]["states"][()]))
    library = np.vstack(ref)
    if len(library) != record["frames"]:
        raise ValueError("Unexpected number of reference frames")
    reference_id = np.repeat(np.arange(len(ref)), [len(r) for r in ref])
    # Every fifth pre-action state of a demonstration is compared with all frames of *other* demos.
    probes = np.vstack([r[::5] for r in ref])
    probe_id = np.repeat(np.arange(len(ref)), [len(r[::5]) for r in ref])
    scale = nearest(probes, library, exclude=(probe_id, reference_id))
    meta = {"suite": suite, "task": task, "targets": "|".join(targets), "demos": len(ref), "frames": len(library)}
    measures = ("hand", "absolute", "relative") if targets else ("hand",)
    baseline = []
    for name, distances in zip(measures, scale.T[: len(measures)], strict=True):
        baseline.append(
            {
                **meta,
                "measurement": name,
                "probes": len(probes),
                "median_m": np.median(distances),
                "p90_m": np.quantile(distances, 0.90),
                "p95_m": np.quantile(distances, 0.95),
                "p99_m": np.quantile(distances, 0.99),
                "max_m": distances.max(),
            }
        )
    model_name, view = args.arm.split("_", 1)
    folder = directory(args.root, "e1", args.split, SEED, model_name, view)
    results = []
    for uid, cuts in sorted(entries.items()):
        with np.load(raw_file(folder, index[uid], None)) as z:
            steps = [0, *cuts] if args.branches else np.arange(len(z["step"]))
            states = features(z["state"][steps])
            error = np.linalg.norm(states[:, :3] - z["robot"][steps, :3], axis=1)
            if error.max() > 0.01:
                raise ValueError(("Recorded sensor and forward kinematics differ", uid, error))
            if not args.branches:
                contact = np.maximum.accumulate(z["contacts"] != 0)[z["step"]]
                success = int(z["success"])
        distances = nearest(states, library)
        for step, d, e in zip(steps, distances, error, strict=True):
            out = {"uid": uid, "branch": step, "hand_clock_error_m": e}
            if not args.branches:
                out.update(arm=args.arm, contact=int(contact[step]), success=success)
                for name in ("absolute", "relative"):
                    out.update({name + "_m": None, name + "_percentile": None})
            for i, name in enumerate(measures):
                out[name + "_m"] = d[i]
                out[name + "_percentile"] = 100 * np.mean(scale[:, i] <= d[i])
            results.append(out)
    return baseline, results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--docs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--branches", type=Path, help="Only these FM30 branch states, or all replans if omitted")
    p.add_argument("--arm", default="fm30_p")
    p.add_argument("--split", default="primary")
    p.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    args = p.parse_args()
    tasks = defaultdict(lambda: defaultdict(list))
    index = {r["uid"]: r for r in read(args.docs / "manifest.csv") if r["split"] == args.split}
    if args.branches:
        if args.arm != "fm30_p":
            p.error("Branch positions refer to the original FM30 perturbed run")
        for r in load_csv(args.branches):
            tasks[r["suite"], r["task"]][r["uid"]].append(int(r["branch"]))
    else:
        for r in index.values():
            tasks[r["suite"], r["task"]][r["uid"]] = []
    baseline, results = [], []
    for (suite, name), entries in sorted(tasks.items()):
        path = args.plus / "libero/libero/bddl_files" / suite / (name + f"_view_{NOMINAL}_initstate_0.bddl")
        with contextlib.redirect_stdout(io.StringIO()):
            scene = open_scene(path, SEED, suite)
            scene.reset()
        try:
            rows, states = distances(args, scene, name, suite, entries, index)
            baseline.extend(rows)
            results.extend(states)
            print(suite, name, len(states), len(results), flush=True)
        finally:
            scene.close()
            del scene
            gc.collect()
    stem = "support" if args.branches else args.split + "_" + args.arm
    write_csv(args.out / (stem + "_reference.csv"), rounded(baseline))
    write_csv(args.out / (stem + "_states.csv"), rounded(results))


if __name__ == "__main__":
    main()
