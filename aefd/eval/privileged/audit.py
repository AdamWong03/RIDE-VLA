"""Fail closed on unequal repeats, mismatched inputs or inconsistent recorded actions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from aefd.eval.libero_env import max_steps_for
from aefd.eval.privileged.manifest import SEED, read, seed_for
from aefd.eval.privileged.rollout import raw_file, result_file
from aefd.eval.privileged.run import PILOT, directory
from aefd.eval.privileged.setup import digest


def validate(row, outcome, trace):
    uid = row["uid"]
    steps = outcome["steps"]
    budget = max_steps_for(row["suite"])
    start = outcome["branch"] or 0
    seed = outcome["seed"]
    js = range(start, (steps + 4) // 5)
    if not (
        uid == outcome["uid"]
        and 5 * start < steps <= budget == outcome["budget"]
        and (outcome["success"] or steps == budget)
        and outcome["replans"] == len(js)
    ):
        raise ValueError(f"Inconsistent outcome for {uid}")
    keys = {
        "step": np.arange(start * 5, steps, 5),
        "action_seed": [seed_for(seed, uid, "action", j) for j in js],
        "sensor_seed": [seed_for(seed, uid, "sensor", j) for j in js],
        "used_seed": [seed_for(seed + int(outcome["view"].startswith("redraw")), uid, "action", j) for j in js],
        "success": outcome["success"],
        "robot": trace["measured"][start * 5 : steps : 5],
    }
    for k, x in keys.items():
        if not np.array_equal(x, trace[k]):
            raise ValueError((uid, k))
    if (
        trace["actions"].shape != (len(js), 10, 7)
        or trace["normalized"].shape != (len(js), 10, 7)
        or len(trace["contacts"]) != steps + 1
        or len(trace["measured"]) != steps + 1
        or not np.isfinite(trace["actions"]).all()
        or not np.isfinite(trace["state"]).all()
        or not np.allclose(np.diff(trace["time"]), 0.25)
        or np.any(trace["camera_time"] > trace["time"])
    ):
        raise ValueError(f"Inconsistent trajectory for {uid}")
    if outcome["branch"] is not None:
        for field, view in (("perturbed", "p"), ("clean", "c")):
            if digest(trace["branch_" + view]) != trace[field][0]:
                raise ValueError(f"{uid} {field} RGB differs")


def compare(a: dict, b: dict):
    if set(a) != set(b):
        raise ValueError("Different fields")
    return [k for k, v in a.items() if not np.array_equal(v, b[k])]


def pilot(root: Path, docs: Path, *, graph: bool = False):
    rows = read(docs / "manifest.csv")
    for i in PILOT:
        row = rows[i]
        outcomes = []
        traces = []
        for phase in ("pilot_a", "pilot_graph" if graph else "pilot_b"):
            dest = directory(root, phase, "primary", SEED, "fm30", "p")
            output = json.loads(result_file(dest, row, None).read_text())
            del output["seconds"]
            outcomes.append(output)
            with np.load(raw_file(dest, row, None)) as data:
                trace = dict(data)
            validate(row, output, trace)
            traces.append(trace)
        diff = compare(*traces)
        mismatched = [k for k in outcomes[0] if outcomes[0][k] != outcomes[1][k]]
        if diff or mismatched:
            raise ValueError((row["uid"], diff, mismatched))
        h = hashlib.sha256()
        for key in sorted(trace):
            h.update(key.encode() + trace[key].tobytes())
        print(row["uid"], len(trace["step"]), "replans identical", h.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    pilot(args.root, args.docs, graph=args.graph)


if __name__ == "__main__":
    main()
