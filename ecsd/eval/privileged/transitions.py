"""Determine which stored command best explains a transition from the recorded physical state."""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import os
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import NOMINAL, SEED, write_csv
from ecsd.eval.privileged.observe import state_keys
from ecsd.eval.privileged.occupancy import check_joints
from ecsd.eval.privileged.setup import open_scene
from ecsd.eval.privileged.stats import load_csv


def informative(actions):
    """Choose on command differences alone, away from a gripper switch."""
    differences = np.linalg.norm(np.diff(actions[:, :6], axis=0), axis=1)
    changes = np.diff(actions[:, 6]) != 0
    score = np.minimum(differences[:-1], differences[1:])
    score[changes[1:] | changes[:-1]] = 0
    if score.max() <= 0:
        raise ValueError("No distinguishable neighbor")
    t = int(score.argmax()) + 1
    return t, score[t - 1]


def control(file, suite, sample, t):
    states = sample["states"][t : t + 2]
    reference = None
    errors = {}
    for shift in (-1, 0, 1):
        # Start from the same cold controller, object poses and velocity in each trial.
        with contextlib.redirect_stdout(io.StringIO()):
            scene = open_scene(file, SEED, suite)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                scene.reset()
                scene.set_init_state(states[0])
            robot = scene.env.robots[0]
            controller = robot.controller
            controller.update(force=True)
            controller.reset_goal()
            model = scene.sim.model._model
            check_joints(model, sample)
            if not np.allclose(scene.get_sim_state(), states[0], rtol=0, atol=1e-9):
                raise ValueError("Failed to restore physical coordinates")
            current = state_keys(scene)
            if reference is not None and current != reference:
                raise ValueError(("Unmatched controller reset", file, t))
            reference = current
            scene.step(sample["actions"][t + shift].tolist())
            result = scene.get_sim_state()
            if not np.isclose(result[0], states[1, 0]):
                raise ValueError("Unequal control periods")
            errors[shift] = [np.linalg.norm((result - states[1])[start : start + 7]) for start in (1, 1 + model.nq)]
        finally:
            scene.close()
            del scene
            gc.collect()
    out = {"step": t}
    for i, label in enumerate(("qpos", "qvel")):
        out[label + "_best"] = min(errors, key=lambda k: errors[k][i])
        for k, v in errors.items():
            out[f"{label}_{k}"] = f"{v[i]:.9g}"
    return out


def main():
    import h5py

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--clock", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    items = load_csv(args.clock)[args.rank :: args.parts]
    results = []
    for r in items:
        suite, task, demo = (r[key] for key in ("suite", "task", "demo"))
        spec = args.data / "pairs_v2" / (suite + "_pairs_v2") / "manifest.json"
        record = json.loads(spec.read_text())["tasks"][task]
        source = args.data / "hdf5" / (suite + "_no_noops") / Path(record["hdf5"]).name
        name = source.stem.removesuffix("_demo")
        file = args.plus / "libero/libero/bddl_files" / suite / (name + f"_view_{NOMINAL}_initstate_0.bddl")
        with h5py.File(source, "r") as h:
            sample = h["data"][demo]
            t, score = informative(sample["actions"][()])
            values = control(file, suite, sample, t)
        results.append({"suite": suite, "task": task, "demo": demo, "change": round(score, 6), **values})
        print(len(results), suite, task, values, flush=True)
    write_csv(args.out, results)


if __name__ == "__main__":
    main()
