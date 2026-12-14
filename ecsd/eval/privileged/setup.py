"""Materialise *evaluation* task metadata and native camera calibration, without querying any policy."""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import io
import json
import os
import random
import time
from pathlib import Path

import numpy as np

from ecsd.eval import libero_env
from ecsd.eval.libero_plus import init_state_for, read_tasks
from ecsd.eval.privileged.manifest import NOMINAL, SEED, TRACKS, read, seed_for


def digest(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def camera(env) -> dict:
    model, data = env.sim.model, env.sim.data._data
    ix = model.camera_name2id("agentview")
    if model.cam_bodyid[ix] != 0:
        raise ValueError("Expected a world-fixed agentview")
    return {
        "xpos": data.cam_xpos[ix].tolist(),
        "xmat": data.cam_xmat[ix].tolist(),
        "fovy": float(model.cam_fovy[ix]),
        "quat": model.cam_quat[ix].tolist(),
        "resolution": libero_env.ENV_RESOLUTION,
    }


def open_scene(file: Path, seed: int, suite: str):
    random.seed(seed)
    np.random.seed(seed)
    return libero_env.make_env(file, seed=seed, horizon=libero_env.max_steps_for(suite) + libero_env.NUM_STEPS_WAIT)


def catalog(root: Path, manifest: Path, plus: Path) -> None:
    """Use the original registry; cache only scalar metadata and the single official initial state."""
    rows = read(manifest)
    catalog_by_uid = {}
    init = {}
    for suite in sorted({r["suite"] for r in rows}):
        tasks = read_tasks(plus, suite)
        for r in rows:
            if r["suite"] != suite:
                continue
            t = tasks[r["task_id"] - 1]
            key = suite + "/" + r["task"]
            expected = r["task"] + "_view_" + r["view"] + "_initstate_0"
            if r["noise"]:
                expected += "_noise_" + str(r["noise"])
            if t.task_id != r["task_id"] or TRACKS[t.track] != r["track"] or Path(t.bddl).stem != expected:
                raise ValueError((r, t))
            state = init_state_for(plus, suite, t.bddl, t.task_id)
            if key in init and not np.array_equal(state, init[key]):
                raise ValueError("Registry states differ for one task")
            init[key] = state
            catalog_by_uid[r["uid"]] = {
                "bddl": Path(t.bddl).name,
                "prompt": t.instruction,
                "state": state.tolist(),
                "state_hash": digest(state),
            }
        print("registry", suite, len(catalog_by_uid), len(init), flush=True)
    if len(init) != 40 or len(catalog_by_uid) != len(rows):
        raise ValueError("Incomplete task registry")
    with (root / "catalog.json").open("w") as out:
        json.dump(catalog_by_uid, out, sort_keys=True)


def nominal(root: Path, manifest: Path, plus: Path, rank: int, parts: int) -> None:
    """The nominal environment is used ONLY to read fixed camera parameters and validate renders."""
    from ecsd.eval.actors import Actor

    rows = read(manifest)
    meta = json.loads((root / "catalog.json").read_text())
    selected = {}
    for r in rows:
        if r["track"] == "camera":
            selected.setdefault(r["suite"] + "/" + r["task"], r)
    start = time.monotonic()
    for i, (key, r) in enumerate(sorted(selected.items())):
        if i % parts != rank:
            continue
        path = root / "calibration" / (key + ".json")
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            continue
        seed = seed_for(SEED, r["uid"], "env")
        t = meta[r["uid"]]
        name = r["task"] + f"_view_{NOMINAL}_initstate_0.bddl"
        bddl = plus / "libero/libero/bddl_files" / r["suite"] / name
        with contextlib.redirect_stdout(io.StringIO()):
            scene = open_scene(bddl, seed, r["suite"])
        try:
            actor = Actor(scene, t["prompt"], libero_env.max_steps_for(r["suite"]), np.array(t["state"]), seed)
            with contextlib.redirect_stdout(io.StringIO()):
                actor.start()
            info = camera(scene)
            info.update(
                uid=r["uid"],
                cam_hash=digest(actor.observation["agentview_image"]),
                wrist_hash=digest(actor.observation["robot0_eye_in_hand_image"]),
                state_hash=digest(scene.get_sim_state()),
            )
            path.write_text(json.dumps(info, indent=2))
            print(i, key, info["xpos"], info["fovy"], round(time.monotonic() - start, 1), flush=True)
        finally:
            scene.close()
            del scene
            gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("registry", "camera"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    opts = parser.parse_args()
    libero_env.check_stack()
    if opts.mode == "registry":
        catalog(opts.root, opts.manifest, opts.plus.resolve())
    else:
        nominal(opts.root, opts.manifest, opts.plus.resolve(), opts.rank, opts.parts)


if __name__ == "__main__":
    main()
