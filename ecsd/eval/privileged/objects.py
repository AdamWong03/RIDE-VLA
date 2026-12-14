"""Hold a LIBERO-Object scene fixed and ask for each of its six physically present items."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import NOMINAL, read, seed_for, write_csv
from ecsd.eval.privileged.observe import episode, state_keys
from ecsd.eval.privileged.rollout import finger_ids, query, raw_file, result_file
from ecsd.eval.privileged.run import directory
from ecsd.eval.privileged.setup import digest
from ecsd.eval.privileged.stats import load_csv

SUITE = "libero_object"
REGION = "basket_1_contain_region"


def candidates(checkout, task):
    name = checkout / "libero/libero/bddl_files" / SUITE / (task + ".bddl")
    rows = re.findall(r"\(On (\w+)_1 floor_(?:target|other)_object_region", name.read_text())
    if len(set(rows)) != 6 or len(rows) != 6 or task != f"pick_up_the_{rows[0]}_and_place_it_in_the_basket":
        raise ValueError((task, rows))
    return rows


def make_manifest(docs, root, plus, plain):
    catalog = json.loads((root / "catalog.json").read_text())
    sources = {}
    for r in read(docs / "manifest.csv"):
        if r["suite"] == SUITE:
            sources.setdefault(r["task"], r["uid"])
    inventory = {}
    prompts = {}
    for task, uid in sorted(sources.items()):
        group = candidates(plus, task)
        if group != candidates(plain, task):
            raise ValueError(f"Different inventory in {task}")
        inventory[task] = group
        prompts[group[0]] = catalog[uid]["prompt"].partition(" view ")[0]
    if (
        len({frozenset(g) for g in inventory.values()}) != 10
        or len(prompts) != 10
        or Counter(name for g in inventory.values() for name in g) != Counter(dict.fromkeys(prompts, 6))
    ):
        raise ValueError("Expected a balanced set of six candidates in each of ten scenes")
    rows = []
    for i, (task, names) in enumerate(inventory.items(), 1):
        scene = f"scene-{i:02d}"
        for j, goal in enumerate(names):
            rows.append(
                {
                    "uid": f"{scene}-{j}",
                    "scene": scene,
                    "suite": SUITE,
                    "task": task,
                    "task_id": len(rows) + 1,
                    "source": sources[task],
                    "default": names[0],
                    "requested": goal,
                    "items": "|".join(names),
                    "prompt": prompts[goal],
                }
            )
    write_csv(docs / "objects.csv", rows)


def rows_for(docs, *, swapped=False, relocate=None):
    rows = [dict(r, task_id=int(r["task_id"]), noise=0, track="objects") for r in load_csv(docs / "objects.csv")]
    if relocate is not None:
        if swapped or relocate not in (0, 1):
            raise ValueError("Only relocate one of the two non-requested items")
        return [dict(r, relocate=relocate) for r in rows if r["requested"] not in r["items"].split("|")[:2]]
    if swapped:
        return [dict(r, swapped=True) for r in rows if r["requested"] in r["items"].split("|")[:2]]
    return rows


def exchange(state):
    """Exchange only the two items' xy positions. Verify free-joint addresses on the live model below."""
    a = np.array(state, dtype=np.float64)
    if a.shape != (110,) or np.any(a[59:] != 0):
        raise ValueError("Expected the stationary seven-object LIBERO state")
    a[[10, 11, 24, 25]] = a[[24, 25, 10, 11]]
    return a


PARK = (0.22, -0.10)


def relocate_item(state, slot):
    """Leave the requested item untouched and place one distractor at the same empty point."""
    if slot not in (0, 1):
        raise ValueError(slot)
    a = np.array(state, dtype=np.float64)
    if a.shape != (110,) or np.any(a[59:] != 0):
        raise ValueError("Expected the stationary seven-object LIBERO state")
    centers = a[10:59].reshape(-1, 7)[:, :2]
    if np.min(np.linalg.norm(centers - PARK, axis=1)) < 0.14:
        raise ValueError("Insufficient clearance")
    centers[[0, 2][slot]] = PARK
    return a


def check_locations(env, names, state, xyz):
    indices = []
    for name in names[:2]:
        (joint,) = env.env.get_object(name + "_1").joints
        lo, hi = env.sim.model.get_joint_qpos_addr(joint)
        if hi - lo != 7:
            raise ValueError("Expected a free joint")
        indices.append(1 + lo)
    expected = np.array([state[i : i + 2] for i in indices])
    if indices != [10, 24] or np.max(np.abs(xyz[:2, :2] - expected)) > 0.01:
        raise ValueError(("Unexpected settled item coordinates", indices, expected, xyz[:2, :2]))


def first_event(active, names):
    indices = np.flatnonzero(active.any(axis=1))
    if not len(indices):
        return "none", None
    step = int(indices[0])
    items = np.flatnonzero(active[step])
    return names[items[0]] if len(items) == 1 else "tie", step


def classify(names, contact, xyz, inside):
    out = {}
    for event, active in (
        ("contact", contact != 0),
        ("bilateral", contact == 3),
        ("lift", xyz[:, :, 2] - xyz[0, :, 2] >= 0.03),
        ("deposit", inside),
    ):
        out[event], out[event + "_step"] = first_event(active, names)
    return out


def monitor(env, names):
    world = env.env
    state = world.parsed_problem["goal_state"]
    objects = [name + "_1" for name in names]
    if state != [["in", objects[0], REGION]] or set(world.obj_body_id) != {*objects, "basket_1"}:
        raise ValueError((state, objects))
    indices = [world.obj_body_id[name] for name in objects]
    fingers = finger_ids(env)
    model, data = env.sim.model, env.sim.data._data
    ids = {model.geom_name2id(g): i for i, name in enumerate(objects) for g in world.get_object(name).contact_geoms}

    def measure():
        touch = np.zeros(len(names), np.uint8)
        for c in data.contact:
            a, b = int(c.geom1), int(c.geom2)
            if a in fingers and b in ids:
                touch[ids[b]] |= fingers[a]
            if b in fingers and a in ids:
                touch[ids[a]] |= fingers[b]
        inside = np.array([world._eval_predicate(["in", name, REGION]) for name in objects], dtype=bool)
        return touch, data.xpos[indices].copy(), inside

    return measure


def trial(*, root, plus, meta, row, seed, model, sock, query_rgb=False):
    start = time.monotonic()
    # All requests use the same episode key. Only the instruction varies within a scene.
    scene = row["scene"]
    names = row["items"].split("|")
    nominal = {
        **meta[row["source"]],
        "bddl": row["task"] + f"_view_{NOMINAL}_initstate_0.bddl",
        "prompt": row["prompt"],
    }
    if row.get("swapped"):
        nominal["state"] = exchange(nominal["state"])
    if "relocate" in row:
        nominal["state"] = relocate_item(nominal["state"], row["relocate"])
    with episode(root, plus, dict(row, uid=scene), {scene: nominal}, seed, query_rgb=query_rgb) as pair:
        actor = pair.actor
        measure = monitor(actor.env, names)
        initial = state_keys(actor.env)
        pixels = actor.query()[0]
        observations = [measure()]
        check_locations(actor.env, names, nominal["state"], observations[0][1])
        if observations[0][-1].any() or initial != state_keys(actor.env):
            raise ValueError("Nonempty basket or side effect at reset")
        seeds = []
        commands = []
        states = []
        while not actor.finished:
            images, robot, prompt = actor.query()
            key = seed_for(seed, scene, "action", actor.steps // 5)
            states.append(actor.env.get_sim_state().copy())
            _, actions = query(sock, images, robot, prompt, key)
            commands.append(actions)
            seeds.append(key)
            for action in actions[:5]:
                actor.observation, _, native_done, _ = actor.env.step(action.tolist())
                actor.steps += 1
                observations.append(measure())
                hits = observations[-1][-1]
                if bool(hits[0]) != bool(native_done):
                    raise RuntimeError("Native success was not reproduced")
                actor.done = bool(hits.any())
                if actor.finished:
                    break
        touch, xyz, inside = map(np.stack, zip(*observations, strict=True))
        events = classify(names, touch, xyz, inside)
        out = {
            **row,
            "model": model,
            "seed": seed,
            "env_seed": actor.seed,
            "steps": actor.steps,
            "success": events["deposit"] == row["requested"],
            "initial": list(initial),
            "pixels": digest(pixels),
            **events,
        }
        trace = {
            "contacts": touch,
            "xyz": xyz,
            "inside": inside,
            "actions": np.stack(commands),
            "action_seed": np.asarray(seeds),
            "state": np.stack(states),
            "terminal": actor.env.get_sim_state().copy(),
        }
    out["seconds"] = round(time.monotonic() - start, 3)
    return out, trace


def summarize(root, docs, models, seeds, outfile, *, swapped=False):
    records = []
    seen = {}
    for seed in seeds:
        for model in models:
            path = directory(root, "swap" if swapped else "objects", "primary", seed, model, "p")
            groups = defaultdict(list)
            for row in rows_for(docs, swapped=swapped):
                out = json.loads(result_file(path, row, None).read_text())
                scene = row["scene"]
                if any(out[k] != v for k, v in row.items()) or out["model"] != model or out["seed"] != seed:
                    raise ValueError("Wrong object experiment")
                identity = (out["initial"], out["pixels"], out["env_seed"])
                if seen.setdefault((seed, scene), identity) != identity:
                    raise ValueError("Unmatched initial state or image")
                with np.load(raw_file(path, row, None)) as z:
                    keys = [seed_for(seed, scene, "action", j) for j in range((out["steps"] + 4) // 5)]
                    if not np.array_equal(z["action_seed"], keys):
                        raise ValueError("Noise mismatch")
                    events = classify(row["items"].split("|"), z["contacts"], z["xyz"], z["inside"])
                    if any(out[k] != v for k, v in events.items()):
                        raise ValueError("Event mismatch")
                    cmd = z["actions"][0, :5].copy()
                groups[scene].append((row, events, cmd))
            for sample in groups.values():
                if len(sample) != (2 if swapped else 6):
                    raise ValueError("Unbalanced scene")
                reference = next(cmd for row, _, cmd in sample if row["requested"] == row["default"])
                for row, events, cmd in sample:
                    records.append(
                        {
                            "uid": row["uid"],
                            "scene": row["scene"],
                            "seed": seed,
                            "model": model,
                            "default": row["default"],
                            "requested": row["requested"],
                            **events,
                            "first_motion_rms": round(float(np.mean((cmd[:, :6] - reference[:, :6]) ** 2) ** 0.5), 7),
                            "first_sign_flips": int(np.count_nonzero((cmd[:, 6] > 0) != (reference[:, 6] > 0))),
                        }
                    )
    write_csv(outfile, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plus", type=Path)
    parser.add_argument("--plain", type=Path)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--swapped", action="store_true")
    args = parser.parse_args()
    if args.out:
        summarize(args.root, args.docs, args.models, args.seeds, args.out, swapped=args.swapped)
    else:
        make_manifest(args.docs, args.root, args.plus, args.plain)


if __name__ == "__main__":
    main()
