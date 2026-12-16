"""Passive task progress measurements and verified replay for previously completed episodes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from aefd.eval import libero_env
from aefd.eval.privileged.manifest import SEED, read, write_csv
from aefd.eval.privileged.observe import episode, state_keys
from aefd.eval.privileged.rollout import contact, finger_ids, issue, raw_file, verify
from aefd.eval.privileged.run import directory
from aefd.eval.privileged.stats import load_csv


class Progress:
    """Sample the benchmark's goal atoms, actual contacts and body positions at action boundaries."""

    def __init__(self, env, suite):
        self.env = env
        world = env.env
        self.goals = world.parsed_problem["goal_state"]
        targets = sorted({atom[1] for atom in self.goals if atom[0] in ("in", "on")})
        if not targets:
            raise ValueError("This measurement needs at least one placement goal")
        self.target_count = len(targets)
        # Only count alternative placements for interchangeable items in the two pick-and-place suites.
        others = set()
        if suite == "libero_object":
            others = set(world.objects_dict) - {"basket_1"}
        if suite == "libero_spatial":
            others = {k for k in world.objects_dict if k.startswith("akita_black_bowl_")}
        self.names = targets + sorted(others.difference(targets))
        self.alternatives = []
        if others:
            if len(self.goals) != 1 or targets[0] not in others:
                raise ValueError("Not a single placement task")
            op, _, region = self.goals[0]
            self.alternatives = [[op, name, region] for name in self.names[1:]]
        self.body = [world.obj_body_id[n] for n in self.names]
        self.indices = {
            env.sim.model.geom_name2id(g): i
            for i, name in enumerate(self.names)
            for g in world.get_object(name).contact_geoms
        }
        self.fingers = finger_ids(env)
        self.records = []
        self.capture(None)

    def capture(self, done):
        data = self.env.sim.data._data
        touches = np.zeros(len(self.names), dtype=np.uint8)
        for c in data.contact:
            a, b = int(c.geom1), int(c.geom2)
            if a in self.fingers and b in self.indices:
                touches[self.indices[b]] |= self.fingers[a]
            if b in self.fingers and a in self.indices:
                touches[self.indices[a]] |= self.fingers[b]
        test = self.env.env._eval_predicate
        goals = [bool(test(atom)) for atom in self.goals]
        if done is not None and bool(done) != all(goals):
            raise RuntimeError("Goal monitor and native success disagree")
        other = [bool(test(atom)) for atom in self.alternatives]
        self.records.append((touches, data.xpos[self.body, 2].copy(), goals, other))

    def arrays(self):
        touches, height, goals, other = map(np.stack, zip(*self.records, strict=True))
        return {
            "items": np.array(self.names),
            "target_count": self.target_count,
            "finger_item": touches,
            "height": height,
            "atoms": goals,
            "alternatives": other.astype(bool),
        }


def markers(data, step):
    """Accumulate through a specified physical step. A 3 cm rise is a proxy, even without contact."""
    until = slice(step + 1)
    targets = int(data["target_count"])
    names = data["items"]
    touch = data["finger_item"][until]
    lifted = (data["height"][until] - data["height"][0]) >= 0.03
    goals = data["atoms"][until]
    alternatives = data["alternatives"][until]
    if len(touch) != step + 1 or goals.shape[0] != len(touch):
        raise ValueError("Incomplete trace")

    def first_target(event):
        indices = np.flatnonzero(event[:, :targets].any(axis=1))
        return int(indices[0]) if len(indices) else None

    def first_name(event, offset=0):
        when = np.flatnonzero(event.any(axis=1))
        if not len(when):
            return "none"
        chosen = np.flatnonzero(event[when[0]])
        return str(names[offset + chosen[0]]) if len(chosen) == 1 else "tie"

    return {
        "step": step,
        "target": "|".join(names[:targets]),
        "contact_step": first_target(touch),
        "bilateral_step": first_target(touch == 3),
        "rise_step": first_target(lifted),
        "targets_raised": int(lifted[:, :targets].any(axis=0).sum()),
        "first_contact": first_name(touch),
        "first_rise": first_name(lifted),
        "alternative_placed": first_name(alternatives, targets) if alternatives.shape[1] else "",
        "atoms": goals.shape[1],
        "atoms_at_reset": int(goals[0].sum()),
        "atoms_now": int(goals[-1].sum()),
        "peak_atoms": int(goals.sum(axis=1).max()),
        "new_atoms_ever": int((goals.any(axis=0) & ~goals[0]).sum()),
        "goal_met": int(goals[-1].all()),
    }


def replay(root, plus, meta, row, seed, source, dest=None, *, query_rgb=False):
    with np.load(raw_file(source, row, None)) as z:
        original = dict(z)
    with episode(root, plus, row, meta, seed, query_rgb=query_rgb) as pair:
        actor = pair.actor
        monitor = Progress(actor.env, row["suite"]) if dest is not None else None
        fingers = finger_ids(actor.env)
        measured, contacts = [libero_env.robot_state(actor.observation)], [contact(actor.env, fingers)]
        for j, actions in enumerate(original["actions"]):
            _, _, info = pair.views()
            verify(info, original, j, row["uid"])
            issue(actor, actions, fingers, measured, contacts, monitor)
        for key, trace in (
            ("terminal", state_keys(actor.env)),
            ("measured", measured),
            ("contacts", contacts),
            ("success", actor.done),
            ("end_state", actor.env.get_sim_state()),
        ):
            if not np.array_equal(trace, original[key]):
                raise ValueError(("Passive observation changed the trajectory", key, row["uid"]))
        if monitor is None:
            return len(original["actions"])
        trace = monitor.arrays()
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **trace)
    temporary.replace(dest)
    return len(original["actions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    parser.add_argument("--branches", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=["fm30_p", "fm30_c"])
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root, seed = args.root, SEED
    index = {r["uid"]: r for r in read(args.docs / "manifest.csv") if r["split"] == "primary"}
    meta = json.loads((root / "catalog.json").read_text())
    selected = load_csv(args.branches)
    rows = []
    for i, uid in enumerate(dict.fromkeys(x["uid"] for x in selected)):
        if not args.out and i % args.parts != args.rank:
            continue
        row = index[uid]
        for arm in args.arms:
            name, view = arm.split("_", 1)
            source = directory(root, "e1", "primary", seed, name, view)
            target = root / "progress" / arm / (uid + ".npz")
            if not args.out and not target.exists():
                replay(root, args.plus, meta, row, seed, source, target)
                print("verified", arm, uid, flush=True)
            if args.out:
                with np.load(target) as z:
                    data = dict(z)
                end = len(data["atoms"]) - 1
                cuts = {"end": end}
                if arm == "fm30_p":
                    cuts.update({x["branch"]: 5 * int(x["branch"]) for x in selected if x["uid"] == uid})
                for j, step in cuts.items():
                    rows.append({"uid": uid, "arm": arm, "branch": j, **markers(data, step)})
    if args.out:
        write_csv(args.out, rows)


if __name__ == "__main__":
    main()
