"""Decode reach direction from archived joint positions in a separate kinematic model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import NOMINAL, SEED, seed_for, write_csv
from ecsd.eval.privileged.objects import PARK, classify, rows_for, summarize
from ecsd.eval.privileged.observe import episode
from ecsd.eval.privileged.rollout import raw_file, result_file
from ecsd.eval.privileged.run import directory
from ecsd.eval.privileged.stats import load_csv, rounded


def project(a, b, axis):
    """Positive means that request A lies on the side formerly occupied by A relative to request B."""
    return (a[..., :2] - b[..., :2]) @ axis / (axis @ axis)


def reach_orders(records):
    results = []
    for (model, seed, scene), pairs in records.items():
        old = pairs["objects"]
        moved = pairs["swap"]
        first_xy = old[0]["xy"]
        axis = first_xy[0] - first_xy[1]
        if not np.allclose(moved[0]["xy"][:2], first_xy[[1, 0]], atol=0.01):
            raise ValueError("Item exchange did not settle in the opposite locations")
        for case in (old, moved):
            if not np.array_equal(case[0]["xy"], case[1]["xy"]):
                raise ValueError("Unmatched start")
        n = min(len(sample["eef"]) for case in (old, moved) for sample in case.values())
        for j in range(min(n, 17)):
            normal, swapped = [project(x[0]["eef"][j], x[1]["eef"][j], axis) for x in (old, moved)]
            results.append(
                {
                    "model": model,
                    "seed": seed,
                    "scene": scene,
                    "step": 5 * j,
                    "normal": normal,
                    "swapped": swapped,
                    "fixed": (normal + swapped) / 2,
                    "reversed": (normal - swapped) / 2,
                }
            )
    return results


def kinematics(env):
    import mujoco

    model = env.sim.model._model
    data = mujoco.MjData(model)
    site = env.robots[0].eef_site_id

    def evaluate(states):
        xyz = []
        for s in states:
            # Arm and gripper are the first nine qpos coordinates after time. Held items have no
            # kinematic parent relationship with the hand. No policy step or controller update here.
            data.qpos[:9] = s[1:10]
            mujoco.mj_fwdPosition(model, data)
            xyz.append(data.site_xpos[site].copy())
        return np.array(xyz)

    point = evaluate([env.get_sim_state()])[0]
    if np.linalg.norm(point - env.sim.data.site_xpos[site]) > 0.002:
        raise ValueError("Kinematics and live hand position disagree")
    return evaluate


def positions(args, evaluate):
    index = {r["uid"]: r for r in rows_for(args.docs)}
    centers = {r["item"]: np.array([float(r["x"]), float(r["y"])]) for r in load_csv(args.docs / "object_regions.csv")}
    records = {}
    choices = []
    for phase in ("objects", "swap"):
        csv_path = args.root / (phase + "_choices.csv")
        summarize(args.root, args.docs, args.models, args.seeds, csv_path, swapped=phase == "swap")
        for r in load_csv(csv_path):
            scene, model, seed = r["scene"], r["model"], int(r["seed"])
            row = index[r["uid"]]
            dest = directory(args.root, phase, "primary", seed, model, "p")
            names = row["items"].split("|")
            requested = names.index(r["requested"])
            with np.load(raw_file(dest, row, None)) as z:
                states = z["state"]
                xy = z["xyz"][0, :, :2]
                region = centers[r["requested"]]
                dist = np.linalg.norm(xy - region, axis=1)
                prior = int(dist.argmin())
                if dist[prior] > 0.025 or (dist < 0.025).sum() != 1:
                    raise ValueError("No unique occupant at the usual location")
                if requested < 2:
                    group = records.setdefault((model, seed, scene), {}).setdefault(phase, {})
                    group[requested] = {"xy": xy, "eef": evaluate(states)}
                if (requested == prior) != (phase == "objects" and requested < 2):
                    raise ValueError("Unexpected naturally aligned target")
                choices.append(
                    {
                        **r,
                        "phase": phase,
                        "usual_occupant": names[prior],
                        "target_distance_m": dist[requested],
                        "steps": int(np.rint((z["terminal"][0] - states[0, 0]) / 0.05)),
                    }
                )
    return rounded(choices), rounded(reach_orders(records))


def vacancy(args, evaluate):
    """Use the identical set of physical scenes for the two distractor contrasts."""
    out = []
    centers = {r["item"]: np.array([float(r["x"]), float(r["y"])]) for r in load_csv(args.docs / "object_regions.csv")}
    for seed in args.seeds:
        matched = {}
        for model in args.models:
            for row in rows_for(args.docs, relocate=0):
                scene = row["scene"]
                names = row["items"].split("|")
                i = names.index(row["requested"])
                result = {"uid": row["uid"], "model": model, "seed": seed, "scene": scene, "requested": names[i]}
                hands = {}
                initial = None
                for phase in ("objects", "move0", "move1"):
                    folder = directory(args.root, phase, "primary", seed, model, "p")
                    rec = json.loads(result_file(folder, row, None).read_text())
                    if (
                        rec["uid"] != row["uid"]
                        or rec["model"] != model
                        or rec["seed"] != seed
                        or rec["prompt"] != row["prompt"]
                        or rec["env_seed"] != seed_for(seed, scene, "env")
                    ):
                        raise ValueError("Wrong distractor experiment")
                    key = scene, phase
                    signature = (rec["initial"], rec["pixels"])
                    if matched.setdefault(key, signature) != signature:
                        raise ValueError("Different starts within an intervention")
                    with np.load(raw_file(folder, row, None)) as z:
                        expected = [seed_for(seed, scene, "action", j) for j in range((rec["steps"] + 4) // 5)]
                        if not np.array_equal(z["action_seed"], expected):
                            raise ValueError("Unmatched action noise")
                        xyz = z["xyz"][0]
                        if initial is None:
                            initial = xyz
                            prior = int(np.linalg.norm(xyz[:, :2] - centers[names[i]], axis=1).argmin())
                            if prior not in (0, 1) or i in (0, 1):
                                raise ValueError("Invalid pairing")
                            result["occupant"] = names[prior]
                            result["usual_slot"] = prior
                            label = "original"
                        else:
                            slot = int(phase[-1])
                            if rec["relocate"] != slot or not np.allclose(xyz[slot, :2], PARK, atol=0.01):
                                raise ValueError("Unverified relocation")
                            unchanged = np.delete(xyz - initial, slot, axis=0)
                            label = "clear" if slot == prior else "other"
                            result[label + "_drift_m"] = np.max(np.abs(unchanged))
                            if result[label + "_drift_m"] > 0.003:
                                raise ValueError("Relocation changed other poses")
                        events = classify(names, z["contacts"], z["xyz"], z["inside"])
                        if any(rec[k] != v for k, v in events.items()):
                            raise ValueError("Unverified events")
                        hands[label] = evaluate(z["state"][4:5])[0]
                        for event in ("contact", "contact_step", "lift", "deposit"):
                            result[label + "_" + event] = events[event]
                axis = initial[i, :2] - initial[prior, :2]
                result["toward_target_step20"] = project(hands["clear"], hands["other"], axis)
                out.append(result)
    return rounded(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vacancy", action="store_true")
    args = parser.parse_args()
    source = rows_for(args.docs)[0]
    record = json.loads((args.root / "catalog.json").read_text())[source["source"]]
    record["bddl"] = source["task"] + f"_view_{NOMINAL}_initstate_0.bddl"
    with episode(args.root, args.plus, source, {source["uid"]: record}, SEED) as pair:
        if args.vacancy:
            rows = vacancy(args, kinematics(pair.actor.env))
            write_csv(args.out / "vacancy.csv", rows)
            print("verified", len(rows), "triples")
            return
        choices, curves = positions(args, kinematics(pair.actor.env))
    write_csv(args.out / "choices.csv", choices)
    write_csv(args.out / "reach.csv", curves)
    print("verified", len(choices), "trials,", len(curves), "paired reach rows")


if __name__ == "__main__":
    main()
