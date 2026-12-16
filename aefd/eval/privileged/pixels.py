"""Re-render a fixed control through an E2 chunk or the first E1 wrist discrepancy."""

import argparse
import json
import os
from functools import wraps
from pathlib import Path

import numpy as np

from aefd.eval.privileged.manifest import SEED, read, write_csv
from aefd.eval.privileged.observe import episode, state_keys
from aefd.eval.privileged.rollout import finger_ids, issue, raw_file, verify
from aefd.eval.privileged.run import directory
from aefd.eval.privileged.setup import digest


def wrist_difference(control, switched):
    """Locate a wrist change that precedes any change to the control trajectory."""
    n = min(len(control["step"]), len(switched["step"]))
    ids = np.flatnonzero(control["wrist"][:n] != switched["wrist"][:n])
    if not len(ids):
        raise ValueError("No wrist difference")
    end = int(ids[0])
    for key in ("physics", "controller", "time", "camera_time", "rng", "raw_clean", "actions"):
        stop = end + int(key != "actions")
        if not np.array_equal(control[key][:stop], switched[key][:stop]):
            raise ValueError(f"Unmatched wrist comparison: {key}")
    return end


def audit(root, plus, row, branch, repeats):
    meta = json.loads((root / "catalog.json").read_text())
    early = branch is None
    view = "c" if early else "p"
    with np.load(raw_file(directory(root, "e1", "primary", SEED, "fm30", view), row, None)) as f:
        ref = dict(f)
    study, other = ("e1", "early") if early else ("e2", "redraw_one")
    with np.load(raw_file(directory(root, study, "primary", SEED, "fm30", other), row, branch)) as f:
        later = dict(f)
    end = wrist_difference(ref, later) if early else branch + 1
    snapshots = {}
    rows = []
    for run in range(repeats):
        fast = run % 4 in (1, 2)
        with episode(root, plus, row, meta, SEED, query_rgb=fast) as pair:
            actor = pair.actor
            fingers = finger_ids(actor.env)
            for j in range(end + 1):
                p, c, info = pair.views()
                data, k = (ref, j) if early or j < end else (later, 1)
                changed = {name for name, value in info.items() if not np.array_equal(value, data[name][k])}
                if not changed <= {"wrist", "clean", "perturbed", "raw_clean"}:
                    raise ValueError((j, changed))
                raw = actor.observation["robot0_eye_in_hand_image"]
                current = (raw, p[1], p[0], c[0])
                if j not in snapshots:
                    snapshots[j] = [x.copy() for x in current]
                item = {
                    "uid": row["uid"],
                    "run": run,
                    "query_rgb": int(fast),
                    "j": j,
                    **({"first": int(j == end)} if early else {}),
                    "differences": " ".join(sorted(changed)),
                    "wrist": info["wrist"],
                }
                if early:
                    item["is_c"] = int(info["wrist"] == ref["wrist"][j])
                    item["is_early"] = int(info["wrist"] == later["wrist"][j])
                for label, x, y in zip(
                    ("raw_wrist", "wrist_rgb", "front_p", "front_c"), current, snapshots[j], strict=True
                ):
                    dif = np.abs(x.astype(np.int16) - y)
                    item[label + "_changed_channels"] = int(np.count_nonzero(dif))
                    item[label + "_max"] = int(dif.max())
                rows.append(item)
                if j < end:
                    block = later["actions"][0] if j == branch else ref["actions"][j]
                    issue(actor, block, fingers, [], [])
            print("checked", run, fast, sum(bool(r["differences"]) for r in rows), flush=True)
    return rows


def sensor_repeats(root, plus, row, index, repeats):
    """Count raw frames at one fixed sensor instant, without moving or selecting a policy action."""
    meta = json.loads((root / "catalog.json").read_text())
    with np.load(raw_file(directory(root, "e1", row["split"], SEED, "fm30", "p"), row, None)) as f:
        ref = dict(f)
    if not 0 < index < len(ref["actions"]) or repeats < 1:
        raise ValueError("Need a recorded sensor time after reset and positive repeats")
    uid = row["uid"]
    target = ref["wrist"][index]
    results = {}
    with episode(root, plus, row, meta, SEED, query_rgb=True) as pair:
        actor = pair.actor
        fingers = finger_ids(actor.env)
        camera = actor.env.env._observables["robot0_eye_in_hand_image"]
        native = camera._sensor

        @wraps(native)
        def probe(cache):
            before = state_keys(actor.env)
            first = native(cache).copy()
            for _ in range(repeats):
                current = native(cache.copy())
                key = digest(current)
                if key not in results:
                    d = np.abs(current.astype(np.int16) - first)
                    results[key] = {
                        "uid": uid,
                        "j": index,
                        "original": target,
                        "first": digest(first),
                        "hash": key,
                        "n": 0,
                        "changed_channels": int(np.count_nonzero(d)),
                        "max_abs": int(d.max()),
                    }
                results[key]["n"] += 1
            if before != state_keys(actor.env):
                raise ValueError("Repeated render changed state")
            return first

        try:
            for j in range(index):
                verify(pair.views()[2], ref, j, uid)
                if j == index - 1:
                    camera._sensor = probe
                issue(actor, ref["actions"][j], fingers, [], [])
        finally:
            camera._sensor = native
        info = pair.views()[2]
        verify({k: v for k, v in info.items() if k not in {"wrist", "perturbed", "clean"}}, ref, index, uid)
        if sum(r["n"] for r in results.values()) != repeats or any(
            r["first"] != info["wrist"] for r in results.values()
        ):
            raise ValueError("Different sensor sampling")
    return list(results.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--docs", required=True, type=Path)
    parser.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    parser.add_argument("--uid", nargs="+", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--branch", type=int)
    mode.add_argument("--sensor-at", type=int, help="Repeat the wrist sensor at one E1 replan on the perturbed path")
    mode.add_argument("--early", action="store_true", help="Use the original E1 clean/early controls")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = {x["uid"]: x for x in read(args.docs / "manifest.csv")}
    if args.sensor_at is not None:
        results = [
            r for uid in args.uid for r in sensor_repeats(args.root, args.plus, rows[uid], args.sensor_at, args.repeats)
        ]
    else:
        if any(rows[uid]["split"] != "primary" for uid in args.uid):
            parser.error("--early and --branch need the primary sample")
        results = [r for uid in args.uid for r in audit(args.root, args.plus, rows[uid], args.branch, args.repeats)]
    write_csv(args.out, results)


if __name__ == "__main__":
    main()
