"""Compare distance from demonstrations at fixed physical times and first contact, without policy fitting."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import read, write_csv
from ecsd.eval.privileged.stats import Clusters, load_csv, rounded

LANDMARKS = ("s0", "s20", "s40", "s60", "touch", "touch20")
GEOMETRIES = ("hand", "absolute", "relative")


def landmarks(profile):
    """Indices count replans. Missing means the episode had ended or never contacted anything."""
    touch = next((i for i, x in enumerate(profile) if int(x["contact"])), None)
    steps = [0, 4, 8, 12, touch, touch + 4 if touch is not None else None]
    return {k: i if i is not None and i < len(profile) else None for k, i in zip(LANDMARKS, steps, strict=True)}


def snapshots(profiles, branches):
    control = defaultdict(list)
    for r in branches:
        if r["original_success"] == "1":
            control[r["match_to"]].append((r["uid"], int(r["branch"])))
    out = []
    for uid, data in profiles.items():
        step = landmarks(data)
        record = {"uid": uid, "success": int(data[0]["success"]), "touch_j": step["touch"]}
        if branches:
            cuts = sorted(control.get(uid, []))
            step.update({"control1": None, "control2": None})
            if cuts:
                if len(cuts) != 2 or cuts[0][0] != cuts[1][0]:
                    raise ValueError("Incomplete matched times")
                step.update({"control1": cuts[0][1], "control2": cuts[1][1]})
        for name, t in step.items():
            for geom in GEOMETRIES:
                val = data[t][geom + "_percentile"] if t is not None else ""
                record[name + "_" + geom] = float(val) if val != "" else None
        out.append(record)
    return out


def metric(fail, success, name, geom):
    """1 means farther from the demonstrations on every compared failure. Ties contribute 0.5."""
    k = name + "_" + geom
    left = [r for r in fail if r[k] is not None]
    right = [r for r in success if r[k] is not None]

    def same(x, y):
        return all(x[k] == y[k] for k in ("suite", "task", "track"))

    pending = []
    for f in left:
        controls = [r[k] for r in right if same(f, r)]
        if controls:
            dif = np.sign(f[k] - np.array(controls))
            pending.append({**f, "score": np.mean((dif + 1) / 2), "pairs": len(controls)})
    if not pending:
        return None
    design = Clusters(pending, population=False)
    estimate = design.estimate([r["score"] for r in pending])
    return {
        "measurement": geom,
        "at": name,
        "active_failures": len(left),
        "active_successes": len(right),
        "fail_above95": sum(r[k] > 95 for r in left),
        "success_above95": sum(r[k] > 95 for r in right),
        "eligible_failures": len(pending),
        "pairs": sum(r["pairs"] for r in pending),
        "tasks": design.clusters,
        "concordance_pct": estimate["pp"],
        "lo": estimate["lo"],
        "hi": estimate["hi"],
    }


def compare(rows):
    failed = [r for r in rows if not int(r["success"])]
    successful = [r for r in rows if int(r["success"])]
    return [res for name in LANDMARKS for g in GEOMETRIES if (res := metric(failed, successful, name, g))]


def matched(rows, selected, reference):
    """Use exactly the same two times for each pair. The contact landmark is event-aligned."""
    items = {r["uid"]: r for r in rows}
    original = {(x["uid"], x["branch"]): x for x in reference}
    order = sorted((x["uid"], int(x["branch"]), x["match_to"]) for x in selected if x["original_success"] == "1")
    pairs = []
    for uid, j, fail in order:
        a, b = items[fail], items[uid]
        if a["success"] or not b["success"] or any(a[k] != b[k] for k in ("suite", "task", "track")):
            raise ValueError("Unmatched control")
        first = not pairs or pairs[-1]["control"] != uid
        for moment in ("touch", "control1") if first else ("control2",):
            r = {"uid": fail, "control": uid, "at": moment}
            if moment == "touch":
                r.update(fail_j=a["touch_j"], control_j=b["touch_j"])
            else:
                r.update(fail_j=j, control_j=j)
            for g in GEOMETRIES:
                r[g + "_fail"] = a[moment + "_" + g]
                r[g + "_control"] = (
                    b["touch_" + g] if moment == "touch" else float(original[uid, str(j)][g + "_percentile"])
                )
            pairs.append(r)
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--split", default="primary")
    args = p.parse_args()
    groups = defaultdict(list)
    prefix = args.split + "_fm30_p"
    for row in load_csv(args.root / (prefix + "_states.csv")):
        if row["arm"] != "fm30_p" or int(row["branch"]) != len(groups[row["uid"]]):
            raise ValueError("Out-of-order profile")
        groups[row["uid"]].append(row)
    manifest = {r["uid"]: r for r in read(args.docs / "manifest.csv") if r["split"] == args.split}
    if set(manifest) != set(groups):
        raise ValueError("Incomplete profiles")
    suffix = "" if args.split == "primary" else "_reserve"
    selected = load_csv(args.docs / f"branches{suffix}.csv")
    points = snapshots(groups, selected)
    write_csv(args.docs / (prefix + "_landmarks.csv"), points)
    data = [{**manifest[r["uid"]], **r} for r in points]
    write_csv(args.docs / (prefix + "_concordance.csv"), rounded(compare(data)))
    support = []
    for r in selected:
        point = groups[r["uid"]][int(r["branch"])]
        if r["original_success"] != point["success"] or len(groups[r["uid"]]) != int(r["replans"]):
            raise ValueError("Different E2 source")
        support.append(point)
    write_csv(args.docs / f"e2{suffix}_support.csv", support)
    if args.split == "primary":
        reference = load_csv(args.docs / "support_states.csv")
        for x in reference:
            point = groups[x["uid"]][int(x["branch"])]
            if any(float(x[g + "_m"]) != float(point[g + "_m"]) for g in GEOMETRIES):
                raise ValueError("Inconsistent branch distance")
    write_csv(args.docs / f"matched_times{suffix}.csv", matched(data, selected, support))


if __name__ == "__main__":
    main()
