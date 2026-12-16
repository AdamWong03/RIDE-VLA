"""Aggregate the balanced goal and placement interventions without treating repeats as new scenes."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from aefd.eval.privileged.manifest import write_csv
from aefd.eval.privileged.stats import Clusters, interval, load_csv, rounded


def condition(r):
    if r["phase"] == "swap":
        return "swap"
    if r["phase"] != "objects":
        raise ValueError(r["phase"])
    if r["requested"] == r["default"]:
        return "original"
    return "other_usual" if r["requested"] == r["usual_occupant"] else "elsewhere"


def design_for(rows):
    return Clusters([{"suite": "object", "task": r["scene"]} for r in rows], population=False)


def by_model(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"], r["seed"]].append(r)
        groups[r["model"], "pooled"].append(r)
    for (model, seed), group in sorted(groups.items()):
        if seed == "pooled" and len({r["seed"] for r in group}) < 2:
            continue
        yield {"model": model, "seed": seed}, group


def counts(rows, event, name, old):
    result = {"correct": 0, "old_location": 0, "elsewhere": 0, "tie": 0, "none": 0}
    for r in rows:
        item = r[name + event]
        if item == r["requested"]:
            result["correct"] += 1
        elif item == r[old]:
            result["old_location"] += 1
        elif item in ("tie", "none"):
            result[item] += 1
        else:
            result["elsewhere"] += 1
    return result


def choices_table(data):
    out, pairs = [], []
    for group, rows in by_model(data):
        groups = defaultdict(list)
        for r in rows:
            groups[condition(r)].append(r)
        for key in ("original", "other_usual", "elsewhere", "swap"):
            samples = groups[key]
            if len(samples) != len(rows) // 8 * (4 if key == "elsewhere" else 2 if key == "swap" else 1):
                raise ValueError(f"Unbalanced {group} {key}")
            for event in ("contact", "bilateral", "lift", "deposit"):
                out.append(
                    {
                        **group,
                        "case": key,
                        "event": event,
                        "n": len(samples),
                        **counts(samples, event, "", "usual_occupant"),
                    }
                )
        aligned = {(r["seed"], r["uid"]): r for r in groups["original"] + groups["other_usual"]}
        swapped = groups["swap"]
        ordinary = [aligned[r["seed"], r["uid"]] for r in swapped]
        if any(a["requested"] != b["requested"] for a, b in zip(ordinary, swapped, strict=True)):
            raise ValueError("Exchange changed the request")
        cluster = design_for(swapped)
        for event in ("contact", "lift", "deposit"):
            a, b = [[r[event] == r["requested"] for r in condition_rows] for condition_rows in (ordinary, swapped)]
            pairs.append({**group, "contrast": "exchange_minus_ordinary", "event": event, **cluster.pair(a, b)})
    return out, pairs


def vacancy_table(rows):
    out, pairs = [], []
    for group, items in by_model(rows):
        cluster = design_for(items)
        for event in ("contact", "lift", "deposit"):
            correct = {}
            for case in ("original", "other", "clear"):
                results = counts(items, event, case + "_", "occupant")
                if case == "clear":
                    # This identity has moved to the parking point. Never count it as an old-slot hit.
                    results["relocated_usual_occupant"] = results["old_location"]
                    results["old_location"] = None
                else:
                    results["relocated_usual_occupant"] = None
                out.append({**group, "case": case, "event": event, "n": len(items), **results})
                correct[case] = [r[case + "_" + event] == r["requested"] for r in items]
            pairs.append(
                {
                    **group,
                    "contrast": "clear_minus_other",
                    "event": event,
                    **cluster.pair(correct["other"], correct["clear"]),
                }
            )
    return out, pairs


def early_motion(reach, vacancy):
    out = []
    for data, keys in ((reach, ("normal", "swapped", "fixed", "reversed")), (vacancy, ("toward_target_step20",))):
        for group, items in by_model(data):
            block = [r for r in items if int(r.get("step", "20")) == 20]
            cluster = design_for(block)
            for key in keys:
                x = np.array([float(r[key]) for r in block])
                means = cluster.mean(x)
                lo, hi = interval(means[1:])
                out.append(
                    {
                        **group,
                        "measure": key,
                        "step": 20,
                        "n": len(x),
                        "scenes": cluster.clusters,
                        "positive": int((x > 0).sum()),
                        "mean": means[0],
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    args = parser.parse_args()
    choices = load_csv(args.docs / "choices.csv")
    reach = load_csv(args.docs / "reach.csv")
    vacancy = load_csv(args.docs / "vacancy.csv")
    totals, pairs = choices_table(choices)
    competition, comparisons = vacancy_table(vacancy)
    for table, name in (
        (totals, "goal_counts"),
        (competition, "vacancy_counts"),
        (pairs + comparisons, "goal_paired"),
        (early_motion(reach, vacancy), "early_motion"),
    ):
        write_csv(args.docs / f"{name}.csv", rounded(table))


if __name__ == "__main__":
    main()
