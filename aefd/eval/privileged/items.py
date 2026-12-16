"""Distinguish initial item selection from incomplete placement in Object and Spatial episodes."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from aefd.eval.privileged.manifest import read, write_csv
from aefd.eval.privileged.stats import Clusters, load_csv, records, rounded


def outcome(row):
    if int(row["goal_met"]):
        return "success"
    if int(row["new_alternative"]):
        return "alternative_placed"
    if row["rise_step"] != "":
        return "raised"
    if row["contact_step"] != "":
        return "touched"
    return "untouched"


def events(row):
    """Risks use the whole group, including episodes that never reach this phase."""
    target = row["target"]
    if not target or "|" in target:
        raise ValueError("Expected a single placement")
    return {
        "first_touch_target": row["first_contact"] == target,
        "first_rise_target": row["first_rise"] == target,
        "first_touch_tie": row["first_contact"] == "tie",
        "first_rise_tie": row["first_rise"] == "tie",
        "initial_alternative": bool(int(row["initial_alternatives"])),
        "ever_touch_target": row["contact_step"] != "",
        "ever_raise_target": row["rise_step"] != "",
        "alternative_placed": bool(int(row["new_alternative"])),
        "success": bool(int(row["goal_met"])),
    }


def summary(rows, stage_rows, study):
    index = {(r["uid"], r["arm"]): r for r in stage_rows}
    if len(index) != len(stage_rows) or len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Duplicate histories")
    pairs = (
        [("fm30_p", "sd30_p")]
        if study == "layout"
        else [(model + "_p", model + "_" + v) for model in ("fm30", "sd30") for v in ("c", "choice")]
    )
    suites = ("libero_object",) if study == "layout" else ("libero_object", "libero_spatial")
    contrasts, breakdown = [], []
    for suite in suites:
        block = [r for r in rows if r["suite"] == suite]
        design = Clusters(block, population=True)
        for a, b in pairs:
            header = {"suite": suite, "baseline": a, "intervention": b}
            data = [[index[r["uid"], arm] for arm in (a, b)] for r in block]
            for row, (left, right) in zip(block, data, strict=True):
                if (
                    left["target"] != right["target"]
                    or left["goal_met"] != row[a]
                    or right["goal_met"] != row[b]
                    or left["initial_alternatives"] != right["initial_alternatives"]
                ):
                    raise ValueError("Mismatched goal or predicate")
            before, after = zip(*[(events(x), events(y)) for x, y in data], strict=True)
            for key in before[0]:
                contrasts.append(
                    {**header, "event": key, **design.pair([x[key] for x in before], [y[key] for y in after])}
                )
            states = Counter((outcome(x), outcome(y)) for x, y in data)
            for (x, y), n in sorted(states.items()):
                breakdown.append({**header, "original": x, "changed": y, "n": n})
    return rounded(contrasts), breakdown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("language", "layout"), required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    rows, _ = records(read(args.docs / (args.study + ".csv")), args.files)
    stage_rows = [r for f in args.files for r in load_csv(f.with_name(f.stem + "_stages.csv"))]
    contrasts, breakdown = summary(rows, stage_rows, args.study)
    write_csv(args.docs / (args.study + "_items.csv"), contrasts)
    write_csv(args.docs / (args.study + "_failures.csv"), breakdown)


if __name__ == "__main__":
    main()
