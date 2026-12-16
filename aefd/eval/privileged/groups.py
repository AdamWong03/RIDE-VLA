"""Unweighted within-group diagnostics. Keep the random sample separate from extra large-angle cases."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from aefd.eval.privileged.manifest import read, write_csv
from aefd.eval.privileged.stats import Clusters, load_csv, records, rounded


def groups(r):
    yield r["subtype"]
    if r["track"] == "camera":
        yield "swing>45" if float(r["swing_deg"]) > 45 else "swing<=45"
        yield "twist>6" if abs(float(r["twist_deg"])) > 6 else "twist<=6"
    if r["track"] == "layout":
        d = float(r["distance_m"])
        yield "<5cm" if d < 0.05 else "5-10cm" if d <= 0.1 else ">10cm"
    if r["track"] == "language":
        yield r["suite"]


def pairs(rows, comparisons, split):
    by = defaultdict(list)
    for r in rows:
        for key in groups(r):
            by[r["track"], key].append(r)
    for (track, group), block in sorted(by.items()):
        yield from counts(block, comparisons, split, track, group)


def counts(block, comparisons, split, track, group):
    design = Clusters(block, population=False)
    for a, b in comparisons:
        if all(a in r and b in r for r in block):
            yield {
                "split": split,
                "track": track,
                "group": group,
                "baseline": a,
                "intervention": b,
                **design.pair([r[a] for r in block], [r[b] for r in block]),
            }


def angle_contrasts(rows, split):
    """Difference across angle ranges within tasks, then equal weight across tasks."""
    for orbits in (False, True):
        cells = defaultdict(lambda: ([], []))
        for r in rows:
            if r["track"] == "camera" and (not orbits or r["subtype"].startswith("orbit")):
                cells[r["suite"], r["task"]][int(float(r["swing_deg"]) > 45)].append(r)
        matched = [(a, b) for a, b in cells.values() if a and b]
        if not matched:
            continue
        design = Clusters([a[0] for a, _ in matched], population=False)
        # Keep exactly the same tasks and IDs on the two sides of every
        # subtraction. A partial checkpoint must not change the population.
        common = set.intersection(*(set(r) for r in rows if r["track"] == "camera"))
        means = {}
        for model in ("fm20", "fm30", "sd20", "sd30"):
            if {model + "_p", model + "_c"} <= common:
                for view in ("p", "c"):
                    arm = model + "_" + view
                    means[model, view] = np.array(
                        [[np.mean([int(r[arm]) for r in block]) for block in pair] for pair in matched]
                    )
                means[model, "c-p"] = means[model, "c"] - means[model, "p"]
        contrasts = {k: v for k, v in means.items() if k[1] == "c-p"}
        for step in ("20", "30"):
            fm, sd = "fm" + step, "sd" + step
            if (fm, "c-p") in means and (sd, "c-p") in means:
                for view in ("p", "c", "c-p"):
                    contrasts[sd + "-" + fm, view] = means[sd, view] - means[fm, view]
        for (model, view), values in contrasts.items():
            low, high = values.T
            yield {
                "split": split,
                "orbits_only": int(orbits),
                "model": model,
                "view": view,
                "tasks": len(matched),
                "low_n": sum(len(a) for a, _ in matched),
                "high_n": sum(len(b) for _, b in matched),
                "low_pp": low.mean() * 100,
                "high_pp": high.mean() * 100,
                **design.estimate(high - low),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--study", choices=("e1", "geometry", "language", "layout"), required=True)
    parser.add_argument("--edge", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    study = args.study
    camera = study in ("e1", "geometry")
    name = "manifest" if camera else study
    sample = read(args.docs / (name + ".csv"))
    if study == "geometry":
        sample = [r for r in sample if r["track"] == "camera"]
    rows, _ = records(sample, args.files)
    if len({r["seed"] for r in rows}) != 1:
        raise ValueError("One seed per table")
    contrasts = {
        "e1": [(m + "_p", m + "_c") for m in ("fm20", "fm30", "sd20", "sd30")]
        + [(f"fm{step}_{v}", f"sd{step}_{v}") for step in (20, 30) for v in ("p", "c")],
        "geometry": [
            ("fm30_p", "fm30_swing"),
            ("fm30_p", "fm30_twist"),
            ("fm30_twist", "fm30_c"),
            ("fm30_swing", "fm30_c"),
        ],
        "language": [(m + "_p", m + "_" + v) for m in ("fm30", "sd30") for v in ("c", "choice", "retrieved")]
        + [("fm30_p", "fm30_other"), ("fm30_other", "fm30_choice")],
        "layout": [("fm30_p", "sd30_p")],
    }[study]
    if camera:
        poses = {r["uid"]: r for r in load_csv(args.docs / "census.csv")}
        for r in rows:
            if r["track"] == "camera":
                p = poses[r["uid"]]
                if any(r[k] != p[k] for k in ("subtype", "view", "task", "split")):
                    raise ValueError("Incorrect camera group")
                r.update(p)
    blocks = {split: [r for r in rows if r["split"] == split] for split in sorted({r["split"] for r in rows})}
    if len(blocks) > 1:
        blocks["pooled"] = rows
    summary = [line for tag, block in blocks.items() for line in pairs(block, contrasts, tag)]
    if study == "e1":
        angles = [line for tag, block in blocks.items() for line in angle_contrasts(block, tag)]
        write_csv(args.out.with_name(args.out.stem + "_angles.csv"), rounded(angles))
    if args.edge:
        if study != "e1":
            raise ValueError("Use the extra angle sample only in E1")
        edge, _ = records(read(args.docs / "edge_manifest.csv"), [args.edge])
        large = {uid for uid, p in poses.items() if float(p["swing_deg"]) > 45}
        block = [r for r in rows if r["uid"] in large] + edge
        if (
            len(block) != len(large)
            or {r["uid"] for r in block} != large
            or any(r["seed"] != rows[0]["seed"] for r in edge)
        ):
            raise ValueError("Incomplete large-angle inventory")
        for tag, data in (("edge", edge), ("census", block)):
            comparisons = [("fm30_p", "fm30_c"), ("sd30_p", "sd30_c"), ("fm30_p", "sd30_p"), ("fm30_c", "sd30_c")]
            summary.extend(counts(data, comparisons, tag, "camera", "swing>45"))
    write_csv(args.out, rounded(summary))


if __name__ == "__main__":
    main()
