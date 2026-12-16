"""Four paired interventions on identical episodes or verified continuation states."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from aefd.eval.privileged.manifest import TEXT_STUDIES, read, registry_files, write_csv
from aefd.eval.privileged.stats import Clusters, load_csv, records, rounded


def contrasts(y):
    """Columns are 00, 10, 01, 11. The last column measures interaction, in success units."""
    if y.ndim != 2 or y.shape[1] != 4 or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected four binary outcomes on each row")
    p, a, b, ab = y.astype(float).T
    return {
        "a_at_0": a - p,
        "a_at_1": ab - b,
        "b_at_0": b - p,
        "b_at_1": ab - a,
        "interaction": ab - b - a + p,
    }


def tables(arms, branches):
    if branches:
        yield (
            "front_velocity",
            "back_velocity",
            ("fm30_redraw", "fm30_redraw_flow_front", "fm30_redraw_flow_back", "fm30_redraw_flow_physical"),
        )
        yield (
            "omit_suffix",
            "nominal_rgb",
            ("fm30_redraw", "fm30_redraw_text", "fm30_redraw_c", "fm30_redraw_both"),
        )
        for name in ("", "redraw"):
            control = name or "p"
            prefix = name + "_" if name else ""
            yield (
                "first_clean",
                "later_clean",
                ("fm30_" + control, *("fm30_" + prefix + k for k in ("one", "delayed", "c"))),
            )
            yield (
                "motion_clean",
                "grip_clean",
                ("fm30_" + control, *("fm30_" + prefix + k for k in ("motion", "grip", "c"))),
            )
        for name in ("fm20", "released"):
            yield (
                name,
                "clean_on_redraw",
                ("fm30_redraw", name + "_redraw", "fm30_redraw_c", name + "_redraw_c"),
            )
    else:
        yield "early_clean", "late_clean", ("fm30_p", "fm30_early", "fm30_late", "fm30_c")
        yield "omit_suffix", "nominal_rgb", ("fm20_p", "fm20_text", "fm20_c", "fm20_both")
        yield "omit_suffix", "nominal_rgb", ("fm30_p", "fm30_text", "fm30_c", "fm30_both")
        yield "later_ema", "omit_suffix", ("fm20_p", "fm30_p", "fm20_text", "fm30_text")
        yield "later_ema", "omit_suffix", ("fm20_c", "fm30_c", "fm20_both", "fm30_both")
        yield "undo_twist", "undo_position_and_swing", ("fm30_p", "fm30_swing", "fm30_twist", "fm30_c")
        yield "later_ema", "nominal_rgb", ("fm20_text", "fm30_text", "fm20_both", "fm30_both")
    for model in ("fm", "sd"):
        yield "later_ema", "clean", tuple(model + suffix for suffix in ("20_p", "30_p", "20_c", "30_c"))
    for step in ("10", "20", "30"):
        fm, sd = "fm" + step, "sd" + step
        yield sd, "clean", (fm + "_p", sd + "_p", fm + "_c", sd + "_c")
    yield "released", "clean", ("fm30_p", "released_p", "fm30_c", "released_c")
    if "fm30_choice" in arms:
        yield "sd30", "choice", ("fm30_p", "sd30_p", "fm30_choice", "sd30_choice")


def summarize(rows, arms, *, branches):
    estimates, patterns = [], []
    tracks = sorted({r["track"] for r in rows})
    if len(tracks) > 1:
        tracks.append("combined")
    for track in tracks:
        for original in ("0", "1") if branches else ("",):
            sample = [
                r
                for r in rows
                if (track == "combined" or r["track"] == track) and (not branches or r["original_success"] == original)
            ]
            if not sample:
                continue
            design = Clusters(sample, population=not branches)
            for first, later, names in tables(arms, branches):
                if not set(names).issubset(arms):
                    continue
                header = {
                    "track": track,
                    "original_success": original,
                    "factor_a": first,
                    "factor_b": later,
                    "arms_00_10_01_11": " ".join(names),
                    "units": len(sample),
                    "tasks": design.clusters,
                }
                y = np.array([[int(r[k]) for k in names] for r in sample])
                for key, delta in contrasts(y).items():
                    estimates.append({**header, "effect": key, **design.estimate(delta)})
                for key, n in sorted(Counter("".join(map(str, x)) for x in y).items()):
                    patterns.append({**header, "outcomes_00_10_01_11": key, "n": n})
    return rounded(estimates), patterns


def interaction_change(rows, arms, names):
    """Subtract two within-ID interactions before resampling the tasks."""
    if any(not set(group).issubset(arms) for group in names):
        return []
    result = []
    tracks = sorted({r["track"] for r in rows})
    for track in [*tracks, "combined"] if len(tracks) > 1 else tracks:
        sample = [r for r in rows if track == "combined" or r["track"] == track]
        design = Clusters(sample, population=True)
        old, new = [contrasts(np.array([[int(r[k]) for k in group] for r in sample]))["interaction"] for group in names]
        result.append({"track": track, "units": len(sample), "tasks": design.clusters, **design.estimate(new - old)})
    return rounded(result)


def suffix_change(rows, arms):
    """Change in the text by image interaction for FM from 20k to 30k."""
    names = [[model + "_" + k for k in ("p", "text", "c", "both")] for model in ("fm20", "fm30")]
    return interaction_change(rows, arms, names)


def view_gap_change(rows, arms):
    """Change from 20k to 30k in the SD minus FM difference of clean minus perturbed outcomes."""
    names = [[m + step + v for v in ("_p", "_c") for m in ("fm", "sd")] for step in ("20", "30")]
    return interaction_change(rows, arms, names)


def overlap(rows, arms):
    """Report overlap on the actual clean wins and losses. These cells are outcome-selected."""
    for draw, a, prefix in (("original", "fm30_p", "fm30_"), ("fresh", "fm30_redraw", "fm30_redraw_")):
        b = prefix + "c"
        if not {a, b} <= set(arms):
            continue
        for original in ("0", "1"):
            group = [r for r in rows if r["original_success"] == original]
            for va, vb in (("0", "1"), ("1", "0")):
                cell = [r for r in group if (r[a], r[b]) == (va, vb)]
                if not cell:
                    continue
                for name in (
                    "one",
                    "delayed",
                    "motion",
                    "grip",
                    "text",
                    "both",
                    "delta",
                    "absolute",
                    "flow_front",
                    "flow_back",
                    "flow_physical",
                ):
                    key = prefix + name
                    if key not in arms:
                        continue
                    yes = [r for r in cell if r[key] == "1"]
                    yield {
                        "original_success": original,
                        "draw": draw,
                        "cell": "clean_only" if vb == "1" else "perturbed_only",
                        "branches": len(cell),
                        "episodes": len({(r["seed"], r["uid"]) for r in cell}),
                        "tasks": len({(r["suite"], r["task"]) for r in cell}),
                        "arm": key,
                        "successes": len(yes),
                        "episodes_succeeded": len({(r["seed"], r["uid"]) for r in yes}),
                        "tasks_succeeded": len({(r["suite"], r["task"]) for r in yes}),
                    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", required=True, type=Path)
    p.add_argument("--study", default="e1", choices=("e1", "e2", "geometry", *TEXT_STUDIES))
    p.add_argument("--label", required=True)
    p.add_argument("blocks", nargs="+", type=Path)
    args = p.parse_args()
    branches = args.study == "e2"
    if branches:
        rows = [r for path in args.blocks for r in load_csv(path)]
        if len({(r["seed"], r["uid"], r["branch"]) for r in rows}) != len(rows):
            raise ValueError("Duplicate continuation")
        arms = set.intersection(*(set(r) for r in rows))
        if cells := list(overlap(rows, arms)):
            write_csv(args.docs / (args.label + "_overlap.csv"), cells)
    else:
        source = read(args.docs / registry_files(args.study)[0])
        if args.study == "geometry":
            source = [r for r in source if r["track"] == "camera"]
        rows, arms = records(source, args.blocks)
        if change := suffix_change(rows, arms):
            write_csv(args.docs / (args.label + "_suffix_change.csv"), change)
        if change := view_gap_change(rows, arms):
            write_csv(args.docs / (args.label + "_view_gap_change.csv"), change)
    effects, counts = summarize(rows, arms, branches=branches)
    if not effects:
        raise ValueError("No complete factorial block")
    write_csv(args.docs / (args.label + "_effects.csv"), effects)
    write_csv(args.docs / (args.label + "_patterns.csv"), counts)


if __name__ == "__main__":
    main()
