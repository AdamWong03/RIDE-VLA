"""Check task-matched post-contact ranks, then compare feedback at pre-intervention geometry bands."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import read, write_csv
from ecsd.eval.privileged.stats import Clusters, interval, load_csv, ratio, rounded


def paired_ranks(rows):
    """Same controls for both clocks and both distance definitions. Rank within each failed episode."""
    columns = ["touch_hand", "touch_absolute", "touch20_hand", "touch20_absolute"]
    failed, controls = [], defaultdict(list)
    for r in rows:
        if any(r[k] == "" for k in columns):
            continue
        key = r["suite"], r["task"], r["track"]
        distances = np.array([float(r[k]) for k in columns])
        if int(r["success"]):
            controls[key].append(distances)
        else:
            failed.append((r, key, distances))
    eligible, scores = [], []
    for r, key, x in failed:
        if controls[key]:
            eligible.append(r)
            scores.append(((1 + np.sign(x - controls[key])) / 2).mean(axis=0))
    if not eligible:
        return
    design = Clusters(eligible, population=False)
    hand, coord, late_hand, late_coord = np.array(scores).T
    for name, values in [
        *zip(columns, np.array(scores).T, strict=True),
        ("hand_change", late_hand - hand),
        ("absolute_change", late_coord - coord),
        ("absolute_minus_hand_touch", coord - hand),
        ("absolute_minus_hand_touch20", late_coord - late_hand),
        ("change_difference", late_coord - coord - late_hand + hand),
    ]:
        yield {"measure": name, "failures": len(scores), "tasks": design.clusters, **design.estimate(values)}


def join(outcomes, support):
    if len(outcomes) != len(support):
        raise ValueError("Incomplete geometry records")
    histories = defaultdict(list)
    for r, s in zip(outcomes, support, strict=True):
        if (
            any(r[k] != s[k] for k in ("uid", "branch"))
            or r["original_success"] != s["success"]
            or s["arm"] != "fm30_p"
        ):
            raise ValueError("Unmatched pre-intervention measurement")
        value = s["absolute_percentile"]
        if value and not 0 <= float(value) <= 100:
            raise ValueError("Invalid percentile")
        band = ("above" if float(value) > 95 else "within") if value else "unmeasured"
        histories[r["uid"]].append(dict(r, band=band))
    for block in histories.values():
        if len({r["branch"] for r in block}) != 2 or len(block) != 2:
            raise ValueError("Expected two distinct decisions per history")
        for when, r in zip(("earlier", "later"), sorted(block, key=lambda r: int(r["branch"])), strict=True):
            yield dict(r, when=when)


def recovery(rows):
    common = set.intersection(*(set(r) for r in rows))
    pairs = [
        ("fm30_redraw", k)
        for k in rows[0]
        if k in common and k + "_steps" in common and "_redraw" in k and k != "fm30_redraw"
    ]
    pairs.extend(
        (m + "_redraw", m + "_redraw_c") for m in ("fm20", "released") if {m + "_redraw", m + "_redraw_c"} <= common
    )
    groups = defaultdict(list)
    for r in rows:
        for when in ("both", r["when"]):
            groups[r["original_success"], r["band"], when].append(r)
    for (outcome, band, when), group in sorted(groups.items()):
        design = Clusters(group, population=False)
        for a, b in pairs:
            x, y = (np.array([int(r[k]) for r in group]) for k in (a, b))
            change = design.estimate(y - x)
            if design.clusters < 2:
                change.update(lo=None, hi=None)
            yield {
                "original_success": outcome,
                "band": band,
                "when": when,
                "baseline": a,
                "intervention": b,
                "branches": len(group),
                "episodes": len({r["uid"] for r in group}),
                "tasks": design.clusters,
                "a": int(x.sum()),
                "b": int(y.sum()),
                "win": int((y > x).sum()),
                "loss": int((y < x).sum()),
                **change,
            }


def failure_bands(rows):
    """Compare the same interventions on either side of the demonstration cutoff.

    The unadjusted row weights each branch equally within its band. For matched
    rows, average within a cell, then across cells of a task, then across tasks.
    All versions resample the same tasks on both sides of the subtraction.
    """
    bands = ("within", "above")
    failed = [r for r in rows if int(r["original_success"]) == 0 and r["band"] in bands]
    if {r["band"] for r in failed} != set(bands):
        return
    baseline = "fm30_redraw"
    arms = ["fm30_redraw_" + suffix for suffix in ("c", "motion", "delta", "absolute")]
    change = np.array([[int(r[a]) - int(r[baseline]) for a in arms] for r in failed], dtype=float)
    for match, fields in [
        ("all", ()),
        ("task", ("suite", "task")),
        ("task_track_time", ("suite", "task", "track", "branch", "fm30_p_steps")),
    ]:
        cells = defaultdict(lambda: defaultdict(list))
        for i, row in enumerate(failed):
            cells[tuple(row[k] for k in fields)][row["band"]].append(i)
        shared = {key: cell for key, cell in cells.items() if len(cell) == 2}
        if not shared:
            continue
        if fields:
            tasks = defaultdict(list)
            for key, cell in shared.items():
                tasks[key[:2]].append([change[cell[band]].mean(axis=0) for band in bands])
            design = Clusters([{"suite": s, "task": t} for s, t in tasks], population=False)
            means = np.stack([np.mean(x, axis=0) for x in tasks.values()])
            scores = np.array([[design.mean(x) for x in group.T] for group in means.transpose(1, 0, 2)])
        else:
            design = Clusters(failed, population=False)
            values = []
            for band in bands:
                mask = np.array([r["band"] == band for r in failed])
                total = design.total(mask)
                values.append([ratio(design.total(mask * x), total) for x in change.T])
            scores = np.array(values)
        for arm, low, high in zip(arms, *scores, strict=True):
            diff = 100 * (low - high)
            lo, hi = interval(diff[1:]) if design.clusters > 1 else (None, None)
            yield {
                "match": match,
                "tasks": design.clusters,
                "cells": len(shared),
                **{b + "_n": sum(len(c[b]) for c in shared.values()) for b in bands},
                "baseline": baseline,
                "intervention": arm,
                "within_pp": low[0] * 100,
                "above_pp": high[0] * 100,
                "within_minus_above_pp": diff[0],
                "lo": lo,
                "hi": hi,
                "valid_draws": int(np.isfinite(diff[1:]).sum()),
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", required=True, type=Path)
    p.add_argument("--reserve", action="store_true")
    args = p.parse_args()
    meta = {r["uid"]: r for r in read(args.docs / "manifest.csv")}
    blocks = {}
    for label, split in [("e2", "primary"), ("e2_reserve", "reserve")] if args.reserve else [("e2", "primary")]:
        landmarks = load_csv(args.docs / (split + "_fm30_p_landmarks.csv"))
        if {r["uid"] for r in landmarks} != {k for k, r in meta.items() if r["split"] == split}:
            raise ValueError("Missing histories")
        data = [{**meta[r["uid"]], **r} for r in landmarks]
        write_csv(args.docs / (split + "_ranks.csv"), rounded(list(paired_ranks(data))))
        blocks[label] = list(
            join(load_csv(args.docs / (label + ".csv")), load_csv(args.docs / (label + "_support.csv")))
        )
    if args.reserve:
        blocks["e2_expanded"] = blocks["e2"] + blocks["e2_reserve"]
    for label, rows in blocks.items():
        write_csv(args.docs / (label + "_recovery.csv"), rounded(list(recovery(rows))))
        write_csv(args.docs / (label + "_bands.csv"), rounded(list(failure_bands(rows))))


if __name__ == "__main__":
    main()
