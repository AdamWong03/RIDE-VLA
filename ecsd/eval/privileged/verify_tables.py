"""Rebuild the published paired tables in a temporary directory, without models, raw traces or a simulator."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ecsd.eval.privileged.branches import select
from ecsd.eval.privileged.manifest import SEED, read, write_csv
from ecsd.eval.privileged.stats import load_csv


def check_controls(source, records, expected, columns):
    """A nested study must use the same E1 outcomes and durations, including after technical repeats."""
    lookup = {row["uid"]: row for row in source}
    if len(records) != len(expected) or {r["uid"] for r in records} != expected:
        raise ValueError("Different E1 control IDs")
    for row in records:
        for key, original in columns.items():
            if row[key] != lookup[row["uid"]][original]:
                raise ValueError(f"Different E1 control for {row['uid']} in {key}")


def reselect(folder, split):
    suffix = "" if split == "primary" else "_reserve"
    manifest = [r for r in read(folder / "manifest.csv") if r["split"] == split]
    source = load_csv(folder / f"e1{suffix}.csv")
    result = {
        r["uid"]: {
            "success": int(r["fm30_p"]),
            "steps": r["fm30_p_steps"],
            "replans": (int(r["fm30_p_steps"]) + 4) // 5,
        }
        for r in source
    }
    if len(result) != len(source) or any(r["split"] != split or int(r["seed"]) != SEED for r in source):
        raise ValueError("Wrong source block for branch selection")
    cameras = {r["uid"] for r in manifest if r["track"] == "camera"}
    common = {k: k for k in ("split", "seed", "fm30_p", "fm30_c", "fm30_p_steps", "fm30_c_steps")}
    check_controls(source, load_csv(folder / f"geometry{suffix}.csv"), cameras, common)
    if split == "primary":
        timing = {k: k for k in ("fm30_late", "fm30_late_switch", "fm30_late_steps")}
        check_controls(source, load_csv(folder / "timing.csv"), set(result), common | timing)
    touch = folder / f"touch_{split}.csv"
    if touch.exists():
        columns = {"p": "fm30_p", "late": "fm30_late", "step": "fm30_late_switch"}
        check_controls(source, load_csv(touch), set(result), columns)
    selected = select(manifest, result)
    write_csv(folder / f"branches{suffix}.csv", selected)
    stored = load_csv(folder / f"e2{suffix}.csv")
    if len(stored) != len(selected):
        raise ValueError("Incomplete E2 selection")
    for actual, expected in zip(stored, selected, strict=True):
        if (
            any(actual[k] != str(v) for k, v in expected.items())
            or actual["split"] != split
            or int(actual["seed"]) != SEED
            or actual["fm30_p_steps"] != result[actual["uid"]]["steps"]
        ):
            raise ValueError("Different E2 selection or control")


def rebuild(d, core):
    def run(module, *args):
        subprocess.run(
            [sys.executable, "-m", "ecsd.eval.privileged." + module, "--docs", d, *args],
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            check=True,
        )

    def table(label, *names, study="e1", factors=True):
        files = [d / (x + ".csv") for x in (names or (label,))]
        flags = {
            "e2": ["--branches"],
            "geometry": ["--camera-only"],
            "language": ["--study", "language"],
        }.get(study, [])
        if label == "repeat":
            flags.append("--repeats")
        run("stats", "--label", label, *flags, *files)
        if factors:
            run("factors", "--study", study, "--label", label if label != "language" else "language_outcomes", *files)

    reselect(d, "primary")
    table("e1")
    table("timing")
    table("e2", study="e2")
    table("e2_reserve", study="e2")
    table("e2_expanded", "e2", "e2_reserve", study="e2")
    run("e3", "--outcomes", d / "e2.csv")
    reselect(d, "reserve")
    run("e3", "--split", "reserve", "--outcomes", d / "e2_reserve.csv")
    run("coupling")
    run("utility")
    run("recovery", "--reserve")
    table("geometry_primary", "geometry", study="geometry")
    table("geometry_reserve", study="geometry")
    table("geometry", "geometry", "geometry_reserve", study="geometry")
    geometry = [d / "geometry.csv", d / "geometry_reserve.csv"]
    run("groups", "--study", "geometry", "--out", d / "geometry_groups.csv", *geometry)
    run("groups", "--study", "e1", "--out", d / "e1_groups.csv", d / "e1.csv", d / "e1_reserve.csv")
    table("e1_reserve")
    table("expanded", "e1", "e1_reserve")
    for split in ("primary", "reserve"):
        run("touch", "--split", split)
    if core:
        return
    if (d / "e1_second.csv").exists():
        table("e1_second", factors=False)
        table("repeat", "e1", "e1_second")
    names = ["language_outcomes"]
    if (d / "language_reserve.csv").exists():
        names.extend(("language_reserve", "language_rest"))
    inputs = [d / (x + ".csv") for x in names]
    run("items", "--study", "language", *inputs)
    for name in names:
        table("language" if name == "language_outcomes" else name, name, study="language")
    if len(names) > 1:
        run("groups", "--study", "language", "--out", d / "language_groups.csv", *inputs)
        table("language_followup", "language_reserve", "language_rest", study="language")
        table("language_all", *names, study="language")
    run("routing", *inputs)
    run("goal_stats")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=Path("docs/experiments/2026-12-15-privileged"))
    p.add_argument("--core", action="store_true", help="Primary and reserve E1, camera, contact, E2 and E3")
    args = p.parse_args()
    names = "manifest e1 timing e2 e2_signals e2_support primary_fm30_p_landmarks coupling"
    names += " e2_events e2_field_steps e3_commands e3_distances channel_replay"
    names += " e1_reserve e2_reserve e3_reserve_commands e3_reserve_distances geometry census"
    names += " e2_reserve_support reserve_fm30_p_landmarks geometry_reserve touch_primary touch_reserve"
    if not args.core:
        names += " language retrieval choices reach vacancy language_outcomes language_outcomes_stages"
        if (args.docs / "e1_second.csv").exists():
            names += " e1_second"
        if any((args.docs / f"language_{s}.csv").exists() for s in ("reserve", "rest")):
            names += " language_reserve language_reserve_stages language_rest language_rest_stages"
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in names.split():
            shutil.copyfile(args.docs / (name + ".csv"), folder / (name + ".csv"))
        if not args.core:
            shutil.copyfile(args.docs / "prefix_coverage.json", folder / "prefix_coverage.json")
            shutil.copyfile(args.docs / "prefix_replay.json", folder / "prefix_replay.json")
        inputs = set(folder.iterdir())
        rebuild(folder, args.core)
        outputs = sorted(set(folder.iterdir()) - inputs)
        for path in outputs:
            if path.read_bytes() != (args.docs / path.name).read_bytes():
                raise ValueError(f"Recomputed table differs: {path.name}")
        print("byte-identical tables", len(outputs))


if __name__ == "__main__":
    main()
