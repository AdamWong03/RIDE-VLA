"""E3 matched motion transfer. Reuse the verified continuations and count issued commands only."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from aefd.eval.privileged.manifest import SEED, read, write_csv
from aefd.eval.privileged.stats import Clusters, branch_sensitivity, load_csv, rounded

ARMS = {
    "Redraw": "fm30_redraw",
    "Delta": "fm30_redraw_delta",
    "Absolute": "fm30_redraw_absolute",
    "Own Clean": "fm30_redraw_motion",
    "FM20 P": "fm20_redraw",
    "FM20 C": "fm20_redraw_c",
}
PAIRS = (
    *(("Redraw", label) for label in ARMS if label != "Redraw"),
    ("Absolute", "Delta"),
    ("Own Clean", "Delta"),
    ("Own Clean", "Absolute"),
    ("FM20 P", "FM20 C"),
    ("FM20 C", "Absolute"),
)
SCALE = np.array([0.05] * 3 + [0.5] * 3)


def executed(chunks, steps):
    if steps <= 0 or chunks.shape != ((steps + 4) // 5, 10, 7) or not np.isfinite(chunks).all():
        raise ValueError("Wrong number of physical actions")
    return chunks[:, :5].reshape(-1, 7)[:steps].astype(float)


def osc(x):
    """Reproduce OSC_POSE scale_action. This is a pose command, not a measured displacement."""
    return np.clip(x, -1, 1) * SCALE


def clipping(actions, observed=None):
    x = actions[:, :6]
    if observed is not None:
        if observed.shape != (len(actions), 2, 6) or not np.array_equal(observed[:, 0], x):
            raise ValueError("Different OSC input")
        if not np.array_equal(observed[:, 1], osc(x)):
            raise ValueError("Different OSC output")
    excess = np.maximum(np.abs(x) - 1, 0)
    count = (excess > 0).sum(axis=1)
    return {
        "steps": len(x),
        "decisions": (len(x) + 4) // 5,
        "osc_recorded": int(observed is not None),
        "outside_coordinates": int(count.sum()),
        "outside_steps": int((count > 0).sum()),
        "outside_decisions": len(np.unique(np.flatnonzero(count) // 5)),
        "outside_sum": float(excess.sum()),
        "max_abs": float(np.abs(x).max()),
    }


def distance(first, second):
    """Sufficient statistics for RMS distances on the steps actually executed."""
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != 7 or not len(first):
        raise ValueError("Expected paired commands")
    a, b = first[:, :6], second[:, :6]
    d = (osc(a) - osc(b)) * 1000
    return {
        "n": len(a),
        "raw_ss": float(np.square(a - b).sum()),
        "clipped_ss": float(np.square(np.clip(a, -1, 1) - np.clip(b, -1, 1)).sum()),
        "mm_ss": float(np.square(d[:, :3]).sum()),
        "mrad_ss": float(np.square(d[:, 3:]).sum()),
        "sign_changes": int(np.count_nonzero(np.sign(first[:, 6]) != np.sign(second[:, 6]))),
    }


def measurements(arm, z, j):
    from aefd.eval.privileged.rollout import transfer

    n = len(z["measured"]) - 1 - j * 5
    actual = executed(z["actions"], n)
    stats = clipping(actual, z.get("osc_commands"))
    comparisons = []

    def compare(base, intervention, x, y):
        for segment, start in (("all", 0), ("later", 5)):
            if n > start:
                comparisons.append(
                    {
                        "segment": segment,
                        "baseline": base,
                        "intervention": intervention,
                        **distance(x[start:], y[start:]),
                    }
                )

    if arm in ("Absolute", "Delta", "Own Clean"):
        same_state = executed(z["candidates"][:, 0, :, 7:], n)
        if not np.array_equal(same_state[:, 6], actual[:, 6]):
            raise ValueError("Gripper did not come from U")
        compare("Redraw", arm, same_state, actual)
    if arm in ("Absolute", "Delta"):
        alternatives = [executed(transfer(view, z["candidates"])[1], n) for view in ("redraw_absolute", "redraw_delta")]
        if not np.array_equal(actual, alternatives[int(arm == "Delta")]):
            raise ValueError("Different transferred motion")
        compare("Absolute", "Delta", *alternatives)
    return actual, stats, comparisons


def extract(root, docs, split, rows):
    """Attach physical control measurements to the outcome table already verified by collect."""
    from aefd.eval.privileged.audit import validate
    from aefd.eval.privileged.rollout import raw_file, result_file
    from aefd.eval.privileged.run import directory

    manifest = {r["uid"]: r for r in read(docs / "manifest.csv") if r["split"] == split}
    commands, distances = [], []
    for row in rows:
        uid, j = row["uid"], int(row["branch"])
        item = manifest[uid]
        key = {"uid": uid, "branch": j, "original_success": row["original_success"]}
        first = {}
        for name, arm in ARMS.items():
            model, view = arm.split("_", 1)
            folder = directory(root, "e2", split, SEED, model, view)
            outcome = json.loads(result_file(folder, item, j).read_text())
            if (
                outcome["branch"] != j
                or outcome["seed"] != SEED
                or outcome["model"] != model
                or outcome["view"] != view
                or int(row[arm]) != outcome["success"]
                or int(row[arm + "_steps"]) != outcome["steps"]
            ):
                raise ValueError(f"Different source for {uid} j={j} {arm}")
            with np.load(raw_file(folder, item, j)) as f:
                z = dict(f)
            validate(item, outcome, z)
            actual, counts, paired = measurements(name, z, j)
            first[name] = actual[:5]
            commands.append({**key, "arm": name, "success": row[arm], **counts})
            distances.extend({**key, "states": name, **pair} for pair in paired)
        for a, b in PAIRS:
            steps = min(len(first[a]), len(first[b]))
            distances.append(
                {
                    **key,
                    "states": "shared",
                    "segment": "first",
                    "baseline": a,
                    "intervention": b,
                    **distance(first[a][:steps], first[b][:steps]),
                }
            )
    return commands, distances


def outcome_rows(branches, commands, split, outcomes=None):
    """Reconstruct all six columns from the issued commands, even before the larger E2 table is ready."""
    by_branch = {}
    for r in branches:
        key = r["uid"], r["branch"]
        if key in by_branch:
            raise ValueError("Repeated branch")
        by_branch[key] = {"split": split, "seed": str(SEED), **r}
    for c in commands:
        r = by_branch[c["uid"], c["branch"]]
        arm = ARMS[c["arm"]]
        if arm in r or c["success"] not in {"0", "1"} or c["original_success"] != r["original_success"]:
            raise ValueError("Inconsistent branch or outcome")
        steps = int(c["steps"])
        if steps <= 0 or int(c["decisions"]) != (steps + 4) // 5:
            raise ValueError("Inconsistent number of steps")
        r[arm] = c["success"]
        r[arm + "_steps"] = str(steps + 5 * int(r["branch"]))
    if len(commands) != len(branches) * len(ARMS):
        raise ValueError("Missing continuation")
    rows = list(by_branch.values())
    if outcomes is not None:
        for r, s in zip(rows, outcomes, strict=True):
            if any(s[k] != v for k, v in r.items()) or s["fm30_p"] != r["original_success"]:
                raise ValueError("Outcomes differ from E2")
    return rows


def contrast(sample, subset, pairs):
    original = sample[0]["original_success"]
    task = Clusters(sample, population=False)
    history = Clusters([dict(r, task=r["uid"]) for r in sample], population=False)
    for a, b in pairs:
        x, y = (np.array([int(r[ARMS[name]]) for r in sample]) for name in (a, b))
        sensitivity = history.estimate(y - x)
        yield {
            "original_success": original,
            "subset": subset,
            "baseline": a,
            "intervention": b,
            "histories": history.clusters,
            "baseline_success": int(x.sum()),
            "success": int(y.sum()),
            "history_lo": sensitivity["lo"],
            "history_hi": sensitivity["hi"],
            **task.pair(x, y),
            **branch_sensitivity(sample, x, y),
        }


def contrasts(rows, audit):
    failures = [r for r in rows if r["original_success"] == "0"]
    controls = [r for r in rows if r["original_success"] == "1"]
    matches = {r["match_to"] for r in controls}
    matched = [r for r in failures if r["uid"] in matches]
    if len(matched) != len(controls) or len(matches) != len({r["uid"] for r in controls}):
        raise ValueError("Unpaired or duplicated control history")
    for sample in (failures, controls):
        yield from contrast(sample, "all", PAIRS)
    # Every retained successful history already has its matched failure.
    if len(failures) != len(matched):
        yield from contrast(matched, "matched", PAIRS)
    if audit:
        initial = {
            (r["uid"], r["branch"]): r["success"]
            for r in audit
            if r["view"] == "redraw_motion" and r["round"] == "initial"
        }
        revised = [
            dict(r, fm30_redraw_motion=initial.get((r["uid"], r["branch"]), r["fm30_redraw_motion"])) for r in failures
        ]
        if revised == failures:
            raise ValueError("Missing recorded wrist sensitivity")
        yield from contrast(revised, "initial wrist", [pair for pair in PAIRS if "Own Clean" in pair])


def groups(rows, keys):
    grouped = defaultdict(list)
    for r in rows:
        for stratum in ("all", r["original_success"]):
            grouped[(stratum, *(r[k] for k in keys))].append(r)
    for (original, *values), group in grouped.items():
        yield {"original_success": original, **dict(zip(keys, values, strict=True)), "branches": len(group)}, group


def task_counts(rows):
    """A task can contribute camera and sensor branches. Keep them together as in the bootstrap."""
    for header, group in groups(rows, ("suite", "task")):
        if header["original_success"] != "all":
            yield {
                **header,
                "histories": len({r["uid"] for r in group}),
                "camera_branches": sum(r["track"] == "camera" for r in group),
                **{key: sum(int(r[key]) for r in group) for key in ARMS.values()},
            }


def saturation(commands):
    counts = ("steps", "decisions", "osc_recorded", "outside_coordinates", "outside_steps", "outside_decisions")
    for header, group in groups(commands, ("arm",)):
        sums = {k: sum(int(r[k]) for r in group) for k in counts}
        outside = sums["outside_coordinates"]
        peak = max(float(r["max_abs"]) for r in group)
        yield {
            **header,
            **sums,
            "histories": len({r["uid"] for r in group}),
            "osc_recorded_steps": sum(int(r["steps"]) for r in group if int(r["osc_recorded"])),
            "outside_histories": len({r["uid"] for r in group if int(r["outside_steps"]) > 0}),
            "outside_branches": sum(int(r["outside_steps"]) > 0 for r in group),
            "outside_decisions_pct": 100 * sums["outside_decisions"] / sums["decisions"],
            "outside_steps_pct": 100 * sums["outside_steps"] / sums["steps"],
            "excess_mean_if_outside": sum(float(r["outside_sum"]) for r in group) / outside if outside else None,
            "max_excess": max(0.0, peak - 1),
            "max_abs": peak,
        }


def validate_distances(counts, distances):
    """Require every branch, pairing and time window, including the actual termination step."""
    lengths = defaultdict(dict)
    for r in counts:
        lengths[r["uid"], r["branch"], r["original_success"]][r["arm"]] = int(r["steps"])
    expected = {}
    for key, steps in lengths.items():
        for a, b in PAIRS:
            expected[*key, "shared", "first", a, b] = min(5, steps[a], steps[b])
        for state in ("Delta", "Absolute", "Own Clean"):
            for segment, start in (("all", 0), ("later", 5)):
                n = steps[state] - start
                if n > 0:
                    expected[*key, state, segment, "Redraw", state] = n
                    if state != "Own Clean":
                        expected[*key, state, segment, "Absolute", "Delta"] = n
    for r in distances:
        keys = ("uid", "branch", "original_success", "states", "segment", "baseline", "intervention")
        if expected.pop(tuple(r[k] for k in keys), None) != int(r["n"]):
            raise ValueError("Unexpected distance or duration")
        if r["states"] != "shared" and int(r["sign_changes"]):
            raise ValueError("Movement intervention changed the gripper")
    if expected:
        raise ValueError("Missing distance")


def rms(distances):
    for header, group in groups(distances, ("states", "segment", "baseline", "intervention")):
        n = sum(int(r["n"]) for r in group)
        sums = {k: sum(float(r[k + "_ss"]) for r in group) for k in ("raw", "clipped", "mm", "mrad")}
        yield {
            **header,
            "steps": n,
            **{k + "_rms": np.sqrt(v / n) for k, v in sums.items()},
            "retained_squared_pct": 100 * sums["clipped"] / sums["raw"] if sums["raw"] else None,
            "sign_changes": sum(int(r["sign_changes"]) for r in group),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--root", type=Path, help="Export from the raw traces first. Omit to rebuild from CSVs.")
    parser.add_argument("--outcomes", type=Path, help="E2 table verified by collect. Required for extraction.")
    parser.add_argument("--split", choices=("primary", "reserve"), default="primary")
    args = parser.parse_args()
    reserve = args.split == "reserve"
    prefix = "e3_reserve_" if reserve else "e3_"
    commands = args.docs / (prefix + "commands.csv")
    distances = args.docs / (prefix + "distances.csv")
    branches = load_csv(args.docs / ("branches_reserve.csv" if reserve else "branches.csv"))
    outcomes = load_csv(args.outcomes) if args.outcomes else None
    if args.root:
        if outcomes is None:
            parser.error("--root requires --outcomes")
        counts, pairs = extract(args.root, args.docs, args.split, outcomes)
        write_csv(commands, counts)
        write_csv(distances, pairs)
    counts = load_csv(commands)
    rows = outcome_rows(branches, counts, args.split, outcomes)
    pairs = load_csv(distances)
    validate_distances(counts, pairs)
    archive = args.docs / "channel_replay.csv"
    audit = load_csv(archive) if archive.exists() and not reserve else None
    for name, data in (
        ("paired", contrasts(rows, audit)),
        ("tasks", task_counts(rows)),
        ("clipping", saturation(counts)),
        ("rms", rms(pairs)),
    ):
        write_csv(args.docs / (prefix + name + ".csv"), rounded(data))


if __name__ == "__main__":
    main()
