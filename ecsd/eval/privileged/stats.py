"""Paired success differences with whole-task resampling. Only NumPy and the published CSVs are needed."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import SEED, TEXT_STUDIES, read, registry_files, write_csv

REPS = 20000
POPULATION = 10030


def load_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def ratio(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def interval(x):
    finite = x[np.isfinite(x)]
    if not len(finite):
        return (None, None)
    return tuple(np.percentile(finite, [2.5, 97.5]))


def rounded(rows):
    return [
        {k: round(float(v), 6) if isinstance(v, float | np.floating) else v for k, v in row.items()} for row in rows
    ]


class Clusters:
    """Row 0 is the point estimate. Subsequent rows resample all variants of each task together."""

    def __init__(self, rows, *, population: bool, reps=REPS):
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[r["suite"], r["task"]].append(i)
        self.clusters = len(groups)
        self.index = np.zeros(len(rows), dtype=np.int64)
        self.weights = np.ones(len(rows), dtype=float)
        self.scale = None
        suites = defaultdict(list)
        for n, ((suite, _), ii) in enumerate(sorted(groups.items())):
            self.index[ii] = n
            suites[suite if population else "pooled"].append(n)
        if population:
            sizes = Counter((r["track"], r["suite"], r["task"]) for r in rows)
            self.weights = np.array([r["population"] / sizes[r["track"], r["suite"], r["task"]] for r in rows])
            self.scale = self.weights.sum() / POPULATION
        rng = np.random.default_rng(SEED)
        self.counts = np.ones((reps + 1, self.clusters))
        for ids in suites.values():
            n = len(ids)
            self.counts[1:, ids] = rng.multinomial(n, np.ones(n) / n, size=reps)
        self.denom = self.total(np.ones(len(rows)))

    def total(self, x):
        return self.counts @ np.bincount(self.index, weights=self.weights * x)

    def mean(self, x):
        return self.total(x) / self.denom

    def estimate(self, x):
        scores = self.mean(x) * 100
        lo, hi = interval(scores[1:])
        return {"pp": scores[0], "lo": lo, "hi": hi}

    def rate(self, x):
        avg = self.mean(x)
        lo, hi = interval(100 * avg[1:])
        out = {
            "n": len(x),
            "tasks": self.clusters,
            "successes": int(x.sum()),
            "success_pct": 100 * avg[0],
            "lo": lo,
            "hi": hi,
        }
        if self.scale is not None:
            headroom = self.scale * 100 * (1 - avg)
            out.update(estimated_failures=self.denom[0] * (1 - avg[0]), all_headroom_pp=headroom[0])
            out["all_headroom_lo"], out["all_headroom_hi"] = interval(headroom[1:])
        return out

    def pair(self, a, b):
        """b minus a. Keep all four cells. A missing conditioning denominator stays undefined."""
        a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
        both, win, loss, neither = a * b, (1 - a) * b, a * (1 - b), (1 - a) * (1 - b)
        delta = b - a
        changes = np.bincount(self.index, weights=self.weights * delta)
        out = {
            "n": len(a),
            "tasks": self.clusters,
            "both": int(both.sum()),
            "win": int(win.sum()),
            "loss": int(loss.sum()),
            "neither": int(neither.sum()),
            "positive_tasks": int((changes > 1e-9).sum()),
            "negative_tasks": int((changes < -1e-9).sum()),
            **self.estimate(delta),
        }
        for key, num, den in (("rescue", win, 1 - a), ("harm", loss, a)):
            conditional = 100 * ratio(self.total(num), self.total(den))
            out[key + "_pct"] = conditional[0] if np.isfinite(conditional[0]) else None
            out[key + "_lo"], out[key + "_hi"] = interval(conditional[1:])
        if self.scale is not None:
            out["all_delta_pp"] = out["pp"] * self.scale
            out["estimated_wins"] = self.weights @ win
            out["estimated_losses"] = self.weights @ loss
        return out


def comparisons(arms):
    for left, right in (
        ("fm10_p", "sd10_p"),
        ("fm20_p", "sd20_p"),
        ("fm30_p", "sd30_p"),
        ("fm10_c", "sd10_c"),
        ("fm20_c", "sd20_c"),
        ("fm30_c", "sd30_c"),
        ("fm30_p", "released_p"),
        ("fm30_c", "released_c"),
        ("fm20_p", "released_p"),
        ("fm20_c", "released_c"),
        ("fm30_p", "fm20_c"),
        ("fm20_p", "fm30_p"),
        ("sd20_p", "sd30_p"),
        ("fm20_c", "fm30_c"),
        ("sd20_c", "sd30_c"),
        ("fm20_p", "fm20_text"),
        ("fm20_p", "fm20_both"),
        ("fm20_c", "fm20_both"),
        ("fm20_text", "fm20_both"),
        ("fm20_text", "fm30_text"),
        ("fm20_both", "fm30_both"),
        ("fm30_p", "fm30_text"),
        ("fm30_c", "fm30_both"),
        ("fm30_text", "fm30_both"),
        ("fm30_p", "fm30_both"),
        ("fm30_p", "fm30_redraw"),
        ("fm30_p", "fm30_retrieved"),
        ("fm30_retrieved", "fm30_c"),
        ("fm30_p", "fm30_choice"),
        ("fm30_retrieved", "fm30_choice"),
        ("fm30_choice", "fm30_c"),
        ("fm30_p", "fm30_other"),
        ("fm30_other", "fm30_choice"),
        ("fm30_other", "fm30_c"),
        ("sd30_p", "sd30_retrieved"),
        ("sd30_retrieved", "sd30_c"),
        ("sd30_retrieved", "sd30_choice"),
        ("fm30_retrieved", "sd30_retrieved"),
        ("sd30_p", "sd30_choice"),
        ("sd30_choice", "sd30_c"),
        ("fm30_choice", "sd30_choice"),
        ("fm30_redraw", "fm30_redraw_c"),
        ("fm30_c", "fm30_redraw_c"),
        ("fm30_p", "fm30_swing"),
        ("fm30_p", "fm30_twist"),
        ("fm30_twist", "fm30_c"),
        ("fm30_swing", "fm30_c"),
        ("fm30_p", "fm30_early"),
        ("fm30_p", "fm30_late"),
        ("fm30_early", "fm30_c"),
        ("fm30_late", "fm30_c"),
        ("fm30_early", "fm30_late"),
    ):
        if left in arms and right in arms:
            yield left, right
    for arm in arms:
        if arm.endswith("_p") and arm[:-1] + "c" in arms:
            yield arm, arm[:-1] + "c"


def e1(rows, arms):
    rates, paired = [], []
    tracks = sorted({r["track"] for r in rows})
    for track in [*tracks, "combined"] if len(tracks) > 1 else tracks:
        block = [r for r in rows if track == "combined" or r["track"] == track]
        if not block:
            continue
        design = Clusters(block, population=True)
        data = {key: np.array([int(r[key]) for r in block]) for key in arms}
        for arm, x in data.items():
            if not np.isin(x, [0, 1]).all():
                raise ValueError(f"Nonbinary outcome {arm}")
            rates.append({"track": track, "arm": arm, **design.rate(x)})
        for a, b in comparisons(arms):
            paired.append({"track": track, "baseline": a, "intervention": b, **design.pair(data[a], data[b])})
        if {"fm30_p", "fm30_text", "fm30_c", "fm30_both"} <= set(data):
            delta = (data["fm30_both"] - data["fm30_text"]) - (data["fm30_c"] - data["fm30_p"])
            paired.append(
                {
                    "track": track,
                    "baseline": "image_with_descriptor",
                    "intervention": "image_without_descriptor",
                    "n": len(delta),
                    "tasks": design.clusters,
                    **design.estimate(delta),
                }
            )
    return rounded(rates), rounded(paired)


def records(manifest, outcomes):
    """Join one or more complete E1 blocks. Only pool arms present in every block."""
    allrows = []
    arms = None
    for path in outcomes:
        rows = load_csv(path)
        split, seed = rows[0]["split"], rows[0]["seed"]
        group = {row["uid"]: row for row in manifest if row["split"] == split}
        if (
            len(group) != len(rows)
            or set(group) != {r["uid"] for r in rows}
            or any(r["split"] != split or r["seed"] != seed for r in rows)
        ):
            raise ValueError(f"Unpaired or incomplete block {path}")
        block = [k for k in rows[0] if k + "_steps" in rows[0]]
        arms = block if arms is None else [k for k in arms if k in block]
        allrows.extend({**group[r["uid"]], **r} for r in rows)
    if len({(r["seed"], r["uid"]) for r in allrows}) != len(allrows):
        raise ValueError("Repeated seed and episode")
    if not arms:
        raise ValueError("No common arms")
    return allrows, arms


def repeats(rows, arms):
    blocks = defaultdict(dict)
    for r in rows:
        blocks[r["seed"]][r["uid"]] = r
    if len(blocks) != 2 or len({r["split"] for r in rows}) != 1:
        raise ValueError("Expected two seeds of one split")
    x, y = blocks.values()
    if set(x) != set(y) or len(x) + len(y) != len(rows):
        raise ValueError("Different or duplicated IDs")
    tracks = sorted({r["track"] for r in rows})
    for track in [*tracks, "combined"] if len(tracks) > 1 else tracks:
        uids = [uid for uid in x if track == "combined" or x[uid]["track"] == track]
        design = Clusters([x[uid] for uid in uids], population=True)
        yield track, design, {k: np.array([[int(block[i][k]) for i in uids] for block in (x, y)]) for k in arms}


def reproducibility(rows, arms):
    """Estimate the second moment of ID-specific success gaps with independent evaluations."""
    summary = []
    for track, design, values_by_arm in repeats(rows, arms):
        for base, treatment in comparisons(arms):
            a, b = values_by_arm[treatment] - values_by_arm[base]
            product = a * b
            result = {
                "track": track,
                "baseline": base,
                "intervention": treatment,
                "ids": len(a),
                "tasks": design.clusters,
                "changed_first": int(np.count_nonzero(a)),
                "changed_second": int(np.count_nonzero(b)),
                "both_win": int(((a == 1) & (b == 1)).sum()),
                "both_loss": int(((a == -1) & (b == -1)).sum()),
                "opposite": int((product < 0).sum()),
            }
            for name, score in (
                ("signed", (a + b) / 2),
                ("discordance", (a * a + b * b) / 2),
                ("second_moment", product),
                ("conditional_variance", (a - b) ** 2 / 2),
                ("win_on_other_seed", ((a > 0) * b + (b > 0) * a) / 2),
            ):
                values = design.mean(score)
                result[name] = values[0]
                result[name + "_lo"], result[name + "_hi"] = interval(values[1:])
            summary.append(result)
    return rounded(summary)


def transfer_between_seeds(rows, arms):
    """Do the IDs benefiting from clean input also benefit from changing checkpoints on an independent draw?"""
    result = []
    for track, design, values in repeats(rows, arms):
        for step, other in (("20", "30"), ("30", "20")):
            p, c = "fm" + step + "_p", "fm" + step + "_c"
            if not {p, c} <= values.keys():
                continue
            a, b = values[c] - values[p]
            for base, alternative in (
                (p, c),
                (p, "sd" + step + "_p"),
                (c, "sd" + step + "_c"),
                (p, "fm" + other + "_p"),
                (c, "fm" + other + "_c"),
            ):
                if alternative not in values:
                    continue
                m, n = values[alternative] - values[base]
                header = {
                    "track": track,
                    "anchor": p,
                    "clean": c,
                    "baseline": base,
                    "alternative": alternative,
                    "ids": len(a),
                    "tasks": design.clusters,
                }
                for measure, score in (
                    ("same_draw", (a * m + b * n) / 2),
                    ("cross_draw", (a * n + b * m) / 2),
                    ("on_clean_wins", ((a > 0) * n + (b > 0) * m) / 2),
                    ("on_clean_losses", ((a < 0) * n + (b < 0) * m) / 2),
                ):
                    scores = design.mean(score)
                    lo, hi = interval(scores[1:])
                    result.append({**header, "measure": measure, "mean": scores[0], "lo": lo, "hi": hi})
    return rounded(result)


def branch_sensitivity(rows, before, after):
    """Count distinct source histories and check the importance of any one base task."""
    wins, losses = set(), set()
    tasks = defaultdict(list)
    for row, a, b in zip(rows, before, after, strict=True):
        source = (row["seed"], row["uid"])
        if a < b:
            wins.add(source)
        elif a > b:
            losses.add(source)
        tasks[row["suite"], row["task"]].append(int(b) - int(a))
    total = sum(map(sum, tasks.values()))
    net = [100 * (total - sum(d)) / (len(rows) - len(d)) for d in tasks.values() if len(rows) > len(d)]
    return {
        "episodes_won": len(wins),
        "episodes_lost": len(losses),
        "episodes_both_directions": len(wins & losses),
        "delete_one_task_min_pp": min(net, default=None),
        "delete_one_task_max_pp": max(net, default=None),
    }


def matched_histories(rows):
    """Give a matched failure and its successful control equal weight, averaging within history first."""
    pairs = defaultdict(lambda: ([], []))
    parents = {}
    for r in rows:
        key = r["split"], r["seed"], r["match_to"]
        member = r["split"], r["seed"], r["uid"]
        group = int(r["original_success"])
        if group != int(r["uid"] != r["match_to"]) or parents.setdefault(member, key) != key:
            raise ValueError("Inconsistent control assignment")
        pairs[key][group].append(r)
    full = []
    for fail, control in pairs.values():
        allrows = fail + control
        if (
            not fail
            or len({(r["track"], r["suite"], r["task"]) for r in allrows}) != 1
            or len({r["uid"] for r in control}) > 1
        ):
            raise ValueError("Not a pair of histories in the same task")
        if control:
            full.append((fail, control))
    if not full:
        return
    treatments = [
        k
        for k in rows[0]
        if k.endswith("_steps") and "_redraw" in k and k != "fm30_redraw_steps" and all(k in r for r in rows)
    ]
    for track in ("camera", "sensor", "combined"):
        block = [pair for pair in full if track == "combined" or pair[0][0]["track"] == track]
        if not block:
            continue
        design = Clusters([fail[0] for fail, _ in block], population=False)
        for steps in treatments:
            arm = steps.removesuffix("_steps")
            output = {
                "track": track,
                "pairs": len(block),
                "tasks": design.clusters,
                "baseline": "fm30_redraw",
                "intervention": arm,
            }
            values = []
            for label, histories in zip(("failure", "control"), zip(*block, strict=True), strict=True):
                changes = [[int(r[arm]) - int(r["fm30_redraw"]) for r in history] for history in histories]
                values.append(np.array([np.mean(x) for x in changes]))
                output[label + "_win"] = sum(x.count(1) for x in changes)
                output[label + "_loss"] = sum(x.count(-1) for x in changes)
                output.update({label + "_" + k: v for k, v in design.estimate(values[-1]).items()})
            output.update({"difference_" + k: v for k, v in design.estimate(values[0] - values[1]).items()})
            yield output


def e2(paths):
    """Describe the selected sample separately for failures and matched successful controls."""
    arms = None
    rows = []
    for path in paths:
        block = load_csv(path)
        keys = [k for k in block[0] if k + "_steps" in block[0]]
        arms = keys if arms is None else [k for k in arms if k in keys]
        rows.extend(block)
    if len({(r["uid"], r["seed"], r["branch"]) for r in rows}) != len(rows):
        raise ValueError("Repeated branch")
    if not arms or "fm30_p" not in arms or any(r["fm30_p"] != r["original_success"] for r in rows):
        raise ValueError("Control continuation did not reproduce its source")
    rates, paired = [], []
    extra = [
        ("fm30_redraw", "fm30_redraw_flow_front"),
        ("fm30_redraw", "fm30_redraw_flow_back"),
        ("fm30_redraw", "fm30_redraw_flow_physical"),
        ("fm30_redraw_flow_back", "fm30_redraw_flow_front"),
        ("fm30_redraw_flow_front", "fm30_redraw_flow_physical"),
        ("fm30_redraw_flow_back", "fm30_redraw_flow_physical"),
        ("fm30_redraw_flow_physical", "fm30_redraw_c"),
        ("fm30_redraw_flow_front", "fm30_redraw_c"),
        ("fm30_redraw_flow_back", "fm30_redraw_c"),
        ("fm30_redraw", "fm30_redraw_delta"),
        ("fm30_redraw", "fm30_redraw_absolute"),
        ("fm30_redraw_motion", "fm30_redraw_delta"),
        ("fm30_redraw_motion", "fm30_redraw_absolute"),
        ("fm30_redraw_c", "fm30_redraw_delta"),
        ("fm30_redraw_c", "fm30_redraw_absolute"),
        ("fm30_redraw_delta", "fm30_redraw_absolute"),
        ("fm30_redraw_absolute", "fm20_redraw_c"),
        ("fm30_redraw_delta", "fm20_redraw_c"),
        ("fm30_redraw", "fm30_redraw_text"),
        ("fm30_redraw_c", "fm30_redraw_both"),
        ("fm30_redraw_text", "fm30_redraw_both"),
        ("fm30_redraw", "fm30_redraw_both"),
        ("fm20_redraw", "fm20_redraw_c"),
        ("released_redraw", "released_redraw_c"),
        ("fm30_redraw", "fm20_redraw"),
        ("fm30_redraw", "fm20_redraw_c"),
        ("fm30_redraw_c", "fm20_redraw_c"),
        ("fm30_redraw", "released_redraw"),
        ("fm30_redraw", "released_redraw_c"),
        ("fm30_redraw_c", "released_redraw_c"),
        ("fm20_redraw_c", "released_redraw_c"),
        ("fm30_p", "fm30_motion"),
        ("fm30_p", "fm30_grip"),
        ("fm30_motion", "fm30_c"),
        ("fm30_grip", "fm30_c"),
        ("fm30_redraw", "fm30_redraw_motion"),
        ("fm30_redraw", "fm30_redraw_grip"),
        ("fm30_redraw_grip", "fm30_redraw_motion"),
        ("fm30_redraw_motion", "fm30_redraw_c"),
        ("fm30_redraw_grip", "fm30_redraw_c"),
        ("fm30_p", "fm30_one"),
        ("fm30_one", "fm30_c"),
        ("fm30_p", "fm30_delayed"),
        ("fm30_delayed", "fm30_c"),
        ("fm30_redraw", "fm30_redraw_one"),
        ("fm30_redraw_one", "fm30_redraw_c"),
        ("fm30_redraw", "fm30_redraw_delayed"),
        ("fm30_redraw_one", "fm30_redraw_delayed"),
        ("fm30_redraw_delayed", "fm30_redraw_c"),
        ("fm30_redraw", "fm30_c"),
        ("fm30_redraw", "fm30_one"),
        ("fm30_redraw", "released_c"),
        ("fm30_redraw", "released_p"),
    ]
    for track in ("camera", "sensor", "combined"):
        for original in ("0", "1"):
            sample = [
                r for r in rows if r["original_success"] == original and (track == "combined" or r["track"] == track)
            ]
            if not sample:
                continue
            header = {
                "track": track,
                "original_success": int(original),
                "episodes": len({(r["seed"], r["uid"]) for r in sample}),
            }
            design = Clusters(sample, population=False)
            data = {key: np.array([int(r[key]) for r in sample]) for key in arms}
            for arm, x in data.items():
                elapsed = np.array([int(r[arm + "_steps"]) - int(r["branch"]) * 5 for r in sample]) * 0.05
                rates.append(
                    {
                        **header,
                        "arm": arm,
                        **design.rate(x),
                        "median_success_s": np.median(elapsed[x == 1]) if x.any() else None,
                        "mean_capped_s": elapsed.mean(),
                    }
                )
            for a, b in [*comparisons(arms), *extra]:
                if a in arms and b in arms:
                    paired.append(
                        {
                            **header,
                            "baseline": a,
                            "intervention": b,
                            **design.pair(data[a], data[b]),
                            **branch_sensitivity(sample, data[a], data[b]),
                        }
                    )
    return rounded(rates), rounded(paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--label", default="e1")
    parser.add_argument("--branches", action="store_true")
    parser.add_argument("--camera-only", action="store_true")
    parser.add_argument("--repeats", action="store_true")
    parser.add_argument("--study", default="e1", choices=("e1", *TEXT_STUDIES))
    parser.add_argument("outcomes", nargs="+", type=Path)
    args = parser.parse_args()
    if args.branches:
        rates, paired = e2(args.outcomes)
        matched = list(matched_histories([r for path in args.outcomes for r in load_csv(path)]))
        if matched:
            write_csv(args.docs / f"{args.label}_matched.csv", rounded(matched))
    else:
        manifest = read(args.docs / registry_files(args.study)[0])
        if args.camera_only:
            manifest = [r for r in manifest if r["track"] == "camera"]
        rows, arms = records(manifest, args.outcomes)
        rates, paired = e1(rows, arms)
        if args.repeats:
            write_csv(args.docs / f"{args.label}_repeats.csv", reproducibility(rows, arms))
            if paired_effects := transfer_between_seeds(rows, arms):
                write_csv(args.docs / f"{args.label}_transfer.csv", paired_effects)
    write_csv(args.docs / f"{args.label}_rates.csv", rates)
    write_csv(args.docs / f"{args.label}_paired.csv", paired)


if __name__ == "__main__":
    main()
