"""Paired success differences with whole-task resampling. Only NumPy and the published CSVs are needed."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import SEED, read, write_csv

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
        ("fm30_c", "sd30_c"),
        ("fm30_p", "released_p"),
        ("fm30_c", "released_c"),
        ("fm20_p", "fm30_p"),
        ("sd20_p", "sd30_p"),
        ("fm30_p", "fm30_text"),
        ("fm30_c", "fm30_both"),
        ("fm30_text", "fm30_both"),
        ("fm30_p", "fm30_both"),
        ("fm30_p", "fm30_redraw"),
        ("fm30_p", "fm30_one"),
        ("fm30_one", "fm30_c"),
    ):
        if left in arms and right in arms:
            yield left, right
    for arm in arms:
        if arm.endswith("_p") and arm[:-1] + "c" in arms:
            yield arm, arm[:-1] + "c"


def e1(rows, arms):
    rates, paired = [], []
    for track in ("camera", "sensor", "combined"):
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
        if not rows:
            raise ValueError(f"Empty outcome block {path}")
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


def branch_records(manifest, outcomes, selection):
    """Join complete E2 continuations against the frozen, outcome-conditioned selection.

    An episode can contribute two related branch states. Keep both, reject missing
    continuations, and validate selection metadata before computing any success rate.
    The same selection may be repeated under another evaluation seed only when the
    recorded FM control still reproduces its original outcome.
    """
    selected = load_csv(selection)
    if not selected:
        raise ValueError("Empty branch selection")
    indexed = {r["uid"]: r for r in manifest}
    expected = {}
    for row in selected:
        uid = row["uid"]
        if uid not in indexed:
            raise ValueError(f"Unknown selected episode {uid}")
        item = indexed[uid]
        branch, replans, success = (int(row[k]) for k in ("branch", "replans", "original_success"))
        if not 0 <= branch < replans or success not in (0, 1):
            raise ValueError(f"Invalid branch selection for {uid}")
        if any(row[k] != item[k] for k in ("suite", "task", "track")):
            raise ValueError(f"Branch selection metadata differs for {uid}")
        key = (uid, branch)
        if key in expected:
            raise ValueError(f"Repeated selected branch {key}")
        expected[key] = {**item, **row, "branch": branch, "replans": replans, "original_success": success}
    allrows, arms = [], None
    for path in outcomes:
        rows = load_csv(path)
        if not rows:
            raise ValueError(f"Empty outcome block {path}")
        split, seed = rows[0]["split"], rows[0]["seed"]
        group = {key: r for key, r in expected.items() if r["split"] == split}
        keys = [(r["uid"], int(r["branch"])) for r in rows]
        if (
            not group or len(group) != len(rows) or set(group) != set(keys)
            or any(r["split"] != split or r["seed"] != seed for r in rows)
        ):
            raise ValueError(f"Unpaired or incomplete branch block {path}")
        block = [k for k in rows[0] if k + "_steps" in rows[0]]
        if "fm30_p" not in block:
            raise ValueError("E2 requires the replayed fm30_p control")
        arms = block if arms is None else [k for k in arms if k in block]
        for key, row in zip(keys, rows, strict=True):
            reference = group[key]
            for field in ("suite", "task", "track", "match_to", "replans", "original_success"):
                if str(reference[field]) != row[field]:
                    raise ValueError(f"Branch selection metadata differs for {key}: {field}")
            if int(row["fm30_p"]) != reference["original_success"]:
                raise ValueError(f"Replay control outcome differs for {key}")
            for arm in block:
                if row[arm] not in ("0", "1"):
                    raise ValueError(f"Nonbinary outcome {arm}")
            allrows.append({**row, **reference, "seed": seed})
    if len({(r["seed"], r["uid"], r["branch"]) for r in allrows}) != len(allrows):
        raise ValueError("Repeated seed and branch")
    if not arms:
        raise ValueError("No common arms")
    return allrows, arms


def e2(rows, arms, *, reps=REPS):
    """Conditional branch outcomes; never population-weight or extrapolate to the benchmark.

    All branch states, repeated evaluation seeds and matched success controls from
    one base task stay in the same bootstrap cluster. Rates are over branch states,
    not independent episodes; report both denominators explicitly.
    """
    rates, paired = [], []
    for track in ("camera", "sensor", "combined"):
        for cohort, original_success in (("original_failures", 0), ("matched_successes", 1)):
            block = [r for r in rows if (track == "combined" or r["track"] == track)
                     and int(r["original_success"]) == original_success]
            if not block:
                continue
            design = Clusters(block, population=False, reps=reps)
            data = {arm: np.array([int(r[arm]) for r in block]) for arm in arms}
            if any(not np.isin(x, [0, 1]).all() for x in data.values()):
                raise ValueError("Nonbinary branch outcome")
            scope = {
                "track": track, "cohort": cohort, "unit": "branch_state",
                "episodes": len({(r["seed"], r["uid"]) for r in block}),
                "unique_episodes": len({r["uid"] for r in block}),
                "eval_seeds": len({r["seed"] for r in block}),
            }
            for arm, x in data.items():
                rates.append({**scope, "arm": arm, **design.rate(x)})
            for a, b in comparisons(arms):
                paired.append({**scope, "baseline": a, "intervention": b, **design.pair(data[a], data[b])})
    return rounded(rates), rounded(paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--phase", choices=("e1", "e2"), default="e1")
    parser.add_argument("--branches", type=Path, help="frozen selection CSV, required for E2")
    parser.add_argument("--label", default=None)
    parser.add_argument("outcomes", nargs="+", type=Path)
    args = parser.parse_args()
    if (args.phase == "e2") != (args.branches is not None):
        parser.error("--branches is required for E2 and only used with --phase e2")
    manifest = read(args.docs / "manifest.csv")
    if args.phase == "e2":
        rows, arms = branch_records(manifest, args.outcomes, args.branches)
        rates, paired = e2(rows, arms)
    else:
        rows, arms = records(manifest, args.outcomes)
        rates, paired = e1(rows, arms)
    label = args.label or args.phase
    write_csv(args.docs / f"{label}_rates.csv", rates)
    if paired:
        write_csv(args.docs / f"{label}_paired.csv", paired)


if __name__ == "__main__":
    main()
