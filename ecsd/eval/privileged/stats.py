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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--label", default="e1")
    parser.add_argument("outcomes", nargs="+", type=Path)
    args = parser.parse_args()
    rows, arms = records(read(args.docs / "manifest.csv"), args.outcomes)
    rates, paired = e1(rows, arms)
    write_csv(args.docs / f"{args.label}_rates.csv", rates)
    write_csv(args.docs / f"{args.label}_paired.csv", paired)


if __name__ == "__main__":
    main()
