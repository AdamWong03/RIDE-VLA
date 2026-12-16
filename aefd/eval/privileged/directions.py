"""Compare mean changes in arm commands across draws, policies and replans, without fitting a mapping."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from aefd.eval.privileged.manifest import read, write_csv
from aefd.eval.privileged.stats import Clusters, interval, load_csv, ratio, rounded


def moments(x, y):
    """Squared means and inner product from different draws. Input shape (draw, step, channel)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape or x.ndim != 3 or len(x) < 2 or len(x) % 2 or not np.isfinite([x, y]).all():
        raise ValueError("Expected two finite arrays with the same even number of draws")
    n = len(x)

    def cross(a, b):
        # All off-diagonal products, including both orders of every draw pair.
        return (a.sum(0) * b.sum(0) - (a * b).sum(0)).mean() / (n * (n - 1))

    def cosine(a, b):
        u, v = a.mean(0), b.mean(0)
        denom = np.linalg.norm(u) * np.linalg.norm(v)
        return (u * v).sum() / denom if denom else np.nan

    a, b = np.split(x, 2)
    c, d = np.split(y, 2)
    return {
        "xx": cross(x, x),
        "yy": cross(y, y),
        "xy": cross(x, y),
        "split_cos": (cosine(a, d) + cosine(b, c)) / 2,
        "full_cos": cosine(x, y),
    }


def at_switch(current, previous):
    """The first index selects the probe draw, the second selects perturbed / clean."""
    if current.shape != previous.shape or current.shape[1:] != (2, 10, 6):
        raise ValueError("Incompatible consecutive observations")
    now = current[:, 1] - current[:, 0]
    then = previous[:, 1] - previous[:, 0]
    target = now[:, :5]
    yield "same", target, target
    yield "previous_same", then[:, 5:], then[:, 5:]
    yield "previous_tail", target, then[:, 5:]
    yield "previous_front", target, then[:, :5]
    yield "current_tail", target, now[:, 5:]
    for i, view in enumerate(("perturbed", "clean")):
        yield "previous_" + view, target, previous[:, i, 5:] - current[:, 0, :5]
    yield "perturbed_forecast", current[:, 0, :5], previous[:, 0, 5:]


def switches(root, docs, split):
    rows = [r for r in read(docs / "manifest.csv") if r["split"] == split]
    contact = load_csv(docs / f"touch_{split}.csv")
    expected = [r["uid"] for r in contact if int(r["step"] or 0) > 0]
    if [r["uid"] for r in rows] != [r["uid"] for r in contact]:
        raise ValueError("Unexpected contact manifest")
    with np.load(root / f"touch_{split}.npz") as f:
        if list(f["uid"]) != expected:
            raise ValueError("Incomplete adjacent-replan probes")
        values = f["outputs"].astype(float)
    if values.shape != (len(expected), 2, 8, 2, 10, 14):
        raise ValueError("Incompatible contact probes")
    index = {r["uid"]: r for r in rows}
    for uid, pair in zip(expected, values, strict=True):
        row = index[uid]
        for label, start in (("normalized", 0), ("command", 7)):
            for key, x, y in at_switch(*pair[..., start : start + 6]):
                yield row, label, key, x, y


def on_branches(root, docs):
    from aefd.eval.privileged.fields import path_for

    episodes = defaultdict(list)
    for row in load_csv(docs / "e2.csv"):
        moves = {}
        for model in ("fm30", "sd30", "fm20", "sd20", "released"):
            path = path_for(root, row["split"], int(row["seed"]), model, row["uid"], int(row["branch"]))
            with np.load(path) as f:
                p, c = [f["draw_" + v][:, :5, :6].astype(float) for v in ("p", "c")]
            if p.shape != (32, 5, 6) or c.shape != p.shape:
                raise ValueError("Incompatible branch probes")
            if model == "fm30":
                base = p
            moves[model] = c - p
            yield row, "normalized", "view_" + model, moves["fm30"], moves[model]
            if model != "fm30":
                yield row, "normalized", "to_" + model + "_p", moves["fm30"], p - base
        episodes[row["uid"]].append((int(row["branch"]), row, moves))
    for points in episodes.values():
        if len(points) != 2:
            raise ValueError("Two distinct branch points required")
        (a, _, early), (b, row, late) = sorted(points, key=lambda point: point[0])
        if a >= b:
            raise ValueError("Repeated branch")
        for m in late:
            yield row, "normalized", "earlier_" + m, late[m], early[m]


HALVES = np.array(list(combinations(range(8), 4)))
# The complements of lexicographically sorted 4-subsets occur in reverse order.
COMPLEMENTS = HALVES[::-1]


def projected_energy(x, y):
    """Energy of E[X] inside the direction of a four-draw mean of Y. Keep X draws independent."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != (8, 5, 6) or x.shape != y.shape:
        raise ValueError("Need eight probes of five six-channel commands")
    target, forecast = x[COMPLEMENTS], y[HALVES].mean(1)
    result = {}
    for key, groups in (("state", 1), ("step", 5)):
        # Each group may be rescaled independently, including a sign change.
        basis = forecast.reshape(len(HALVES), groups, -1)
        denom = np.linalg.norm(basis, axis=-1, keepdims=True)
        unit = np.divide(basis, denom, out=np.zeros_like(basis), where=denom > 0)
        projected = (target.reshape(len(HALVES), 4, groups, -1) * unit[:, None]).sum(axis=-1)
        energy = projected.sum(axis=1) ** 2 - (projected**2).sum(axis=1)
        result[key] = energy.sum(axis=-1).mean() / (4 * 3 * x[0].size)
    return result


def forecast_error(xx, yy, xy):
    """Split copy error into the part orthogonal to the forecast and its parallel remainder."""
    valid = (xx > 0) & (yy > 0)
    denominator = np.where(valid, xx * yy, np.nan)
    orthogonal = 100 * (1 - xy**2 / denominator)
    parallel = 100 * (yy - xy) ** 2 / denominator
    lo, hi = interval(orthogonal[1:])
    return {
        "orthogonal_pct": orthogonal[0] if valid[0] else None,
        "orthogonal_lo": lo,
        "orthogonal_hi": hi,
        "parallel_pct": parallel[0] if valid[0] else None,
    }


def summarize(records, *, population, details=None, forecasts=False):
    """Stack the state vectors. Ratios use pooled energies, raw medians give each row one vote."""
    cells = defaultdict(list)
    for row, units, key, x, y in records:
        measures = moments(x, y)
        if forecasts:
            measures.update(projected_energy(x, y))
        if details is not None:
            details.append(
                {
                    "uid": row["uid"],
                    "branch": row["branch"],
                    "track": row["track"],
                    "probe": key,
                    **{k: format(v, ".12g") if np.isfinite(v) else None for k, v in measures.items()},
                }
            )
        for track in (row["track"], "combined"):
            cells[track, units, key].append((row, measures))
    for (track, units, key), block in sorted(cells.items()):
        meta, data = zip(*block, strict=True)
        design = Clusters(meta, population=population)

        def values(k, data=data):
            return np.array([m[k] for m in data])

        xx, yy, xy = [design.total(values(k)) for k in ("xx", "yy", "xy")]
        explained = 100 * ratio(2 * xy - yy, xx)
        lo, hi = interval(explained[1:][xx[1:] > 0])
        energy, other, dot = xx[0], yy[0], xy[0]
        cos = values("split_cos")
        valid = np.isfinite(cos)
        # For identical inputs, only the disjoint-half agreement is informative.
        same = key in ("same", "previous_same", "view_fm30")
        residuals = {}
        if forecasts:
            residuals = forecast_error(xx, yy, xy)
            for group in ("state", "step"):
                outside = 100 * (1 - ratio(design.total(values(group)), xx))
                low, high = interval(outside[1:][xx[1:] > 0])
                residuals[group + "_outside_pct"] = outside[0] if energy > 0 else None
                residuals[group + "_outside_lo"] = low
                residuals[group + "_outside_hi"] = high
        yield {
            "track": track,
            "units": units,
            "probe": key,
            "n": len(meta),
            "tasks": design.clusters,
            "defined_cos": int(valid.sum()),
            "positive_cos": int((cos > 0).sum()),
            "median_split_cos": np.median(cos[valid]) if valid.any() else None,
            "median_full_cos": np.nanmedian(values("full_cos")) if valid.any() and not same else None,
            "target_energy": format(energy / design.denom[0], ".9g"),
            "size_ratio": other / energy if energy > 0 and not same else None,
            "projection": dot / energy if energy > 0 and not same else None,
            "pooled_cos": dot / np.sqrt(energy * other) if min(energy, other) > 0 and not same else None,
            "closer": int((2 * values("xy") > values("yy")).sum()) if not same else None,
            "reduction_pct": explained[0] if energy > 0 and not same else None,
            "lo": lo if not same else None,
            "hi": hi if not same else None,
            **residuals,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--docs", type=Path, required=True)
    p.add_argument("--study", choices=("e2", "primary", "reserve"), required=True)
    args = p.parse_args()
    branches = args.study == "e2"
    data = on_branches(args.root, args.docs) if branches else switches(args.root, args.docs, args.study)
    details = [] if branches else None
    summary = rounded(list(summarize(data, population=not branches, details=details, forecasts=not branches)))
    if details:
        write_csv(args.docs / "e2_inner_products.csv", details)
    write_csv(args.docs / (args.study + "_directions.csv"), summary)


if __name__ == "__main__":
    main()
