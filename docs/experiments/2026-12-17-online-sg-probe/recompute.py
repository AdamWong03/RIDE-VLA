"""Recompute the 30k paired estimates from episode_sums.csv, without policy weights.

The seven-channel columns are sums of row MSEs over examples in one source
episode. fm32 is the exception, with 32 channels. Each row in the CSV must
stay paired across all model predictions when resampling.
"""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DRAWS = 5000
SEED = 20261217


def load_sums():
    with (ROOT / "episode_sums.csv").open(newline="") as stream:
        reader = csv.reader(stream)
        names = next(reader)
        data = np.array(list(reader), dtype=np.float64)
    assert names[:2] == ["task", "n"]
    assert data.shape == (715, len(names))
    assert np.isfinite(data).all()
    assert (data >= 0).all()
    assert (data[:, 1] > 0).all()
    assert data[:, 1].sum() == 3072
    tasks, task_id = np.unique(data[:, 0], return_inverse=True)
    assert len(tasks) == 40
    return names[1:], data[:, 1:], task_id


def bootstrap(sums):
    """Draw entire clusters, preserving the number of examples per cluster."""
    rng = np.random.default_rng(SEED)
    totals = np.empty((DRAWS, sums.shape[1]))
    for start in range(0, DRAWS, 64):
        batch = totals[start : start + 64]
        indices = rng.integers(len(sums), size=(len(batch), len(sums)))
        batch[:] = sums[indices].sum(axis=1)
    return totals


def means(names, totals):
    columns = dict(zip(names, totals.T, strict=True))
    n = columns.pop("n")
    return {key: value / n for key, value in columns.items()}


def metrics(m):
    sd_avg = (m["tp"] + m["tn"]) / 2
    fm_avg = (m["ap"] + m["an"]) / 2
    sd_center = sd_avg - m["sd_gap"] / 4
    fm_center = fm_avg - m["fm_gap"] / 4
    return {
        "S(n) / S(p) - 1": m["sn"] / m["sp"] - 1,
        "T(p) / S(p) - 1": m["tp"] / m["sp"] - 1,
        "T(n) / S(p) - 1": m["tn"] / m["sp"] - 1,
        "T(n) / T(p) - 1": m["tn"] / m["tp"] - 1,
        "S(n) / T(n) - 1": m["sn"] / m["tn"] - 1,
        "AEFD vs AugFM student p": m["sp"] / m["fp"] - 1,
        "AEFD vs AugFM EMA p": m["tp"] / m["ap"] - 1,
        "EMA view gap change": m["sd_gap"] / m["fm_gap"] - 1,
        "EMA center error change": sd_center / fm_center - 1,
        "EMA average error change": sd_avg / fm_avg - 1,
        "same-view projection": (m["to_tn"] + m["to_tp"] - m["sd_gap"]) / (2 * m["to_tn"]),
    }


def gradient_table(m):
    # The polarization identity recovers <S(p)-u, S(p)-target> on real
    # dimensions. For the cosine, FM retains all 32 dimensions and SD has
    # zeros on the unused 25. This is dL/dv, before the network Jacobian.
    base = m["fm32"] * 32 / 7
    for method, target in (("EMA-SG", "tn"), ("Same-view", "tp"), ("Online-SG", "sn")):
        distance = m["to_" + target]
        dot = (m["sp"] + distance - m[target]) / 2
        cosine = dot / np.sqrt(distance * base)
        raw_ratio = 32 / 7 * np.sqrt(distance / base)
        assert abs(cosine) <= 1
        print(f"{method:12s} ratio(.07)={0.07 * raw_ratio:.2%}  ratio(.15)={0.15 * raw_ratio:.2%}  cos={cosine:.4f}")


def main():
    names, sums, task_id = load_sums()
    total = sums.sum(axis=0)
    m = means(names, total)
    task_sums = np.zeros((40, len(names)))
    np.add.at(task_sums, task_id, sums)
    np.testing.assert_allclose(task_sums.sum(axis=0), total)
    estimate = metrics(m)
    draws = metrics(means(names, bootstrap(sums)))
    leave_one_out = metrics(means(names, total - task_sums))
    print("MSE7", " ".join(f"{k}={m[k]:.7f}" for k in ("sp", "sn", "tp", "tn", "fp", "ap", "an")))
    print("Metric                        Estimate    95% episode bootstrap    Leave-one-task-out range")
    for key, value in estimate.items():
        lo, hi = np.quantile(draws[key], [0.025, 0.975])
        loo = leave_one_out[key]
        print(f"{key:28s} {value:8.2%}   [{lo:8.2%}, {hi:8.2%}]     [{loo.min():8.2%}, {loo.max():8.2%}]")
    gradient_table(m)


if __name__ == "__main__":
    main()
