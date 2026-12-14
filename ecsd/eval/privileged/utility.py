"""Connect frozen same-state discrepancies to actual paired outcomes on the selected branches."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import write_csv
from ecsd.eval.privileged.stats import load_csv, rounded


def ratio(a, b):
    return a / b if b else None


def concentration(weights, delta, tasks):
    """Which outcomes account for the squared discrepancy? Never treat the weights as independent counts."""
    w, d = np.asarray(weights, float), np.asarray(delta, float)
    ids = np.unique(tasks, return_inverse=True)[1]
    if w.shape != d.shape or w.shape != ids.shape or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Invalid weights")
    out = dict.fromkeys(("win_share", "loss_share", "signed", "max_state", "max_task", "delete_min", "delete_max"))
    if not w.any():
        return out
    w = w / w.sum()
    task_mass = np.bincount(ids, weights=w)
    signed = w @ d
    values = [w[ids != i] @ d[ids != i] / w[ids != i].sum() for i in range(len(task_mass)) if w[ids != i].any()]
    out.update(
        win_share=w[d > 0].sum(),
        loss_share=w[d < 0].sum(),
        signed=signed,
        max_state=w.max(),
        max_task=task_mass.max(),
        delete_min=min(values, default=None),
        delete_max=max(values, default=None),
    )
    return out


def paired(signal, outcomes):
    """The 32 paired probes have independent noise keys from both selected and redraw continuations."""
    index = {(r["uid"], r["branch"]): r for r in outcomes}
    if len(index) != len(outcomes):
        raise ValueError("Duplicate branch")
    by = defaultdict(dict)
    for s in signal:
        key = s["uid"], s["branch"]
        block = by[s["model"], s["part"]]
        if key in block or key not in index or s["original_success"] != index[key]["original_success"]:
            raise ValueError("Bad signal join")
        block[key] = s
    scale, utility = [], []
    for (model, part), block in sorted(by.items()):
        if set(block) != set(index):
            raise ValueError("Incomplete probe")
        contrasts = [(model + "_p", model + "_c")]
        if model == "fm30" and "fm30_redraw_c" in outcomes[0]:
            contrasts.append(("fm30_redraw", "fm30_redraw_c"))
        for group in ("all", "failure", "success"):
            keys = [
                k for k, r in index.items() if group == "all" or r["original_success"] == str(int(group == "success"))
            ]
            if not keys:
                continue
            measures = {
                k: np.array([float(block[i][k]) for i in keys])
                for k in (
                    "field_mse",
                    "endpoint_mse",
                    "paired_mse",
                    "mean_shift_sq",
                    "redraw_mse",
                    "direct_mse",
                    "direct_dot_endpoint",
                    "path_response_mse",
                )
            }
            tasks = [index[i]["suite"] + "/" + index[i]["task"] for i in keys]
            header = {
                "model": model,
                "part": part,
                "original": group,
                "branches": len(keys),
                "tasks": len(set(tasks)),
            }
            means = {k: x.mean() for k, x in measures.items()}

            scale.append(
                {
                    **header,
                    **means,
                    "mean_fraction": ratio(means["mean_shift_sq"], means["paired_mse"]),
                    "relative_to_redraw": ratio(means["paired_mse"], means["redraw_mse"]),
                    "larger_than_redraw": int((measures["paired_mse"] > measures["redraw_mse"]).sum()),
                    "median_paired": np.median(measures["paired_mse"]),
                    "median_redraw": np.median(measures["redraw_mse"]),
                    "sign_flip": np.mean([float(block[k]["flip"]) for k in keys]) if part.endswith("grip") else None,
                    "close_gap": np.mean([float(block[k]["close_gap"]) for k in keys])
                    if part.endswith("grip")
                    else None,
                }
            )
            for a, b in contrasts:
                d = np.array([int(index[k][b]) - int(index[k][a]) for k in keys])
                for weight in ("uniform", "paired_mse", "field_mse"):
                    w = np.ones(len(keys)) if weight == "uniform" else measures[weight]
                    utility.append(
                        {**header, "baseline": a, "intervention": b, "weight": weight, **concentration(w, d, tasks)}
                    )
    return rounded(scale), rounded(utility)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", required=True, type=Path)
    p.add_argument("--label", default="e2")
    args = p.parse_args()
    prefix = args.docs / args.label
    scale, mass = paired(load_csv(prefix.with_name(prefix.name + "_signals.csv")), load_csv(prefix.with_suffix(".csv")))
    for suffix, data in (("scale", scale), ("mass", mass)):
        write_csv(prefix.with_name(prefix.name + "_" + suffix + ".csv"), data)


if __name__ == "__main__":
    main()
