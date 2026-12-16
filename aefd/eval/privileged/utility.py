"""Connect frozen same-state discrepancies to actual paired outcomes on the selected branches."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from aefd.eval.privileged.manifest import write_csv
from aefd.eval.privileged.stats import load_csv, rounded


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


def first_chunk(outcomes, events, fields, signals):
    """Match the original FM30 outcome cells to the first decision and its velocity probe."""
    parts = ("front_motion", "back_motion", "front_grip", "back_grip")

    def index(rows, column, value, *extra):
        selected = [r for r in rows if r[column] == value]
        result = {(r["uid"], r["branch"], *(r[k] for k in extra)): r for r in selected}
        if len(result) != len(selected):
            raise ValueError("Duplicated first-decision record")
        return result

    actions = index(events, "arm", "fm30_c")
    steps = index(fields, "model", "fm30", "k")
    summary = index(signals, "model", "fm30", "part")
    cells = defaultdict(list)
    for r in outcomes:
        key = r["uid"], r["branch"]
        actual = actions.pop(key)
        if actual["success"] != r["fm30_c"] or r["original_success"] != r["fm30_p"]:
            raise ValueError("Outcome does not match the probe")
        curve = [steps.pop((*key, str(i))) for i in range(10)]
        values = {}
        for part in parts:
            signal = summary.pop((*key, part))
            if any(x["fm30_clean"] != r["fm30_c"] or x["original_success"] != r["fm30_p"] for x in [signal, *curve]):
                raise ValueError("Field probe in wrong outcome cell")
            mean = np.mean([float(x[part]) for x in curve])
            if not np.isclose(mean, float(signal["field_mse"]), atol=0, rtol=2e-8):
                raise ValueError("Inconsistent field time average")
            values[part] = mean
        cells[r["fm30_p"], r["fm30_c"]].append((r, actual, values))
    if actions or steps or summary:
        raise ValueError("Unexpected probe record")
    for (p, c), rows in sorted(cells.items()):
        yield {
            "original_success": p,
            "clean_success": c,
            "branches": len(rows),
            "histories": len({r["uid"] for r, _, _ in rows}),
            "tasks": len({(r["suite"], r["task"]) for r, _, _ in rows}),
            "motion_changed_at_step0": sum(a["first_motion_divergence"] == "0" for _, a, _ in rows),
            "branches_with_grip_flip": sum(bool(a["first_grip_divergence"]) for _, a, _ in rows),
            "median_motion_rms": np.median([float(a["first_motion_rms"]) for _, a, _ in rows]),
            **{part: np.median([d[part] for _, _, d in rows]) for part in parts},
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", required=True, type=Path)
    p.add_argument("--label", default="e2")
    args = p.parse_args()
    prefix = args.docs / args.label
    outcomes = load_csv(prefix.with_suffix(".csv"))
    signals = load_csv(prefix.with_name(prefix.name + "_signals.csv"))
    scale, mass = paired(signals, outcomes)
    if args.label == "e2":
        events = load_csv(args.docs / "e2_events.csv")
        fields = load_csv(args.docs / "e2_field_steps.csv")
        write_csv(args.docs / "e2_first.csv", rounded(first_chunk(outcomes, events, fields, signals)))
    for suffix, data in (("scale", scale), ("mass", mass)):
        write_csv(prefix.with_name(prefix.name + "_" + suffix + ".csv"), data)


if __name__ == "__main__":
    main()
