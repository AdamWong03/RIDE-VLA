"""Which output moved? Paired, algebraic checks using existing arrays. No model or optimizer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from aefd.eval.privileged.manifest import write_csv
from aefd.eval.privileged.signals import GROUPS
from aefd.eval.privileged.stats import Clusters, interval, load_csv, ratio


def shifts(p, c, q, d, target=None):
    """First policy perturbed/clean p,c and second policy perturbed/clean q,d.

    Split a difference of squares by its two endpoints. Inner products are
    averaged over all but the independent row axis, including repeated noises.
    """

    def dot(x, y):
        return (x * y).reshape(len(x), -1).mean(axis=1)

    p, c, q, d = [np.asarray(z, dtype=float) for z in (p, c, q, d)]
    if not p.shape == c.shape == q.shape == d.shape:
        raise ValueError("Unpaired predictions")
    a, b = q - p, d - c
    common, view = (a + b) / 2, (a - b) / 2
    before, after = c - p, d - q
    result = {
        "gap_base": dot(before, before),
        "gap_next": dot(after, after),
        "from_p": dot(a, before + after),
        "from_c": -dot(b, before + after),
        "common": dot(common, common),
        "differential": dot(view, view),
        "p_movement": dot(a, a),
        "c_movement": dot(b, b),
    }
    if not np.allclose(result["gap_base"] - result["gap_next"], result["from_p"] + result["from_c"]):
        raise ValueError("Endpoint accounting error")
    if target is not None:
        y = np.asarray(target, float)
        if y.shape != p.shape:
            raise ValueError("Incompatible label")
        result.update(
            {
                "risk": dot(p - y, p - y),
                "delta_risk": dot(a, q + p - 2 * y),
                "common_risk": dot(common, q + p - 2 * y),
                "differential_risk": dot(view, q + p - 2 * y),
                "delta_clean": dot(b, c + d - 2 * y),
                "clean_advantage": dot(p - c, p + c - 2 * y),
            }
        )
    return result


def summarize(meta, label, base, other, inputs, target=None):
    design = Clusters(meta, population=False)
    outputs = []
    for part, (h, w) in {**GROUPS, "all7": (slice(10), slice(7))}.items():
        terms = shifts(*(z[..., h, w] for z in inputs), None if target is None else target[..., h, w])
        totals = {k: design.total(x) for k, x in terms.items()}
        header = {"source": label, "base": base, "other": other, "part": part, "n": len(meta), "tasks": design.clusters}
        for name, den in [
            ("gap_next", "gap_base"),
            ("from_p", "gap_base"),
            ("from_c", "gap_base"),
            ("common", "movement"),
            ("p_movement", "gap_base"),
            ("delta_risk", "risk"),
            ("common_risk", "risk"),
            ("differential_risk", "risk"),
            ("delta_clean", "risk"),
            ("clean_advantage", "risk"),
        ]:
            if name not in totals:
                continue
            denominator = totals["common"] + totals["differential"] if den == "movement" else totals[den]
            percentages = 100 * ratio(totals[name], denominator)
            low, high = interval(percentages[1:])
            outputs.append(
                {
                    **header,
                    "quantity": name,
                    "reference": den,
                    "mean": f"{totals[name][0] / len(meta):.9g}",
                    "denom_mean": f"{denominator[0] / len(meta):.9g}",
                    "pct": round(float(percentages[0]), 5) if np.isfinite(percentages[0]) else None,
                    "lo": round(low, 5) if low is not None else None,
                    "hi": round(high, 5) if high is not None else None,
                }
            )
    return outputs


def previous(root, docs):
    items = json.loads((root / "sample.json").read_text())
    out = []
    for k in ("10", "20", "30"):
        with np.load(root / f"fm{k}_ema.npz") as fm, np.load(root / f"sd{k}_ema.npz") as sd:
            for key in ("u", "t", "aug", "observation_sha"):
                if not np.array_equal(fm[key], sd[key]):
                    raise ValueError("Mismatched velocity inputs")
            y = fm["u"]
            out.extend(
                summarize(
                    items[: len(y)], "demo_velocity", "fm" + k, "sd" + k, (fm["vp"], fm["vc"], sd["vp"], sd["vc"]), y
                )
            )
    norm = Path(json.loads((root.parent / "continuous_ema_continuous_ema/args.json").read_text())["norm_stats"])
    pin = json.loads((docs / "weights.json").read_text())["fm30"]["stats_sha256"]
    if hashlib.sha256(norm.read_bytes()).hexdigest() != pin:
        raise ValueError("Changed action scales")
    stats = json.loads(norm.read_text())["norm_stats"]["actions"]
    # For differences the translation cancels.
    scale = (np.asarray(stats["q99"])[:7] - np.asarray(stats["q01"])[:7]) / 2
    with (
        np.load(root / "fm_extended.npz") as fm,
        np.load(root / "sd_extended.npz") as sd,
        np.load(root / "inputs.npz") as data,
    ):
        for key in ("eps_sha", "observation_sha", "aug"):
            if not np.array_equal(fm[key], sd[key]):
                raise ValueError("Mismatched action inputs")
        actions = (fm["ap"], fm["ac"], sd["ap"], sd["ac"])
        if len(items) != len(actions[0]):
            raise ValueError("Unexpected action count")
        out.extend(summarize(items, "demo_action", "fm30", "sd30", actions, data["actions"]))
        out.extend(
            summarize(
                items[:2048], "demo_action_prefix", "fm30", "sd30", [a[:2048] for a in actions], data["actions"][:2048]
            )
        )
        out.extend(
            summarize(items, "demo_command", "fm30", "sd30", [a * scale for a in actions], data["actions"] * scale)
        )
    return out


def branches(root, rows, models):
    from aefd.eval.privileged.fields import path_for

    arrays = {}
    for model in models:
        fields, commands, normalized = [], [], []
        for x in rows:
            path = path_for(root, x["split"], int(x["seed"]), model, x["uid"], int(x["branch"]))
            with np.load(path) as z:
                fields.append((z["vp"], z["vc_on_p"]) if model == "fm30" else (z["vp_on_fm"], z["vc_on_fm"]))
                commands.append((z["cmd_p"], z["cmd_c"]))
                normalized.append((z["draw_p"], z["draw_c"]))
        arrays[model] = {"fm_path": np.stack(fields), "command": np.stack(commands), "normalized": np.stack(normalized)}
    out = []
    for left, right in (("fm20", "sd20"), ("fm30", "sd30"), ("fm20", "fm30"), ("sd20", "sd30"), ("fm30", "released")):
        if left not in arrays or right not in arrays:
            continue
        for label in arrays[left]:
            values = [arrays[m][label][:, i] for m in (left, right) for i in range(2)]
            out.extend(summarize(rows, label, left, right, values))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", required=True, type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--models", nargs="+", default=["fm30", "fm20", "sd30", "sd20", "released"])
    args = p.parse_args()
    if not args.previous and not args.root:
        p.error("Provide the previous diagnostic directory or the current root")
    if args.previous:
        write_csv(args.docs / "transfer_demo.csv", previous(args.previous, args.docs))
    if args.root:
        results = load_csv(args.docs / "e2.csv")
        write_csv(args.docs / "transfer_branches.csv", branches(args.root, results, args.models))


if __name__ == "__main__":
    main()
