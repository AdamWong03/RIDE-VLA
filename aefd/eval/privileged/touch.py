"""Does view disagreement relative to resampling identify useful late switches?"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from aefd.eval.privileged.collect import replay_source, verify_switch
from aefd.eval.privileged.manifest import SEED, read, seed_for, write_csv
from aefd.eval.privileged.rollout import raw_file
from aefd.eval.privileged.run import directory
from aefd.eval.privileged.setup import digest
from aefd.eval.privileged.signals import distribution
from aefd.eval.privileged.stats import Clusters, load_csv, rounded


def at_contact(policy, row, prompt, original, late):
    step = verify_switch("late", late, original)
    result = {
        "uid": row["uid"],
        "step": step,
        "p": int(original["success"]),
        "late": int(late["success"]),
        "paired_mse": None,
        "redraw_mse": None,
        "ratio": None,
    }
    if step is None:
        if result["p"] != result["late"] or "switch_p" in late:
            raise ValueError("Switch without contact")
        return result, None
    j = step // 5
    points = [("switch", j)] + ([("previous", j - 1)] if j else [])
    draws = [seed_for(SEED, row["uid"] + "|touch", "action", i) for i in range(8)]
    requests = []
    for label, time_index in points:
        images = [np.ascontiguousarray(late[label + "_" + v]) for v in ("p", "c")]
        for im, k in zip(images, ("perturbed", "clean"), strict=True):
            if digest(im) != original[k][time_index]:
                raise ValueError(("Mismatched pre-switch image", row["uid"], time_index))
        seeds = [int(original["action_seed"][time_index]), *draws]
        requests.extend((im, original["robot"][time_index], prompt, s) for s in seeds for im in images)
    outputs = policy(requests).reshape(len(points), 9, 2, 10, 14)
    for q, (_, k) in enumerate(points):
        # At the previous decision neither history has executed a clean action.
        for i, source in enumerate((original, late) if k == j else (original,)):
            if not np.array_equal(outputs[q, 0, i, :, :7], source["normalized"][k]) or not np.array_equal(
                outputs[q, 0, i, :, 7:], source["actions"][k]
            ):
                raise ValueError(("Mismatched contact action", row["uid"], k, i))
    probes = outputs[:, 1:]
    stats = distribution(probes[0, :, 0, :5, :6], probes[0, :, 1, :5, :6])
    a, b = stats["paired_mse"], stats["redraw_mse"]
    if b <= 0:
        raise ValueError("Missing sampling variation")
    result.update(paired_mse=a, redraw_mse=b, ratio=a / b)
    return result, probes if j else None


def measure(args, rows):
    from aefd.eval.privileged.policy import Frozen

    start = time.monotonic()
    policy = Frozen("fm30", args.root / "load.lock", args.docs / "weights.json", graph=True)
    catalog = json.loads((args.root / "catalog.json").read_text())
    sources = [directory(args.root, "e1", args.split, SEED, "fm30", k) for k in ("p", "late")]
    data, pairs = [], {}
    for row in rows:
        with np.load(raw_file(sources[0], row, None)) as f:
            original = dict(f)
        selected = sources[1]
        if args.late_replay:
            selected = replay_source(
                args.root, args.late_replay, row, original, [], split=args.split, seed=SEED, model="fm30", view="late"
            )
        with np.load(raw_file(selected, row, None)) as late:
            item, probes = at_contact(policy, row, catalog[row["uid"]]["prompt"], original, dict(late))
        data.append(item)
        if probes is not None:
            pairs[row["uid"]] = probes
        if len(data) % 20 == 0:
            print(len(data), "verified", round(time.monotonic() - start, 2), "s", flush=True)
    if pairs:
        np.savez_compressed(
            args.root / f"touch_{args.split}.npz", uid=list(pairs), outputs=np.stack(list(pairs.values()))
        )
    print("complete", len(data), round(time.monotonic() - start, 2), "s", flush=True)
    return data


def rank_failures(rows, metric):
    eligible = []
    for r in rows:
        if r["p"] or r[metric] is None:
            continue
        controls = [
            x[metric]
            for x in rows
            if x["p"]
            and x[metric] is not None
            and (x["suite"], x["task"], x["track"]) == (r["suite"], r["task"], r["track"])
        ]
        if controls:
            score = (1 + np.sign(r[metric] - np.array(controls)).mean()) / 2
            eligible.append({**r, "score": score, "pairs": len(controls)})
    if not eligible:
        return None
    clusters = Clusters(eligible, population=False)
    return {
        "metric": metric,
        "eligible_failures": len(eligible),
        "pairs": sum(r["pairs"] for r in eligible),
        "tasks": clusters.clusters,
        **clusters.estimate([r["score"] for r in eligible]),
    }


def report(rows):
    pairs, ranks = [], []
    for track in ("camera", "sensor", "combined"):
        block = [r for r in rows if track == "combined" or r["track"] == track]
        if not block:
            continue
        for metric in ("paired_mse", "ratio"):
            if result := rank_failures(block, metric):
                ranks.append({"track": track, **result})
        clusters = Clusters(block, population=True)
        p, late = np.array([[r["p"], r["late"]] for r in block]).T
        switch = np.array([r["ratio"] is not None and r["ratio"] > 1 for r in block])
        gated = np.where(switch, late, p)
        for name, x, y in (("late-p", p, late), ("selective-p", p, gated), ("selective-late", late, gated)):
            pairs.append(
                {
                    "track": track,
                    "contrast": name,
                    "available": sum(r["ratio"] is not None for r in block),
                    "selected": int(switch.sum()),
                    **clusters.pair(x, y),
                }
            )
    return rounded(pairs), rounded(ranks)


def probe_values(row):
    """Recompute the switch statistic from both stored squared distances."""
    outcomes = {key: int(row[key]) for key in ("p", "late")}
    if not set(outcomes.values()) <= {0, 1}:
        raise ValueError("Invalid contact outcome")
    if not row["step"]:
        if outcomes["p"] != outcomes["late"] or any(row[k] for k in ("paired_mse", "redraw_mse", "ratio")):
            raise ValueError("Changed outcome or measured a probe without a switch")
        return {**outcomes, "paired_mse": None, "ratio": None}
    a, b, ratio = (float(row[k]) for k in ("paired_mse", "redraw_mse", "ratio"))
    if not np.isfinite([a, b, ratio]).all() or a < 0 or b <= 0 or ratio != a / b:
        raise ValueError("Invalid contact ratio")
    return {**outcomes, "paired_mse": a, "ratio": a / b}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, required=True)
    p.add_argument("--root", type=Path, help="Omit to recompute statistics from the stored scalar probes")
    p.add_argument("--split", choices=("primary", "reserve"), required=True)
    p.add_argument("--late-replay", type=Path, nargs="+", help="Same chronological replay roots as the E1 collector")
    args = p.parse_args()
    if args.late_replay and (not args.root or args.split != "reserve"):
        p.error("Late replay roots require reserve measurements from archived trajectories")
    rows = [r for r in read(args.docs / "manifest.csv") if r["split"] == args.split]
    base = "touch_" + args.split
    path = args.docs / (base + ".csv")
    if args.root:
        write_csv(path, measure(args, rows))
    data = load_csv(path)
    if [r["uid"] for r in data] != [r["uid"] for r in rows]:
        raise ValueError("Incomplete probe")
    for r, s in zip(rows, data, strict=True):
        r.update(probe_values(s))
    comparisons, ranks = report(rows)
    write_csv(args.docs / (base + "_paired.csv"), comparisons)
    write_csv(args.docs / (base + "_concordance.csv"), ranks)


if __name__ == "__main__":
    main()
