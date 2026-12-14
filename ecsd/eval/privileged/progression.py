"""At what point does an unchanged camera pose start to change the sampled commands?"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import SEED, read, seed_for, write_csv
from ecsd.eval.privileged.observe import episode
from ecsd.eval.privileged.rollout import finger_ids, issue, raw_file, verify
from ecsd.eval.privileged.run import directory
from ecsd.eval.privileged.signals import distribution, sign_gap
from ecsd.eval.privileged.stats import load_csv


def points(trace, own, matched):
    touch = np.flatnonzero(np.maximum.accumulate(trace["contacts"] != 0)[trace["step"]])
    steps = {f"s{k}": k // 5 for k in (0, 20, 40, 60)}
    if len(touch):
        steps.update(touch=int(touch[0]), touch20=int(touch[0]) + 4)
    for key, data in (("own", own), ("matched", matched)):
        for i, j in enumerate(sorted(data), 1):
            steps[f"{key}{i}"] = j
    return {k: v for k, v in steps.items() if v < len(trace["step"])}


def replay(args, row, meta, steps, trace):
    with episode(args.root, args.plus, row, meta, SEED, query_rgb=True) as pair:
        actor = pair.actor
        fingers = finger_ids(actor.env)
        for j in range(max(steps.values()) + 1):
            p, c, info = pair.views()
            verify(info, trace, j, row["uid"])
            if j in steps.values():
                yield j, (p, c, info["robot"], actor.prompt, info["action_seed"], trace["actions"][j])
            if j < max(steps.values()):
                issue(actor, trace["actions"][j], fingers, [], [])


def inputs(args):
    meta = json.loads((args.root / "catalog.json").read_text())
    manifest = {r["uid"]: r for r in read(args.docs / "manifest.csv")}
    source = directory(args.root, "e1", "primary", SEED, "fm30", "p")
    selected = load_csv(args.docs / "branches.csv")
    cuts, controls = defaultdict(list), defaultdict(list)
    for item in selected:
        cuts[item["uid"]].append(int(item["branch"]))
        if int(item["original_success"]):
            controls[item["match_to"]].append(int(item["branch"]))
    info, snapshots = [], []
    for uid, r in {x["uid"]: x for x in selected}.items():
        with np.load(raw_file(source, manifest[uid], None)) as f:
            trace = dict(f)
        if int(trace["success"]) != int(r["original_success"]):
            raise ValueError("Outcome does not match branch")
        pair = r["match_to"]
        steps = points(trace, cuts[uid], controls[pair])
        for j, sample in replay(args, manifest[uid], meta, steps, trace):
            labels = {
                "uid": uid,
                "pair": pair,
                "original_success": r["original_success"],
                "track": r["track"],
                "suite": r["suite"],
                "task": r["task"],
                "j": j,
                "at": " ".join(k for k, v in steps.items() if v == j),
            }
            info.append(labels)
            snapshots.append(sample)
        print("verified", uid, len(snapshots), flush=True)
    return info, snapshots


def wire_images(p, c):
    """Match the C-order image storage produced by the evaluator's socket serialization."""
    return np.ascontiguousarray(p), np.ascontiguousarray(c)


def probe(args, info, snapshots, name):
    from ecsd.eval.privileged.policy import Frozen

    policy = Frozen(name, args.root / "load.lock", args.docs / "weights.json", graph=True)
    out, storage = [], []
    for i, (row, (p, c, robot, prompt, seed, reference)) in enumerate(zip(info, snapshots, strict=True)):
        draws = [seed_for(SEED, row["pair"] + "|stage", "action", k) for k in range(8)]
        images = wire_images(p, c)
        requests = [(img, robot, prompt, s) for s in [seed, *draws] for img in images]
        predictions = policy(requests).reshape(-1, 2, 10, 14)
        if name == "fm30":
            if not np.array_equal(predictions[0, 0, :, 7:], reference):
                raise ValueError(("Source action mismatch", row["uid"], row["j"]))
            # Negative control for the initial failed direct replay. Never send these commands to the simulator.
            direct = policy([(img, robot, prompt, s) for s in [seed, draws[0]] for img in (p, c)])
            native, wire = direct[0].astype(float), predictions[0, 0].astype(float)
            storage.append(
                {
                    "uid": row["uid"],
                    "j": row["j"],
                    "native_c_contiguous": int(p.flags.c_contiguous),
                    "max_command_error": np.max(np.abs(native[:, 7:] - wire[:, 7:])),
                    "front_mse": np.mean((native[:5, :6] - wire[:5, :6]) ** 2),
                    "view_mse": np.mean((predictions[0, 1, :5, :6] - wire[:5, :6]) ** 2),
                    "sign_changes": int(np.count_nonzero(np.sign(native[:5, -1]) != np.sign(wire[:5, -1]))),
                }
            )
        out.append(predictions[1:])
        if (i + 1) % 40 == 0:
            print(name, i + 1, flush=True)
    if storage:
        write_csv(args.out.with_name("image_storage.csv"), storage)
    return np.stack(out)


def scores(info, model, outputs):
    if outputs.shape != (len(info), 8, 2, 10, 14):
        raise ValueError("Missing paired draws or channels")
    for r, values in zip(info, outputs, strict=True):
        p, c = values[:, 0], values[:, 1]
        yield {
            **r,
            "model": model,
            **distribution(p[:, :5, :6], c[:, :5, :6]),
            "command_mse": distribution(p[:, :5, 7:13], c[:, :5, 7:13])["paired_mse"],
            **sign_gap(p[:, :5, -1], c[:, :5, -1]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    info, snapshots = inputs(args)
    print("landmarks", len(info), round(time.monotonic() - started, 2), flush=True)
    table = []
    for model in ("fm30", "sd30"):
        outputs = probe(args, info, snapshots, model)
        gc.collect()
        np.savez_compressed(
            args.root / f"progression_{model}.npz",
            outputs=outputs,
            uid=[r["uid"] for r in info],
            j=[r["j"] for r in info],
        )
        table.extend(scores(info, model, outputs))
        print("done", model, round(time.monotonic() - started, 2), flush=True)
    for r in table:
        for k, v in r.items():
            if isinstance(v, float | np.floating):
                r[k] = format(v, ".9g")
    write_csv(args.out, table)


if __name__ == "__main__":
    main()
