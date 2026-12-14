"""Run a finite list of frozen-weight evaluations, one policy server per GPU."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path

from ecsd.eval import cluster, workqueue
from ecsd.eval.privileged.manifest import SEED, read
from ecsd.eval.privileged.weights import MODELS

PILOT = (0, 3, 6, 9)
VIEWS = ("p", "c", "one", "redraw", "text", "both")


def server(args, path):
    from ecsd.eval.privileged.policy import Frozen

    policy = Frozen(args.model, args.root / "load.lock", args.docs / "weights.json")
    runner = cluster.Server(policy, args.workers)
    if runner.run(path):
        raise RuntimeError("No simulator clients connected")
    print("served", runner.served, "queries", flush=True)


def directory(root, phase, split, seed, model, view):
    return root / phase / split / f"s{seed}" / f"{model}_{view}"


def jobs(args):
    rows = read(args.docs / "manifest.csv")
    selected = [(row, None) for row in rows if row["split"] == args.split]
    if args.phase == "e2":
        indexed = {row["uid"]: row for row, _ in selected}
        with args.branches.open() as f:
            selected = [(indexed[r["uid"]], int(r["branch"])) for r in csv.DictReader(f)]
    if args.phase.startswith("pilot"):
        selected = [(rows[i], None) for i in PILOT]
        if args.phase == "pilot_b":
            selected.reverse()
    if not selected:
        raise ValueError("Empty experiment")
    return [
        (directory(args.root, args.phase, args.split, args.seed, args.model, v), row, j, v)
        for v in args.views
        for row, j in selected
    ]


def client(args, path, rank):
    from ecsd.eval.privileged.rollout import run_one, save, unit_for

    with cluster.connect(path, attempts=1800) as sock:
        plan = jobs(args)
        meta = json.loads((args.root / "catalog.json").read_text())
        source = directory(args.root, "e1", args.split, args.seed, "fm30", "p")
        # Prefer disjoint strides, then help with any remaining work, including after restart.
        for dest, row, branch, view in plan[rank :: args.workers] + plan:
            unit = unit_for(row, branch)
            if workqueue.finished(dest, unit) or not workqueue.claim(dest, unit):
                continue
            try:
                if workqueue.finished(dest, unit):
                    continue
                result, trace = run_one(
                    root=args.root,
                    plus=args.plus,
                    meta=meta,
                    row=row,
                    seed=args.seed,
                    model=args.model,
                    view=view,
                    sock=sock,
                    branch=branch,
                    source=source,
                )
                save(dest, row, branch, result, trace)
                print(
                    "episode",
                    rank,
                    args.model,
                    view,
                    row["uid"],
                    branch,
                    result["steps"],
                    result["seconds"],
                    flush=True,
                )
            finally:
                workqueue.release(dest, unit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--views", nargs="+", default=["p"], choices=VIEWS)
    parser.add_argument("--phase", default="e1", choices=("pilot_a", "pilot_b", "e1", "e2"))
    parser.add_argument("--split", default="primary", choices=("primary", "reserve"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--branches", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.phase != "e2" and "one" in args.views:
        parser.error("one needs a branch")
    if args.phase == "e2" and not args.branches:
        parser.error("E2 needs a branch list")
    if os.environ.get("PYTHONHASHSEED") != "0" or args.workers < 1:
        parser.error("Set PYTHONHASHSEED=0 and use at least one worker")
    for key in ("CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID", "EGL_DEVICE_ID"):
        os.environ[key] = str(args.gpu)
    args.plus = args.plus.resolve()
    start = time.monotonic()
    plan = jobs(args)
    from ecsd.eval.privileged.rollout import unit_for

    def remaining():
        return sum(not workqueue.finished(d, unit_for(r, j)) for d, r, j, _ in plan)

    n = remaining()
    print("planned", args, "total", len(plan), "missing", n, flush=True)
    if not n:
        return
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        path = Path(tmp) / "inference"
        processes = [ctx.Process(target=server, args=(args, path))]
        processes.extend(ctx.Process(target=client, args=(args, path, i)) for i in range(args.workers))
        try:
            for p in processes:
                p.start()
            while any(p.is_alive() for p in processes):
                for p in processes:
                    p.join(timeout=0.5)
                    if p.exitcode:
                        raise RuntimeError(f"{p.name} failed with exit code {p.exitcode}")
        finally:
            for p in processes:
                if p.is_alive():
                    p.terminate()
                    p.join(5)
                    if p.is_alive():
                        p.kill()
                        p.join()
    missing = remaining()
    if missing:
        raise RuntimeError(f"{missing} missing outcomes")
    print("complete", len(plan), "wall_seconds", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
