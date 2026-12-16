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

import numpy as np

from aefd.eval import cluster, workqueue
from aefd.eval.privileged.geometry import AXIAL
from aefd.eval.privileged.manifest import SEED, TEXT_STUDIES, TEXT_VIEWS, read, registry_files
from aefd.eval.privileged.rollout import CHANNELS, COUPLED, FIRST_CHUNK, TIMING, TRANSFER, ReplayPixelsError
from aefd.eval.privileged.weights import MODELS

PILOT = (0, 3, 6, 9)
VIEWS = (
    "p",
    "c",
    "redraw",
    "redraw_c",
    "redraw_text",
    "redraw_both",
    "text",
    "both",
    *TEXT_VIEWS,
    *AXIAL,
    *TIMING,
    *FIRST_CHUNK,
    *CHANNELS,
    *COUPLED,
    *TRANSFER,
)
OBJECT_PHASES = ("objects", "swap", "object_matrix", "vacancy")


def predict_triples(current, earlier, queries):
    """Run one FM30 request and two FM20 requests per state, preserving socket order."""
    if not queries or len(queries) % 3:
        raise ValueError("Incomplete policy triple")
    teacher = []
    for i in range(0, len(queries), 3):
        u, a, b = queries[i : i + 3]
        if (
            u[2:] != a[2:]
            or u[2:] != b[2:]
            or not np.array_equal(u[0], a[0])
            or not np.array_equal(u[1], a[1])
            or not np.array_equal(u[1], b[1])
        ):
            raise ValueError("Unpaired policy inputs")
        teacher.extend((a, b))
    first = current(queries[::3])
    others = earlier(teacher)
    paired = np.concatenate((first[:, None], others.reshape(len(first), 2, 10, 14)), axis=1)
    return paired.reshape(-1, 10, 14)


def server(args, path):
    import functools

    from aefd.eval.privileged.policy import WIDTH, Frozen

    pins = args.docs / "weights.json"
    paired = args.views[0] in COUPLED
    policy = Frozen(args.model, args.root / "load.lock", pins, graph=args.graph and not paired)
    if paired:
        from aefd.eval.privileged.paired import Paired

        policy = Paired(policy)
    dual = args.views[0] in TRANSFER
    if dual:
        identities = json.loads(pins.read_text())
        if identities["fm30"]["stats_sha256"] != identities["fm20"]["stats_sha256"]:
            raise ValueError("Transfer requires identical action normalization")
        earlier = Frozen("fm20", args.root / "load.lock", pins, graph=args.graph)
        policy = functools.partial(predict_triples, policy, earlier)
    if args.workers > WIDTH or paired:
        # Only this private server process changes the batching window.
        cluster.TARGET_BATCH = WIDTH * (3 if dual else 1)
        cluster.BATCH_WINDOW_S = 0.18
    runner = cluster.Server(policy, args.workers)
    if runner.run(path):
        raise RuntimeError("No simulator clients connected")
    print("served", runner.served, "queries", flush=True)


def directory(root, phase, split, seed, model, view):
    return root / phase / split / f"s{seed}" / f"{model}_{view}"


def jobs(args):
    rows = read(args.docs / registry_files(args.phase)[0])
    selected = [(row, None) for row in rows if row["split"] == args.split]
    if args.phase in OBJECT_PHASES:
        from aefd.eval.privileged.objects import rows_for

        phases = {"object_matrix": ("objects", "swap"), "vacancy": ("move0", "move1")}.get(args.phase, (args.phase,))
        return [
            (directory(args.root, phase, args.split, args.seed, args.model, "p"), row, None, "p")
            for phase in phases
            for row in rows_for(args.docs, swapped=phase == "swap", relocate={"move0": 0, "move1": 1}.get(phase))
        ]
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
    if set(TEXT_VIEWS).intersection(args.views):
        from aefd.eval.privileged.retrieval import effective, routed

        catalog = json.loads((args.root / "language_catalog.json").read_text())
        resolved = routed(
            args.root, [r for r, _ in selected], catalog, choice=bool({"choice", "other"}.intersection(args.views))
        )
        return [
            (directory(args.root, args.phase, args.split, args.seed, args.model, v), row, None, v)
            for requested in args.views
            for row in resolved
            if (v := effective(row, requested)) == requested or v not in args.views
        ]
    return [
        (directory(args.root, args.phase, args.split, args.seed, args.model, v), row, j, v)
        for v in args.views
        for row, j in selected
        if v not in AXIAL or row["track"] == "camera"
    ]


def client(args, path, rank):
    from aefd.eval.privileged.objects import trial
    from aefd.eval.privileged.rollout import run_one, save, unit_for

    with cluster.connect(path, attempts=1800) as sock:
        plan = jobs(args)
        registry = registry_files(args.phase)[1]
        meta = json.loads((args.root / registry).read_text())
        source = directory(args.root, "e1", args.split, args.seed, "fm30", "p")
        # Prefer disjoint strides, then help with any remaining work, including after restart.
        for dest, row, branch, view in plan[rank :: args.workers] + plan:
            unit = unit_for(row, branch)
            if workqueue.finished(dest, unit) or not workqueue.claim(dest, unit):
                continue
            try:
                if workqueue.finished(dest, unit):
                    continue
                shared = {
                    "root": args.root,
                    "plus": args.plus,
                    "meta": meta,
                    "row": row,
                    "seed": args.seed,
                    "model": args.model,
                    "sock": sock,
                    "query_rgb": args.query_rgb,
                }
                if args.phase in OBJECT_PHASES:
                    result, trace = trial(**shared)
                else:
                    for attempt in range(3):
                        try:
                            result, trace = run_one(**shared, view=view, branch=branch, source=source)
                            break
                        except ReplayPixelsError as exc:
                            if attempt == 2:
                                raise
                            print("retry render", args.model, view, branch, attempt + 1, str(exc), flush=True)
                save(dest, row, branch, result, trace)
                # stdout is shared between workers. Emit the entire record in one write.
                line = (
                    f"episode {rank} {args.model} {view} {row['uid']} {branch} {result['steps']} {result['seconds']}\n"
                )
                os.write(1, line.encode())
            finally:
                workqueue.release(dest, unit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--views", nargs="+", default=["p"], choices=VIEWS)
    parser.add_argument(
        "--phase",
        default="e1",
        choices=("pilot_a", "pilot_b", "pilot_graph", "e1", "e2", *TEXT_STUDIES, *OBJECT_PHASES),
    )
    parser.add_argument("--split", default="primary", choices=("primary", "reserve", "rest", "edge"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--branches", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--query-rgb", action="store_true", help="Update RGB only at replans after settling")
    args = parser.parse_args()
    if args.split == "rest" and args.phase != "language":
        parser.error("Only the language inventory has a rest split")
    if args.split == "edge" and args.phase != "e1":
        parser.error("The extended camera sample is only defined for E1")
    if args.phase in OBJECT_PHASES and (args.views != ["p"] or args.split != "primary"):
        parser.error("The object experiment uses its own fixed nominal scenes")
    if set(TEXT_VIEWS).intersection(args.views) and args.phase != "language":
        parser.error("The text-only lookup applies to language cases")
    if set(args.views).intersection(AXIAL) and args.phase != "e1":
        parser.error("The geometry experiment uses the original camera episodes")
    if set(args.views).intersection(TIMING) and args.phase != "e1":
        parser.error("Contact interventions start at reset")
    if args.phase in TEXT_STUDIES and set(args.views) - {"p", "c", "redraw", "redraw_c", *TEXT_VIEWS}:
        parser.error("Language interventions only change the text")
    if args.phase != "e2" and set(args.views).intersection(FIRST_CHUNK):
        parser.error("First-chunk interventions need a branch")
    if set(args.views).intersection(CHANNELS) and (args.phase != "e2" or args.model != "fm30"):
        parser.error("Channel interventions require the FM30 continuations")
    if set(args.views).intersection(TRANSFER) and (
        args.phase != "e2" or args.model != "fm30" or not set(args.views) <= set(TRANSFER)
    ):
        parser.error("Movement transfer requires a separate FM30 continuation job")
    if set(args.views).intersection(COUPLED) and (
        args.phase != "e2" or args.model != "fm30" or not set(args.views) <= COUPLED.keys() or not args.graph
    ):
        parser.error("Velocity interventions require a separate paired FM30 continuation job with --graph")
    if args.phase == "e2" and not args.branches:
        parser.error("E2 needs a branch list")
    if os.environ.get("PYTHONHASHSEED") != "0" or args.workers < 1:
        parser.error("Set PYTHONHASHSEED=0 and use at least one worker")
    for key in ("CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID", "EGL_DEVICE_ID"):
        os.environ[key] = str(args.gpu)
    args.plus = args.plus.resolve()
    start = time.monotonic()
    plan = jobs(args)
    from aefd.eval.privileged.rollout import unit_for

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
