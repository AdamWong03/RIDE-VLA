"""Measure how many generated Level-1 episodes actually succeed, per task and per source.

This is the number that decides whether ``framework.physical_state.share`` is real. The
mix says "10% robot-init, 10% object-layout"; a pool that produces nothing does not fail,
it silently leaves those slots filled with recorded data, and the run looks exactly like
one that never asked for generated samples. So the yield has to be measured per task
*before* a share is chosen, and re-measured whenever the controller or the perturbation
scale changes.

It runs the real pipeline (``load_task_sources`` -> ``LiberoRolloutWorker``), including the
forward-kinematic pairing of init states to demonstrations, so a regression in any of them
shows up here rather than as a mysteriously unfilled share at training time.

Usage::

    export LIBERO_HOME=... MUJOCO_GL=egl
    export PYTHONPATH="$LIBERO_HOME:$(pwd)"

    # one task
    python tools/check_level1_yield.py \
        --suite libero_goal --task "put the cream cheese in the bowl" --variants 6

    # every task of a data mix, 2 variants each, machine readable
    python tools/check_level1_yield.py --data-mix openpi_libero_all --tasks-per-suite 2 \
        --variants 2 --json

Exit code is 0 when at least one task produced a successful episode, 1 when none did
(a pool that cannot produce is a configuration error, not a slow start).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ride_vla.data.online_demo_generator import LiberoRolloutWorker  # noqa: E402
from ride_vla.data.online_state_sampler import (  # noqa: E402
    load_task_sources,
    tasks_from_data_mix,
)
from ride_vla.data.trajectory_retargeter import (  # noqa: E402
    object_layout_variants,
    robot_init_variants,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default=None, help="e.g. libero_goal (with --task)")
    parser.add_argument("--task", action="append", default=None,
                        help="task string, repeatable; default: derive from --data-mix")
    parser.add_argument("--data-mix", default="openpi_libero_all",
                        help="StarVLA mixture to derive the task list from")
    parser.add_argument("--data-root", default=os.environ.get("DATA_ROOT"),
                        help="LeRobot root (default: $DATA_ROOT)")
    parser.add_argument("--libero-home", default=os.environ.get("LIBERO_HOME"))
    parser.add_argument("--bddl-root", default=None,
                        help="default: $LIBERO_HOME/libero/libero/bddl_files")
    parser.add_argument("--tasks-per-suite", type=int, default=0, help="0 = every task")
    parser.add_argument("--pairs", type=int, default=1,
                        help="matched (init, demonstration) pairs to try per task")
    parser.add_argument("--variants", type=int, default=4, help="robot-init rollouts per pair")
    parser.add_argument("--layout-variants", type=int, default=2,
                        help="object-layout rollouts per pair")
    parser.add_argument("--robot-init-scale", type=float, default=0.15, help="rad")
    parser.add_argument("--object-radius", type=float, default=0.05, help="m")
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="machine readable output")
    return parser.parse_args(argv)


def task_entries(args) -> list[dict]:
    if args.task:
        if not args.suite:
            raise SystemExit("--task needs --suite")
        if not args.data_root:
            raise SystemExit("--data-root (or $DATA_ROOT) is required with --task")
        root = Path(args.data_root)
        suite_dir = None
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name.startswith(args.suite):
                suite_dir = child
                break
        if suite_dir is None:
            raise SystemExit(f"no LeRobot directory for suite {args.suite!r} under {root}")
        return [{"suite": args.suite, "task": task, "lerobot_dir": str(suite_dir)}
                for task in args.task]
    if not args.data_root:
        raise SystemExit("--data-root (or $DATA_ROOT) is required with --data-mix")
    if not args.bddl_root and not args.libero_home:
        raise SystemExit("--bddl-root or --libero-home is required")
    bddl_root = Path(args.bddl_root or Path(args.libero_home) / "libero" / "libero" / "bddl_files")
    return tasks_from_data_mix(
        data_root_dir=Path(args.data_root),
        data_mix=args.data_mix,
        bddl_root=bddl_root,
        tasks_per_suite=args.tasks_per_suite,
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.libero_home:
        raise SystemExit("LIBERO_HOME (or --libero-home) is required for init_files")
    bddl_root = Path(args.bddl_root or Path(args.libero_home) / "libero" / "libero" / "bddl_files")

    sources = load_task_sources(
        libero_root=Path(args.libero_home),
        bddl_root=bddl_root,
        tasks=task_entries(args),
        action_horizon=8,
        max_episodes=max(args.pairs, 1),
    )
    if not sources:
        raise SystemExit("no usable task source (missing init_files, bddl, or episodes)")

    import numpy as np

    rng = np.random.default_rng(args.seed)
    results = []
    for source in sources:
        worker = LiberoRolloutWorker(source.bddl_file, resolution=args.resolution,
                                     seed=int(rng.integers(0, 2 ** 31 - 1)))
        per_task = {"suite": source.suite, "task": source.task, "pairs": len(source.pairs),
                    "robot_init": [0, 0], "object_layout": [0, 0]}
        try:
            for init_index, ref_index in source.pairs[: max(args.pairs, 1)]:
                base = source.init_states[init_index]
                reference = source.references[ref_index]
                for variant in robot_init_variants(base, source.slots, rng, args.variants,
                                                   args.robot_init_scale):
                    demo = worker.rollout(variant, reference, suite=source.suite,
                                          task=source.task, source="robot_init",
                                          seed=int(rng.integers(0, 2 ** 31 - 1)),
                                          record_images=False)
                    per_task["robot_init"][0] += 1
                    per_task["robot_init"][1] += int(demo.success)
                for variant, moved, delta in object_layout_variants(
                        base, source.slots, rng, args.layout_variants, args.object_radius):
                    demo = worker.rollout(variant, reference.translated(delta), suite=source.suite,
                                          task=source.task, source="object_layout",
                                          seed=int(rng.integers(0, 2 ** 31 - 1)),
                                          moved=moved, record_images=False)
                    per_task["object_layout"][0] += 1
                    per_task["object_layout"][1] += int(demo.success)
        finally:
            worker.close()
        results.append(per_task)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(f"{'suite':<14}{'task':<46}{'robot_init':>12}{'object_layout':>16}  pairs")
        for row in results:
            ri_t, ri_s = row["robot_init"]
            ol_t, ol_s = row["object_layout"]
            rate = f"{ri_s}/{ri_t} = {100 * ri_s / ri_t:.0f}%" if ri_t else "-"
            lrate = f"{ol_s}/{ol_t} = {100 * ol_s / ol_t:.0f}%" if ol_t else "-"
            print(f"{row['suite']:<14}{row['task'][:44]:<46}{rate:>12}{lrate:>16}  {row['pairs']}")
    return 0 if any(row["robot_init"][1] or row["object_layout"][1] for row in results) else 1


if __name__ == "__main__":
    sys.exit(main())
