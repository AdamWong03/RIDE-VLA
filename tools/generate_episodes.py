"""Produce the accepted physical-state episodes once, offline, into a cache directory.

The training process should not run a simulator. This tool runs the rollouts — the same
workers, the same forward-kinematic pairing, the same Level-2 re-render as the online pool —
and writes one `.npz` per accepted episode plus a manifest. Training then reads arrays
(`framework.physical_state.cache`), which costs nothing per step: no EGL, no producer
threads, and the data is inspectable after the fact.

It is also the honest place to find out *which tasks work*: the summary it prints is the
per-task yield table that decides `share`, and a task that produces nothing simply has no
files instead of silently filling its slots with recorded data.

Usage::

    export LIBERO_HOME=... MUJOCO_GL=egl
    export PYTHONPATH="$LIBERO_HOME:$(pwd)"

    # one task, 8 accepted episodes with 2 re-render variants each
    python tools/generate_episodes.py --out /path/to/cache \
        --suite libero_goal --task "put the cream cheese in the bowl" --episodes 8

    # every task of the data mix, 6 accepted episodes each, 96 px to keep it cheap
    python tools/generate_episodes.py --out /path/to/cache --data-mix openpi_libero_all \
        --tasks-per-suite 2 --episodes 6 --resolution 128 --variants 2

Exit code is 0 when at least one episode was written, 3 when the run was healthy but no
episode was accepted (that task's demonstration is not reproducible by this controller --
see the yield table in the doc), and 1 when there was no usable task source.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ride_vla.data.episode_cache import write_episode  # noqa: E402
from ride_vla.data.online_demo_generator import LiberoRolloutWorker  # noqa: E402
from ride_vla.data.online_state_sampler import load_task_sources, tasks_from_data_mix  # noqa: E402
from ride_vla.data.scene_renderer import LiberoSceneRenderer, sample_perturbation  # noqa: E402
from ride_vla.data.trajectory_retargeter import (  # noqa: E402
    object_layout_variants,
    robot_init_variants,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="cache directory (created if missing)")
    parser.add_argument("--suite", default=None, help="with --task; repeat --task as needed")
    parser.add_argument("--task", action="append", default=None)
    parser.add_argument("--data-mix", default="openpi_libero_all")
    parser.add_argument("--data-root", default=os.environ.get("DATA_ROOT"))
    parser.add_argument("--libero-home", default=os.environ.get("LIBERO_HOME"))
    parser.add_argument("--bddl-root", default=None)
    parser.add_argument("--tasks-per-suite", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=6, help="accepted episodes per task")
    parser.add_argument("--attempts", type=int, default=0,
                        help="give up on a task after this many rollouts (0 = 6x --episodes)")
    parser.add_argument("--variants", type=int, default=2, help="Level-2 re-renders per episode")
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--robot-init-scale", type=float, default=0.15)
    # Tracking law: `a = clip(pos_gain * (target - current) / pos_max, -1, 1)`.
    # Gain 2.0 was chosen to clear a 2.95 cm residual measured *before* the gripper convention
    # and the forward-kinematic init pairing were fixed. Re-measured after those fixes on
    # `put the bowl on the plate` (3 episodes each):
    #     gain 1.0 -> 3/3 accepted, jerk within 4% of the demonstrations
    #     gain 1.5 -> 3/3, jerk +3%
    #     gain 2.0 -> 3/3, jerk +16%
    # so the smaller gain completes the task and the doubled one was over-driving the labels.
    parser.add_argument("--pos-gain", type=float, default=1.0)
    parser.add_argument("--smooth-actions", type=int, default=1,
                        help="moving-average width applied to the stored action labels "
                             "(1 = store the executed command unchanged)")
    parser.add_argument("--mix", default="robot_init:1.0,object_layout:0.0",
                        help="source mix, e.g. robot_init:0.5,object_layout:0.5")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true",
                        help="delete existing *.npz in --out first")
    # Sharding is what makes this parallel: generation is one independent job per task, so
    # N processes take `tasks[shard::shards]` and never touch the same episode.
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    return parser.parse_args(argv)


def task_entries(args) -> list[dict]:
    if args.task:
        if not args.suite:
            raise SystemExit("--task needs --suite")
        if not args.data_root:
            raise SystemExit("--data-root (or $DATA_ROOT) is required with --task")
        root = Path(args.data_root)
        suite_dir = next((child for child in sorted(root.iterdir())
                          if child.is_dir() and child.name.startswith(args.suite)), None)
        if suite_dir is None:
            raise SystemExit(f"no LeRobot directory for suite {args.suite!r} under {root}")
        return [{"suite": args.suite, "task": task, "lerobot_dir": str(suite_dir)}
                for task in args.task]
    if not args.data_root:
        raise SystemExit("--data-root (or $DATA_ROOT) is required with --data-mix")
    if not args.bddl_root and not args.libero_home:
        raise SystemExit("--bddl-root or --libero-home is required")
    bddl_root = Path(args.bddl_root or Path(args.libero_home) / "libero" / "libero" / "bddl_files")
    return tasks_from_data_mix(data_root_dir=Path(args.data_root), data_mix=args.data_mix,
                               bddl_root=bddl_root, tasks_per_suite=args.tasks_per_suite)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.libero_home:
        raise SystemExit("LIBERO_HOME (or --libero-home) is required for init_files")
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        stale = list(out.glob("*.npz"))
        for path in stale:
            path.unlink()
        print(f"cleared {len(stale)} stale episode(s) from {out}")

    bddl_root = Path(args.bddl_root or Path(args.libero_home) / "libero" / "libero" / "bddl_files")
    tasks = task_entries(args)
    if args.shards > 1:
        if not 0 <= args.shard < args.shards:
            raise SystemExit(f"--shard must be in [0, {args.shards}), got {args.shard}")
        tasks = tasks[args.shard :: args.shards]
        print(f"shard {args.shard}/{args.shards}: {len(tasks)} task(s) -- "
              f"{', '.join(entry['task'][:40] for entry in tasks)}", flush=True)
        if not tasks:
            (Path(args.out) / "manifest.json").write_text(json.dumps(
                {"args": vars(args), "tasks": [], "episodes": 0}, indent=2))
            return 0
    sources = load_task_sources(libero_root=Path(args.libero_home), bddl_root=bddl_root,
                                tasks=tasks, action_horizon=8, max_episodes=4)
    if not sources:
        raise SystemExit("no usable task source (missing init_files, bddl, or episodes)")

    mix = {}
    for entry in args.mix.split(","):
        if not entry:
            continue
        key, _, value = entry.partition(":")
        mix[key] = float(value or 1.0)
    total = max(1e-9, sum(mix.values()))
    robot_share = mix.get("robot_init", 0.5) / total

    import numpy as np

    rng = np.random.default_rng(args.seed)
    report = []
    for source in sources:
        started = time.time()
        worker = LiberoRolloutWorker(source.bddl_file, resolution=args.resolution,
                                     seed=int(rng.integers(0, 2**31 - 1)),
                                     pos_gain=args.pos_gain)
        renderer = None
        if args.variants > 0:
            objects = [getattr(obj, "name", "")
                       for obj in (getattr(worker.env.env, "objects", None) or [])]
            renderer = LiberoSceneRenderer(worker.env, protected_objects=objects)
            worker.renderer = renderer
        accepted = 0
        attempts = 0
        limit = args.attempts or max(20, args.episodes * 6)
        try:
            while accepted < args.episodes and attempts < limit:
                attempts += 1
                if not source.pairs:
                    break
                init_index, ref_index = source.pairs[int(rng.integers(0, len(source.pairs)))]
                base = source.init_states[init_index]
                reference = source.references[ref_index]
                if rng.random() < robot_share:
                    variant = robot_init_variants(base, source.slots, rng, 1,
                                                  args.robot_init_scale)[0]
                    moved, applied, origin = (), reference, "robot_init"
                else:
                    variant, moved_objects, delta = object_layout_variants(
                        base, source.slots, rng, 1, 0.05)[0]
                    moved = tuple(moved_objects)
                    applied, origin = reference.translated(delta), "object_layout"
                demo = worker.rollout(variant, applied, suite=source.suite, task=source.task,
                                      source=origin,
                                      seed=int(rng.integers(0, 2**31 - 1)),
                                      moved=moved, record_images=True)
                if not demo.success:
                    continue
                if args.smooth_actions > 1:
                    width = int(args.smooth_actions)
                    kernel = np.ones(width) / width
                    demo.actions = np.stack(
                        [np.convolve(demo.actions[:, dim], kernel, mode="same")
                         for dim in range(demo.actions.shape[1])], axis=1
                    )
                if renderer is not None:
                    for _ in range(args.variants):
                        perturbation = sample_perturbation(rng)
                        demo.perturbed_variants.append(
                            {"images": worker.render_pair(demo, perturbation),
                             "perturbation": perturbation.as_dict()}
                        )
                    demo.perturbation = demo.perturbed_variants[0]["perturbation"]
                path = write_episode(out, demo, accepted)
                accepted += 1
                print(f"  [{source.suite}/{source.task}] +{path.name} "
                      f"({demo.length} frames, attempts {attempts})", flush=True)
        finally:
            worker.close()
        report.append({"suite": source.suite, "task": source.task, "accepted": accepted,
                       "attempts": attempts,
                       "yield": round(accepted / attempts, 3) if attempts else 0.0,
                       "seconds": round(time.time() - started, 1)})
        print(f"[{source.suite}] {source.task}: {accepted}/{attempts} = "
              f"{report[-1]['yield']:.0%} in {report[-1]['seconds']}s", flush=True)

    manifest = {"created": time.strftime("%F %T"), "args": vars(args), "tasks": report,
                "shard": args.shard, "shards": args.shards,
                "episodes": sum(row["accepted"] for row in report)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    total = manifest["episodes"]
    print(f"\nwrote {total} episode(s) to {out}")
    print(f"{'suite':<14}{'task':<44}{'accepted':>10}{'yield':>8}")
    for row in report:
        print(f"{row['suite']:<14}{row['task'][:42]:<44}{row['accepted']:>10}{row['yield']:>7.0%}")
    # 0 = episodes written, 3 = ran correctly but accepted nothing (a task whose
    # demonstration this controller cannot reproduce), 1 = no usable task source. The
    # wrapper turns 3 into a warning: sharding 8 tasks over 8 shards means every unfruitful
    # task fails its own shard, and that must not mark the whole generation run failed.
    return 0 if total else 3


if __name__ == "__main__":
    sys.exit(main())
