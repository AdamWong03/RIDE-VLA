#!/usr/bin/env python3
"""Build the offline same-state pair cache of every LIBERO suite, one process per GPU.

`ecsd.data.render_cache` owns the episode format and the yield report of *one* suite and an
optional ``--tasks`` subset. This driver is the node-level wrapper a cluster job runs: it splits
the **tasks** -- not the suites -- across the ranks, because the suites are not the same size
(libero_10 carries 87k of the 245k frames of the four suites), gives every rank its own
directory, and merges the per-rank reports into the suite manifests.

    # rank r of N, on the EGL device that rank owns
    MUJOCO_EGL_DEVICE_ID=$r python scripts/build_pairs.py \\
        --data-root "$DATA" --out "$PAIRS" --rank $r --world $N

    # after every rank exits
    python scripts/build_pairs.py --data-root "$DATA" --out "$PAIRS" --merge

Layout: ``<out>/<suite><suffix>/part<rank>of<world>/*.npz`` and, after the merge,
``<out>/<suite><suffix>/manifest.json`` plus ``<out>/build.json`` (the default root
``pairs_v2`` gives suffix ``_pairs_v2``). `ecsd.data.cache.EpisodeCache` reads recursively,
so training passes ``--out`` as its ``--data`` root.

Three properties this wrapper is responsible for:

* **Load balance by recorded frames, not by task count.** Longest-processing-time-first over the
  per-task frame totals from ``meta/episodes.jsonl`` (free to read) instead of a round robin:
  libero_10 tasks are 2-4x longer than libero_goal tasks, and a task costs one render per frame
  per branch.
* **One directory per rank.** ``render_cache.prepare_out`` deletes the episodes it finds and the
  manifest is rewritten after every task, so two ranks sharing a directory would race on both.
* **Restartability.** A task already recorded in its part manifest, with every file still on
  disk, is skipped; a task that was interrupted has its half-written ``.npz`` files removed
  before it is rebuilt, because ``write_episode`` writes in place and a killed job can leave a
  truncated archive that would only fail later, in training.

The perturbation seed is derived per task (``--seed`` mixed with the suite and task name), so a
task's variants do not depend on which rank built it or on the order ranks finished in.
"""
from __future__ import annotations

import argparse
import heapq
import json
import logging
import os
import sys
import time
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ecsd.data.index import (LeRobotEpisode, read_lerobot_episode_arrays,
                             read_lerobot_episodes)
from ecsd.data.pairs import DEFAULT_CONFIG as PAIR_DEFAULT_CONFIG
from ecsd.data.pairs import PairedPerturbationSampler
from ecsd.data.render_cache import MANIFEST, SOURCE, build_task, write_manifest

LOG = logging.getLogger("build_pairs")

#: The four suites, by their short name. The directory name of the LeRobot copy and the file name
#: of ``norm_stats.json`` both carry the ``_no_noops_1.0.0_lerobot`` suffix this appends.
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")

SUFFIX = "_no_noops_1.0.0_lerobot"


def suite_name(short: str) -> str:
    """``libero_goal`` -> ``libero_goal_no_noops_1.0.0_lerobot``."""
    return short if short.endswith(SUFFIX) else f"{short}{SUFFIX}"


def short_name(suite: str) -> str:
    """``libero_goal_no_noops_1.0.0_lerobot`` -> ``libero_goal``."""
    return suite[: -len(SUFFIX)] if suite.endswith(SUFFIX) else suite


def task_seed(seed: int, suite: str, task: str) -> int:
    """A draw sequence per task: the same variants whatever rank or order built the task."""
    digest = zlib.crc32(f"{suite}/{task}".encode())
    return (int(seed) * 1_000_003 + digest) % (2**31 - 1)


@dataclass(frozen=True)
class Job:
    """One task, and what it costs: its recorded frames, i.e. renders per branch."""

    suite: str
    task: str
    frames: int

    @property
    def name(self) -> str:
        return f"{self.suite}/{self.task}"


def frames_by_task(episodes: list[LeRobotEpisode]) -> dict[str, int]:
    """Task -> recorded frames, from ``meta/episodes.jsonl`` alone (no HDF5, no simulator)."""
    weights: dict[str, int] = {}
    for episode in episodes:
        for task in episode.tasks:
            weights[task] = weights.get(task, 0) + int(episode.length)
    return weights


def plan(suites: list[str], weights: dict[str, dict[str, int]], world: int) -> list[list[Job]]:
    """Assign every task to a rank, balancing recorded frames (longest-processing-time-first).

    ``weights`` is ``{short suite: {task: frames}}``. Ties break on the suite and task name so two
    runs with the same inputs produce the same assignment.
    """
    if world < 1:
        raise ValueError(f"world must be >= 1, got {world}")
    jobs = sorted(
        (Job(suite, task, frames) for suite, tasks in weights.items() for task, frames in tasks.items()),
        key=lambda job: (-job.frames, job.suite, job.task),
    )
    heap = [(0, rank) for rank in range(world)]
    heapq.heapify(heap)
    assigned: list[list[Job]] = [[] for _ in range(world)]
    for job in jobs:
        load, rank = heapq.heappop(heap)
        assigned[rank].append(job)
        heapq.heappush(heap, (load + job.frames, rank))
    return assigned


def part_dir(out: Path, suite: str, rank: int, world: int) -> Path:
    return Path(out) / f"{short_name(suite)}{pair_suffix(out)}" / f"part{rank}of{world}"


def pair_suffix(out: Path) -> str:
    """The per-suite directory suffix, taken from the cache root so a v2 cache says v2."""
    name = Path(out).name
    return "_" + name if name.startswith("pairs_v") else "_pairs_v2"


def read_episodes(data_root: Path, suites: list[str]) -> dict[str, list[LeRobotEpisode]]:
    return {short: read_lerobot_episodes(Path(data_root) / suite_name(short)) for short in suites}


def read_suite_arrays(data_root: Path, suite: str,
                      episodes: list[LeRobotEpisode]) -> tuple[dict, dict]:
    """The LeRobot side's own states and actions, for the same-length pairing tie-break.

    Frame counts alone leave same-length demos ambiguous, and the HDF5 copy and the LeRobot
    conversion do not always list them in the same order. Reading these once per suite is what lets
    ``pair_demos_with_episodes`` identify the demo by its recorded trajectory instead of by order.
    """
    return read_lerobot_episode_arrays(Path(data_root) / suite_name(suite), episodes)


def suite_manifest(
    *, suite: str, data_root: Path, out: Path, variants: int, resolution: int, seed: int,
    category_shares: dict[str, float], tasks: dict[str, dict], parts: list[str],
    pair_action_tolerance: float | None = None,
) -> dict:
    """The same keys ``render_cache.main`` writes, so one reader works for both."""
    kept = sum(report["episodes_kept"] for report in tasks.values())
    frames = sum(report["frames"] for report in tasks.values())
    by_category: Counter[str] = Counter()
    for report in tasks.values():
        by_category.update(report["by_category"])
    return {
        "suite": suite,
        "lerobot_root": str(Path(data_root) / suite_name(short_name(suite))),
        "hdf5_root": str(Path(data_root) / "hdf5"),
        "out": str(Path(out) / f"{short_name(suite)}{pair_suffix(out)}"),
        "pair_action_tolerance": pair_action_tolerance,
        "source": SOURCE,
        "resolution": resolution,
        "variants": variants,
        "seed": seed,
        "perturbation_seed": f"per-task: crc32(suite/task) mixed with {seed}",
        "category_shares": dict(category_shares),
        "parts": parts,
        "tasks": tasks,
        "totals": {"episodes_kept": kept, "frames": frames,
                   "by_category": dict(sorted(by_category.items()))},
    }


# ------------------------------------------------------------------ one rank
def prune_task_episodes(directory: Path, task: str) -> int:
    """Delete half-written episodes of ``task`` -- safe because the name carries the task."""
    removed = 0
    for path in Path(directory).glob("*.npz"):
        if path.stem.split("__")[1:2] == [task.replace(" ", "_")[:60]]:
            path.unlink()
            removed += 1
    return removed


def build_rank(args: argparse.Namespace) -> int:
    data_root, out = Path(args.data_root), Path(args.out)
    suites = args.suites
    world = args.world
    if not 0 <= args.rank < world:
        raise SystemExit(f"--rank {args.rank} is outside --world {world}")

    episodes = read_episodes(data_root, suites)
    # one read per suite: the same-length pairing tie-break needs this suite's own arrays
    arrays = {short: read_suite_arrays(data_root, short, episodes[short]) for short in suites}
    weights = {short: frames_by_task(found) for short, found in episodes.items()}
    mine = plan(suites, weights, world)[args.rank]
    if args.limit_tasks:
        mine = mine[: args.limit_tasks]
    planned = sum(job.frames for job in mine)
    LOG.info("rank %d/%d: %d task(s), %d recorded frames", args.rank, world, len(mine), planned)
    if not mine:
        return 0

    finished_frames = 0
    started = time.perf_counter()
    for job in mine:
        directory = part_dir(out, job.suite, args.rank, world)
        directory.mkdir(parents=True, exist_ok=True)
        manifest_path = directory / MANIFEST
        manifest = (json.loads(manifest_path.read_text())
                    if manifest_path.is_file() else
                    suite_manifest(suite=suite_name(job.suite), data_root=data_root, out=out,
                                   variants=args.variants, resolution=args.resolution, seed=args.seed,
                                   pair_action_tolerance=args.pair_action_tolerance,
                                   category_shares=dict(
                                       PairedPerturbationSampler(
                                           {"category_probs": PAIR_DEFAULT_CONFIG["category_probs"]}, seed=0
                                       ).category_probs
                                   ),
                                   tasks={}, parts=[f"part{args.rank}of{world}"]))
        recorded = manifest["tasks"].get(job.task)
        if recorded and all((directory / name).is_file() for name in recorded["files"]):
            LOG.info("[%s] already built (%d episode(s)), skipping", job.name, recorded["episodes_kept"])
            finished_frames += job.frames
            continue
        manifest["tasks"].pop(job.task, None)
        dropped = prune_task_episodes(directory, job.task)
        if dropped:
            LOG.warning("[%s] removed %d half-written episode(s) from an earlier attempt",
                        job.name, dropped)

        seed = task_seed(args.seed, job.suite, job.task)
        # The sampler offsets its seed by $RANK so DDP ranks draw different variants for the same
        # sample. Here the per-task seed already makes the draws distinct and the *cache* must not
        # depend on whether the job exported RANK, so the offset is neutralised around construction.
        exported_rank = os.environ.pop("RANK", None)
        try:
            sampler = PairedPerturbationSampler(
                {"category_probs": PAIR_DEFAULT_CONFIG["category_probs"]}, seed=seed)
        finally:
            if exported_rank is not None:
                os.environ["RANK"] = exported_rank
        began = time.perf_counter()
        report = build_task(
            out=directory,
            hdf5_root=data_root / "hdf5",
            suite=suite_name(job.suite),
            task=job.task,
            episodes=episodes[job.suite],
            episode_states=arrays[job.suite][0],
            episode_actions=arrays[job.suite][1],
            variants=args.variants,
            resolution=args.resolution,
            seed=seed,
            sampler=sampler,
            action_tolerance=args.pair_action_tolerance,
        )
        report["rank"] = args.rank
        report["seconds"] = round(time.perf_counter() - began, 1)
        report["effective_rate"] = round(sampler.stats(renderer=True)["effective_rate"], 4)
        report["by_category"] = dict(sorted(report["by_category"].items()))
        manifest["tasks"][job.task] = report
        by_category: Counter[str] = Counter()
        for entry in manifest["tasks"].values():
            by_category.update(entry["by_category"])
        manifest["totals"] = {
            "episodes_kept": sum(entry["episodes_kept"] for entry in manifest["tasks"].values()),
            "frames": sum(entry["frames"] for entry in manifest["tasks"].values()),
            "by_category": dict(sorted(by_category.items())),
        }
        write_manifest(directory, manifest)

        finished_frames += report["frames"]
        elapsed = time.perf_counter() - started
        rate = finished_frames / max(elapsed, 1e-9)
        eta = (planned - finished_frames) / max(rate, 1e-9)
        LOG.info("[%s] %d frame(s), %d episode(s) in %.1fs | rank %d: %d/%d frames, %.1f frames/s, "
                 "eta %.0f min", job.name, report["frames"], report["episodes_kept"],
                 report["seconds"], args.rank, finished_frames, planned, rate, eta / 60)
    LOG.info("rank %d/%d done: %d frame(s) in %.1f min", args.rank, world, finished_frames,
             (time.perf_counter() - started) / 60)
    return 0


# ------------------------------------------------------------------- the merge
def verify_episode(path: Path) -> None:
    """The archive opens and carries the arrays the reader slices; catches a truncated write."""
    with np.load(path, allow_pickle=False) as handle:
        proprio = handle["proprio"]
        actions = handle["actions"]
        if proprio.ndim != 2 or actions.shape[0] != proprio.shape[0]:
            raise ValueError(
                f"{path}: proprio/action shapes disagree: {proprio.shape} vs {actions.shape}")


def merge(args: argparse.Namespace) -> int:
    """Fold the per-rank reports into one manifest per suite and a ``build.json`` for the run."""
    data_root, out = Path(args.data_root), Path(args.out)
    report: dict = {"source": SOURCE, "out": str(out), "commit": args.commit,
                    "pair_action_tolerance": args.pair_action_tolerance,
                    "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "suites": {}}
    failures: list[str] = []
    for short in args.suites:
        suite = suite_name(short)
        suite_dir = out / f"{short}{pair_suffix(out)}"
        parts = sorted(suite_dir.glob("part*of*/manifest.json"))
        if not parts:
            failures.append(f"{short}: no part manifest under {suite_dir}")
            continue
        tasks: dict[str, dict] = {}
        shares: dict[str, float] = {}
        variants: set[int] = set()
        seeds: set[int] = set()
        resolution: set[int] = set()
        suite_failures: list[str] = []
        for path in parts:
            payload = json.loads(path.read_text())
            if payload.get("suite") != suite:
                suite_failures.append(f"{path}: suite {payload.get('suite')!r} is not {suite!r}")
            shares = shares or payload["category_shares"]
            variants.add(int(payload["variants"]))
            seeds.add(int(payload["seed"]))
            resolution.add(int(payload["resolution"]))
            for name, recorded in payload["tasks"].items():
                if name in tasks:
                    suite_failures.append(f"{short}: task {name!r} built twice ({path.parent.name})")
                    continue
                tasks[name] = recorded

        expected = frames_by_task(read_lerobot_episodes(data_root / suite))
        missing = sorted(set(expected) - set(tasks))
        paths = {path.name: path for path in suite_dir.rglob("*.npz")}
        recorded_files = {name for recorded in tasks.values() for name in recorded["files"]}
        absent = sorted(recorded_files - set(paths))
        orphans = sorted(set(paths) - recorded_files)
        broken: list[str] = []
        for name in sorted(recorded_files & set(paths)):
            try:
                verify_episode(paths[name])
            except Exception as error:  # report every one, not just the first
                broken.append(f"{name}: {error}")

        for name in orphans:  # a killed task's leftovers; they belong to no report
            paths[name].unlink()
        if missing:
            suite_failures.append(f"{short}: {len(missing)} task(s) unresolved: {missing[:3]}")
        if absent:
            suite_failures.append(f"{short}: {len(absent)} recorded episode(s) missing from disk")
        if broken:
            suite_failures.append(f"{short}: {len(broken)} unreadable episode(s): {broken[:2]}")
        if len(variants) != 1 or len(seeds) != 1 or len(resolution) != 1:
            suite_failures.append(f"{short}: parts disagree on variants/seed/resolution: "
                                  f"{sorted(variants)}/{sorted(seeds)}/{sorted(resolution)}")
        if suite_failures:
            failures.extend(suite_failures)
            continue
        share_total = sum(float(v) for v in shares.values())
        if share_total > 0 and abs(share_total - 1.0) > 1e-6:
            shares = {k: float(v) / share_total for k, v in shares.items()}

        merged = suite_manifest(suite=suite, data_root=data_root, out=out, variants=variants.pop(),
                                resolution=resolution.pop(), seed=seeds.pop(),
                                category_shares=shares, tasks=tasks,
                                parts=[path.parent.name for path in parts])
        merged.update({"commit": args.commit, "built": report["built"],
                       "pruned_orphans": len(orphans),
                       "expected_frames": sum(expected.values())})
        write_manifest(suite_dir, merged)
        report["suites"][short] = {
            "tasks": len(tasks), "episodes": merged["totals"]["episodes_kept"],
            "frames": merged["totals"]["frames"], "expected_frames": sum(expected.values()),
            "by_category": merged["totals"]["by_category"], "parts": merged["parts"],
            "seconds": sum(recorded.get("seconds", 0.0) for recorded in tasks.values()),
        }
        LOG.info("[%s] merged %d part(s): %d task(s), %d episode(s), %d/%d frames, %s",
                 short, len(parts), len(tasks), merged["totals"]["episodes_kept"],
                 merged["totals"]["frames"], sum(expected.values()),
                 dict(sorted(merged["totals"]["by_category"].items())))

    if report["suites"]:
        episodes = sum(entry["episodes"] for entry in report["suites"].values())
        frames = sum(entry["frames"] for entry in report["suites"].values())
        categories: Counter[str] = Counter()
        for entry in report["suites"].values():
            categories.update(entry["by_category"])
        report["totals"] = {"episodes": episodes, "frames": frames,
                            "by_category": dict(sorted(categories.items())),
                            "task_seconds": round(sum(entry["seconds"] for entry in
                                                      report["suites"].values()), 1)}
        out.mkdir(parents=True, exist_ok=True)
        (out / "build.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        LOG.info("build.json: %d suite(s), %d episode(s), %d frame(s), categories %s",
                 len(report["suites"]), episodes, frames, dict(sorted(categories.items())))
    if failures:
        for failure in failures:
            LOG.error("%s", failure)
        return 1
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="the LIBERO data root: holds <suite>_no_noops_1.0.0_lerobot/ and hdf5/")
    parser.add_argument("--out", type=Path, required=True,
                        help="pair cache root; training passes this as --data")
    parser.add_argument("--suites", default=",".join(SUITES),
                        help=f"comma-separated short suite names (default {','.join(SUITES)})")
    parser.add_argument("--rank", type=int, default=0, help="this process's rank")
    parser.add_argument("--world", type=int, default=1, help="processes splitting the tasks")
    parser.add_argument("--variants", type=int, default=4, help="perturbed branches per frame (K)")
    parser.add_argument("--resolution", type=int, default=224, help="render resolution, square")
    parser.add_argument("--seed", type=int, default=0, help="perturbation seed, mixed per task")
    parser.add_argument("--limit-tasks", type=int, default=0,
                        help="build at most N tasks on this rank (smoke test)")
    parser.add_argument("--pair-action-tolerance", type=float, default=0.05,
                        help="reject a length-paired episode whose demo does not reproduce its "
                             "actions to this residual (correct pairs score ~1e-8)")
    parser.add_argument("--merge", action="store_true",
                        help="merge the part manifests and write build.json instead of building")
    parser.add_argument("--commit", default="unknown", help="git commit recorded in build.json")
    args = parser.parse_args(argv)
    args.suites = [name.strip() for name in str(args.suites).split(",") if name.strip()]
    unknown = [name for name in args.suites if short_name(name) not in SUITES]
    if unknown:
        raise SystemExit(f"unknown suite(s) {unknown}; known: {list(SUITES)}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    return merge(args) if args.merge else build_rank(args)


if __name__ == "__main__":
    raise SystemExit(main())
