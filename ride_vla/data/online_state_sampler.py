"""Mix generated physical-state episodes into a training batch (Level 1 sampling).

Level 1 of docs/PAIRED_FLOW_SD.md: a fraction of each batch is not a recorded LIBERO frame
but a rollout from a perturbed state that the task's own success predicate accepted.

The pairing question is deliberately not asked. An init state and a reference trajectory
are drawn independently from the *same task*; if they do not belong together the rollout
fails and is discarded, so a wrong draw costs simulator time, never label quality. What
makes a generated sample valid is that the robot accomplished the task, not that it matches
some recorded episode.

Everything MuJoCo-side runs in the pool's producer thread (see
``online_demo_generator``); the training step only ever reads finished numpy arrays, so a
rollout never lands inside a forward pass.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from ride_vla.data.online_demo_generator import GeneratedDemo, LiberoRolloutWorker, OnlineDemoPool
from ride_vla.data.trajectory_retargeter import (
    ReferenceTrajectory,
    discover_joint_slots,
    object_layout_variants,
    read_init_states,
    robot_init_variants,
)

LOG = logging.getLogger(__name__)


@dataclass
class TaskSource:
    """Everything one task needs to generate new episodes."""

    suite: str
    task: str
    bddl_file: Path
    init_states: np.ndarray
    references: list[ReferenceTrajectory]
    #: Joint slots, discovered once at load time (the producer thread must not build envs
    #: for introspection, and the training thread must not build them at all).
    slots: list = field(default_factory=list)


def load_task_sources(
    *,
    libero_root: Path,
    bddl_root: Path,
    tasks: Sequence[dict],
    action_horizon: int = 8,
    max_episodes: int = 12,
) -> list[TaskSource]:
    """Resolve the configured task list into rollouts-ready sources.

    ``tasks`` entries look like ``{"suite": "libero_goal", "task": "put the cream cheese in
    the bowl", "lerobot_dir": "..."}``; the reference trajectories come from the LeRobot
    dataset (``observation.state`` is the absolute eef pose), so no HDF5 is needed.
    """
    import pyarrow.parquet as pq

    sources: list[TaskSource] = []
    for entry in tasks:
        suite, task = str(entry["suite"]), str(entry["task"])
        lerobot_dir = Path(entry["lerobot_dir"])
        bddl_file = Path(bddl_root) / suite / f"{task.replace(' ', '_')}.bddl"
        if not bddl_file.is_file():
            LOG.warning(f"[state] no bddl for {suite}/{task}: {bddl_file}")
            continue
        init_states = read_init_states(suite, task.replace(" ", "_"), libero_root)

        wanted = None
        episodes_file = lerobot_dir / "meta" / "episodes.jsonl"
        if episodes_file.is_file():
            import json
            wanted = {
                int(json.loads(line)["episode_index"])
                for line in episodes_file.read_text().splitlines()
                if line.strip() and task in json.loads(line).get("tasks", [])
            }
        references: list[ReferenceTrajectory] = []
        for parquet in sorted(lerobot_dir.glob("data/*/*.parquet")):
            table = pq.read_table(parquet, columns=["episode_index", "observation.state", "action"])
            index = np.asarray(table["episode_index"])
            for episode_index in np.unique(index):
                if wanted is not None and int(episode_index) not in wanted:
                    continue
                mask = index == episode_index
                state = np.stack([np.asarray(x) for x in np.asarray(table["observation.state"])[mask]])
                action = np.stack([np.asarray(x) for x in np.asarray(table["action"])[mask]])
                if len(state) < action_horizon + 1:
                    continue
                references.append(ReferenceTrajectory(
                    position=state[:, 0:3], axisangle=state[:, 3:6], gripper=action[:, 6]))
                if len(references) >= max_episodes:
                    break
            if len(references) >= max_episodes:
                break
        if not references:
            LOG.warning(f"[state] no reference trajectory for {suite}/{task} in {lerobot_dir}")
            continue
        worker = LiberoRolloutWorker(bddl_file, resolution=64)
        try:
            slots = discover_joint_slots(worker.env.sim.model)
        finally:
            worker.close()
        sources.append(TaskSource(suite=suite, task=task, bddl_file=bddl_file,
                                  init_states=init_states, references=references, slots=slots))
        LOG.info(f"[state] {suite}/{task}: {len(init_states)} init states, {len(references)} references")
    return sources


class OnlineStateSampler:
    """Owns one pool per task and swaps a fraction of the batch for generated episodes."""

    def __init__(
        self,
        sources: Sequence[TaskSource],
        *,
        mix: dict[str, float] | None = None,
        capacity: int = 24,
        resolution: int = 256,
        robot_init_scale: float = 0.15,
        object_radius: float = 0.05,
        action_horizon: int = 8,
        seed: int = 0,
        per_rank_offset: int = 0,
    ):
        self.sources = list(sources)
        self.mix = dict(mix or {"robot_init": 0.5, "object_layout": 0.5})
        self.action_horizon = int(action_horizon)
        self.capacity = int(capacity)
        self.resolution = int(resolution)
        self.robot_init_scale = float(robot_init_scale)
        self.object_radius = float(object_radius)
        self.rng = np.random.default_rng(int(seed) + 1_000_003 * int(per_rank_offset))
        self.pools: list[OnlineDemoPool] = []
        self.available = False

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> "OnlineStateSampler":
        for source in self.sources:
            pool = OnlineDemoPool(
                spec_factory=self._make_spec_factory(source),
                worker_factory=lambda s=source: LiberoRolloutWorker(
                    s.bddl_file, resolution=self.resolution,
                    seed=int(self.rng.integers(0, 2**31 - 1))),
                suite=source.suite,
                task=source.task,
                capacity=self.capacity,
                seed=int(self.rng.integers(0, 2**31 - 1)),
                record_images=True,
            )
            pool.start()
            self.pools.append(pool)
        self.available = bool(self.pools)
        LOG.info(f"[state] started {len(self.pools)} rollout pool(s); "
                 f"mix={self.mix}, capacity={self.capacity} each")
        return self

    def stop(self) -> None:
        for pool in self.pools:
            pool.stop()
        self.pools = []

    # -- producer spec -----------------------------------------------------
    def _make_spec_factory(self, source: TaskSource):
        total = max(1e-9, sum(self.mix.values()))
        robot_share = self.mix.get("robot_init", 0.5) / total

        def factory(rng: np.random.Generator):
            base = source.init_states[int(rng.integers(0, len(source.init_states)))]
            reference = source.references[int(rng.integers(0, len(source.references)))]
            if rng.random() < robot_share:
                variant = robot_init_variants(base, source.slots, rng, 1, self.robot_init_scale)[0]
                return variant, reference, "robot_init", ()
            variant, moved, delta = object_layout_variants(base, source.slots, rng, 1, self.object_radius)[0]
            # Carry the end-effector path along with the object it was reaching for: the
            # same grasp approach, displaced by the object's displacement.
            return variant, reference.translated(delta), "object_layout", moved
        return factory

    # -- consumer ----------------------------------------------------------
    def substitute(self, examples: list[dict], share: float) -> tuple[list[dict], dict]:
        """Replace up to ``share`` of ``examples`` with generated episodes.

        Returns the batch and a small info dict for logging. Nothing is invented when the
        pools have not produced yet: the batch is returned unchanged and ``realized`` says
        so, which is what makes the configured share auditable.
        """
        if not self.available or share <= 0 or not examples:
            return examples, {"requested": share, "realized": 0.0, "available": 0}
        count = int(round(share * len(examples)))
        if count <= 0:
            return examples, {"requested": share, "realized": 0.0, "available": sum(p.available for p in self.pools)}
        order = self.rng.permutation(len(self.pools))
        out = list(examples)
        filled = 0
        for slot in self.rng.permutation(len(examples))[:count]:
            for pool_index in order:
                demo = self.pools[pool_index].sample()
                if demo is None:
                    continue
                built = self._example_from_demo(demo)
                if built is not None:
                    out[int(slot)] = built
                    filled += 1
                break
        available = sum(p.available for p in self.pools)
        return out, {"requested": share, "realized": filled / len(examples),
                     "available": available, "filled": filled}

    def _example_from_demo(self, demo: GeneratedDemo) -> dict | None:
        horizon = self.action_horizon
        if demo.length < horizon + 1:
            return None
        start = int(self.rng.integers(0, demo.length - horizon))
        from PIL import Image

        images = [Image.fromarray(demo.images[key][start]) for key in demo.images]
        if not images:
            return None
        return {
            "image": images,
            "lang": demo.task,
            "state": np.asarray(demo.proprio[start], dtype=np.float32),
            "action": np.asarray(demo.actions[start:start + horizon], dtype=np.float32),
            "_source": demo.source,
        }

    def stats_dict(self) -> dict:
        produced = sum(p.stats.produced for p in self.pools)
        success = sum(p.stats.success for p in self.pools)
        return {
            "generated_demo_success_rate": (success / produced) if produced else 0.0,
            "generated_produced": produced,
            "generated_available": sum(p.available for p in self.pools),
        }

