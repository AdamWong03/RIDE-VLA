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

import os

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from ride_vla.data.dataset_space import DatasetSpace, example_from_demo
from ride_vla.data.online_demo_generator import (
    GeneratedDemo,
    LiberoRolloutWorker,
    OnlineDemoPool,
    forward_kinematics_eef,
    pair_init_states_with_references,
)
from ride_vla.data.trajectory_retargeter import (
    ReferenceTrajectory,
    discover_joint_slots,
    object_layout_variants,
    read_init_states,
    reference_trajectory,
    robot_init_variants,
)

LOG = logging.getLogger(__name__)


def _make_renderer(worker):
    """Build the scene renderer on the worker's own environment.

    Must be the same environment the rollout ran in: MuJoCo model edits (camera pose, light
    colour, material) are per-process state, and a second environment would render a
    slightly different scene (different object sampling) and break the pair.
    """
    from ride_vla.data.scene_renderer import LiberoSceneRenderer

    objects = [getattr(obj, "name", "") for obj in (getattr(worker.env.env, "objects", None) or [])]
    return LiberoSceneRenderer(worker.env, protected_objects=objects)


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
    #: ``(init_index, reference_index)`` pairs chosen by forward kinematics. Drawing the
    #: two independently -- what this module used to do -- means the arm starts somewhere
    #: the demonstration never did, and the rollout is discarded for a reason that has
    #: nothing to do with the perturbation under test.
    pairs: list[tuple[int, int]] = field(default_factory=list)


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
        bddl_file = resolve_bddl_file(Path(bddl_root), suite, task)
        if bddl_file is None:
            LOG.warning(f"[state] no bddl for {suite}/{task}")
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
                references.append(reference_trajectory(state, action))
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
            # Which of the 50 shipped init states is the one this demonstration started
            # from? Forward kinematics answers it without a rollout: the state whose
            # end-effector pose is closest to the reference's first row. Measured on
            # ``put the cream cheese in the bowl``: 0.6 cm, and a verbatim replay from
            # that state succeeds while the same replay from a random pick fails.
            eef = forward_kinematics_eef(worker.env, init_states)
        finally:
            worker.close()
        pairs = pair_init_states_with_references(eef, references)
        if not pairs:
            LOG.warning(f"[state] no init state is close enough to any reference for {suite}/{task}")
            continue
        sources.append(TaskSource(suite=suite, task=task, bddl_file=bddl_file,
                                  init_states=init_states, references=references,
                                  slots=slots, pairs=pairs))
        distances = [float(np.linalg.norm(eef[i] - references[r].position[0])) for i, r in pairs]
        LOG.info(f"[state] {suite}/{task}: {len(init_states)} init states, "
                 f"{len(references)} references, {len(pairs)} matched pairs "
                 f"(median |delta eef| = {np.median(distances) * 100:.1f} cm)")
    return sources


class OnlineStateSampler:
    """Owns one pool per task and swaps a fraction of the batch for generated episodes."""

    def __init__(
        self,
        sources: Sequence[TaskSource],
        *,
        space: DatasetSpace,
        mix: dict[str, float] | None = None,
        capacity: int = 24,
        resolution: int = 256,
        robot_init_scale: float = 0.15,
        object_radius: float = 0.05,
        action_horizon: int = 8,
        seed: int = 0,
        per_rank_offset: int = 0,
        render_config: dict | None = None,
        refresh_every: int = 500,
        give_up_after: int = 20,
    ):
        self.sources = list(sources)
        self.space = space
        self.mix = dict(mix or {"robot_init": 0.5, "object_layout": 0.5})
        self.action_horizon = int(action_horizon)
        self.capacity = int(capacity)
        self.resolution = int(resolution)
        self.robot_init_scale = float(robot_init_scale)
        self.object_radius = float(object_radius)
        # Level-2 on generated episodes: the state is known, so camera / light / scene
        # material can be changed and re-rendered without any HDF5.
        self.render_config = dict(render_config or {})
        # One resident episode is replaced every `refresh_every` training steps: enough
        # turnover for a 30k-step arm (60 fresh episodes per task) at a background cost of
        # ~2 min in total, without the simulators running next to every step.
        self.refresh_every = int(refresh_every)
        self.give_up_after = int(give_up_after)
        self._substitute_calls = 0
        self.rng = np.random.default_rng(int(seed) + 1_000_003 * int(per_rank_offset))
        self.pools: list[OnlineDemoPool] = []
        self.available = False
        self.offered = 0
        self.substituted_samples = 0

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
                perturbation_config=self.render_config or None,
                renderer_factory=_make_renderer if self.render_config else None,
                render_variants=int(self.render_config.get("variants", 1) or 1),
                give_up_after=self.give_up_after,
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
        pairs = list(source.pairs)

        def factory(rng: np.random.Generator):
            # A matched pair, not two independent draws: the perturbation is then the only
            # difference between this rollout and the demonstration it came from.
            init_index, ref_index = pairs[int(rng.integers(0, len(pairs)))]
            base = source.init_states[init_index]
            reference = source.references[ref_index]
            if rng.random() < robot_share:
                variant = robot_init_variants(base, source.slots, rng, 1, self.robot_init_scale)[0]
                return variant, reference, "robot_init", ()
            variant, moved, delta = object_layout_variants(base, source.slots, rng, 1, self.object_radius)[0]
            # Carry the end-effector path along with the object it was reaching for: the
            # same grasp approach, displaced by the object's displacement. This is the
            # whole-trajectory variant; a per-phase retarget is the documented next step,
            # and moving an object by more than ~1 cm currently fails the success check
            # (measured 3 cm / 5 cm: both variants fail), which the pool then discards.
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
        self.offered += len(examples)
        self.substituted_samples += filled
        # Deliberate, paced turnover of the resident sets: see OnlineDemoPool._drain.
        self._substitute_calls += 1
        if filled and self.refresh_every > 0 and self._substitute_calls % self.refresh_every == 0:
            for pool in self.pools:
                if pool.refresh_one():
                    break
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
        # The frame, state and action chunk must all come from the same instant, and the
        # action must be expressed in the dataset's own space -- the loader normalizes
        # recorded samples but never a dict handed straight to the model.
        sample = example_from_demo(
            images=images,
            state=demo.proprio[start],
            actions=demo.actions[start:start + horizon],
            instruction=demo.task,
            space=self.space,
            source=demo.source,
        )
        if demo.perturbed_variants:
            # Same state, same action chunk, re-rendered observation: the pair the method
            # wants, built where the state is known instead of guessed. A variant is drawn
            # per sample, so one accepted episode yields as many distinct Level-2
            # perturbations as it has variants.
            variant = demo.perturbed_variants[
                int(self.rng.integers(0, len(demo.perturbed_variants)))
            ]
            images_pair = variant["images"]
            sample["_paired_image"] = [
                Image.fromarray(images_pair[key][start]) for key in images_pair
            ]
            sample["_paired_category"] = str(
                (variant.get("perturbation") or {}).get("category", "camera")
            )
        return sample

    @property
    def generated_sample_share(self) -> float:
        """Fraction of offered batch slots that were actually filled by a rollout."""
        return self.substituted_samples / self.offered if self.offered else 0.0

    def stats_dict(self) -> dict:
        produced = sum(p.stats.produced for p in self.pools)
        success = sum(p.stats.success for p in self.pools)
        by_source: dict[str, dict] = {}
        for pool in self.pools:
            for name, counts in pool.stats.by_source.items():
                entry = by_source.setdefault(name, {"produced": 0, "success": 0})
                entry["produced"] += counts[0]
                entry["success"] += counts[1]
        for entry in by_source.values():
            entry["rate"] = round(entry["success"] / entry["produced"], 4) if entry["produced"] else 0.0
        return {
            "generated_demo_success_rate": (success / produced) if produced else 0.0,
            "generated_sample_share": self.generated_sample_share,
            "generated_produced": produced,
            "generated_available": sum(p.available for p in self.pools),
            "generated_by_source": by_source,
            "generated_render_pairs": sum(p.stats.render_pairs for p in self.pools),
            "generated_render_variants": int(
                self.render_config.get("variants", 1) or 1
            ),
            "generated_refreshed": sum(p.stats.refreshed for p in self.pools),
            "generated_parked": [f"{p.suite}/{p.task}" for p in self.pools if p.stats.parked],
            "generated_render_errors": sum(p.stats.render_errors for p in self.pools),
        }



# ------------------------------------------------------------------- config glue
def resolve_bddl_file(bddl_root: Path, suite: str, task: str) -> Path | None:
    """The ``.bddl`` for a task, tolerating LIBERO-10's scene prefixes.

    ``libero_spatial``/``object``/``goal`` name the file exactly after the instruction
    (``pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate.bddl``), but
    ``libero_10`` prefixes the room and scene number
    (``LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_...bddl``). An exact-only
    lookup silently drops every LIBERO-10 task, which reads as "this suite has no tasks"
    rather than "the names do not match".
    """
    stem = task.strip().replace(" ", "_")
    exact = Path(bddl_root) / suite / f"{stem}.bddl"
    if exact.is_file():
        return exact
    directory = Path(bddl_root) / suite
    if not directory.is_dir():
        return None
    matches = sorted(directory.glob(f"*_{stem}.bddl"))
    return matches[0] if matches else None


def tasks_from_data_mix(
    *,
    data_root_dir: Path,
    data_mix: str,
    bddl_root: Path,
    tasks_per_suite: int = 0,
) -> list[dict]:
    """Resolve a StarVLA data mixture into ``{suite, task, lerobot_dir}`` entries.

    The mixture already names the four LIBERO LeRobot directories, and each one's
    ``meta/episodes.jsonl`` names the tasks it contains, so the task list does not have to
    be written out by hand (and cannot drift from the training data). A task with no
    ``.bddl`` file is skipped with a warning: without it there is no success predicate, so
    a rollout from that task could not be validated.
    """
    import json

    from starVLA.dataloader.gr00t_lerobot.registry import DATASET_NAMED_MIXTURES

    from ride_vla.data.libero_state_index import bddl_suite_name

    mixture = DATASET_NAMED_MIXTURES.get(data_mix)
    if mixture is None:
        raise KeyError(
            f"data_mix {data_mix!r} is not a registered mixture; "
            f"known: {sorted(DATASET_NAMED_MIXTURES)[:8]}..."
        )
    entries: list[dict] = []
    for dataset_name, _weight, _robot in mixture:
        if "libero" not in dataset_name:
            LOG.warning(f"[state] skipping non-LIBERO dataset in the mix: {dataset_name}")
            continue
        suite = bddl_suite_name(dataset_name)
        lerobot_dir = Path(data_root_dir) / dataset_name
        episodes = lerobot_dir / "meta" / "episodes.jsonl"
        if not episodes.is_file():
            LOG.warning(f"[state] no meta/episodes.jsonl under {lerobot_dir}; task list unknown")
            continue
        found: list[str] = []
        for line in episodes.read_text().splitlines():
            if not line.strip():
                continue
            for task in json.loads(line).get("tasks", []):
                if task not in found:
                    found.append(task)
        if tasks_per_suite:
            found = found[: int(tasks_per_suite)]
        for task in found:
            if resolve_bddl_file(Path(bddl_root), suite, task) is None:
                LOG.warning(f"[state] {suite}/{task}: no bddl, skipped")
                continue
            entries.append({"suite": suite, "task": task, "lerobot_dir": str(lerobot_dir)})
    LOG.info(f"[state] data_mix {data_mix}: {len(entries)} usable task(s)")
    return entries


def resolve_statistics(config, run_root_dir: Path | None, run_id: str | None) -> Path:
    """Where ``dataset_statistics.json`` lives for this run.

    The numbers are written by the trainer into the run directory, so a run that has not
    started yet cannot have them. Refusing is the point: without the statistics the
    generated actions cannot be mapped into the dataset's space, and an unmapped action
    chunk trains silently against the wrong scale (docs/PAIRED_FLOW_SD.md §5.2).
    """
    declared = config.get("statistics", None) if hasattr(config, "get") else None
    if declared:
        path = Path(str(declared)).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"physical_state.statistics points at a missing file: {path}")
        return path
    if run_root_dir is not None and run_id:
        candidate = Path(run_root_dir) / run_id / "dataset_statistics.json"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "physical_state is enabled but no dataset_statistics.json was found. Set "
        "framework.physical_state.statistics to a dataset_statistics.json (the trainer "
        "writes one into every run directory) -- generated actions must be expressed in "
        "the dataset's own normalized space."
    )


def build_sampler(
    *,
    config,
    data_root_dir: Path,
    data_mix: str,
    libero_root: Path,
    bddl_root: Path,
    run_root_dir: Path | None = None,
    run_id: str | None = None,
    seed: int = 0,
    per_rank_offset: int = 0,
) -> "OnlineStateSampler | None":
    """Build the Level-1 sampler from ``framework.physical_state``, or ``None`` if off.

    ``share: 0`` (the default) means the arm is unchanged: no simulator, no threads, no
    extra process. Everything that turns it on has a prerequisite that fails loudly rather
    than degrading into "generated samples are silently absent".

    ``cache: <dir>`` switches to the offline path: episodes produced earlier by
    ``tools/generate_episodes.py`` are read as arrays, so the training process never builds a
    MuJoCo environment, never renders and never runs a rollout (see ``episode_cache``).
    """
    cfg = config or {}
    share = float(cfg.get("share", 0.0) or 0.0)
    if share <= 0:
        return None
    space = DatasetSpace.from_statistics(resolve_statistics(cfg, run_root_dir, run_id))
    cache = cfg.get("cache", None)
    certified = dict(cfg.get("certified", None) or {})
    if certified:
        if not cache:
            raise ValueError("physical_state.certified needs physical_state.cache (the actors' output)")
        from ride_vla.data.episode_cache import CertifiedStateSampler, EpisodeCache

        world = max(int(os.environ.get("WORLD_SIZE", "1")), 1)
        return CertifiedStateSampler(
            EpisodeCache(
                Path(str(cache)),
                max_resident=int(cfg.get("cache_resident", 100_000)),
                max_bytes=int(float(cfg.get("cache_max_gib", 16)) * 2**30),
                shard=(per_rank_offset % world, world),
            ),
            space=space,
            teacher_id=str(certified["teacher_id"]),
            clean_view_prob=float(certified.get("clean_view_prob", 0.4)),
            render_prob=float(certified.get("render_prob", 0.7)),
            rescan_every=int(certified.get("rescan_every", 0)),
            action_horizon=int(cfg.get("action_horizon", 8)),
            seed=seed,
            per_rank_offset=per_rank_offset,
            share=share,
        )
    if cache:
        from ride_vla.data.episode_cache import CachedStateSampler, EpisodeCache

        sampler = CachedStateSampler(
            EpisodeCache(Path(str(cache)), max_resident=int(cfg.get("cache_resident", 16))),
            space=space,
            action_horizon=int(cfg.get("action_horizon", 8)),
            seed=seed,
            per_rank_offset=per_rank_offset,
            share=share,
        )
        sampler.share = share
        return sampler
    tasks = list(cfg.get("tasks", []) or [])
    if not tasks:
        tasks = tasks_from_data_mix(
            data_root_dir=Path(data_root_dir),
            data_mix=data_mix,
            bddl_root=Path(bddl_root),
            tasks_per_suite=int(cfg.get("tasks_per_suite", 0) or 0),
        )
    if not tasks:
        raise ValueError(
            "physical_state.share > 0 but no task could be resolved from the data mix; "
            "set framework.physical_state.tasks explicitly (suite/task/lerobot_dir)."
        )
    # One background thread and one MuJoCo environment per task, per rank. Forty tasks at
    # eight ranks is 320 live simulators; cap it, and say the number out loud. The cap takes
    # tasks round-robin over the suites, so it never collapses to the first suite in the
    # mixture (which is what a plain slice would do).
    max_tasks = int(cfg.get("max_tasks", 0) or 0)
    if max_tasks and len(tasks) > max_tasks:
        by_suite: dict[str, list[dict]] = {}
        for entry in tasks:
            by_suite.setdefault(str(entry["suite"]), []).append(entry)
        queues = list(by_suite.values())
        ordered: list[dict] = []
        while any(queues):
            for queue in queues:
                if queue:
                    ordered.append(queue.pop(0))
        tasks = ordered[:max_tasks]
    # Say the resident memory out loud: an accepted episode is resampled, so the pool holds
    # images, not just states. Measured: 28.7 MiB per image set (100 frames, two cameras at
    # 224^2), i.e. `(1 clean + variants)` sets per resident episode.
    variants = int((cfg.get("render", {}) or {}).get("variants", 1) or 0)
    capacity = int(cfg.get("capacity", 12) or 12)
    mib = len(tasks) * capacity * (1 + variants) * 28.7
    LOG.info("[state] physical_state: %d task(s) per rank -> %d simulator(s), share=%.2f, "
             "resident ~%.1f GiB/rank (%d x %d episodes x %d image sets)",
             len(tasks), len(tasks), share, mib / 1024, len(tasks), capacity, 1 + variants)
    # The resident sets are host RAM, and every rank holds its own: print what the pod has,
    # because "the step got slower after the pools warmed up" is a memory question first.
    try:
        import os as _os
        meminfo = {}
        with open("/proc/meminfo") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                meminfo[key] = int(rest.split()[0]) // 1024
        LOG.info("[state] host: %d cpu(s), MemTotal %d MiB, MemAvailable %d MiB, "
                 "this rank will hold ~%.1f GiB of episode images",
                 _os.cpu_count() or 0, meminfo.get("MemTotal", 0),
                 meminfo.get("MemAvailable", 0), mib / 1024)
    except Exception:  # noqa: BLE001 - diagnostics only
        pass
    sources = load_task_sources(
        libero_root=Path(libero_root),
        bddl_root=Path(bddl_root),
        tasks=tasks,
        action_horizon=int(cfg.get("action_horizon", 8)),
        max_episodes=int(cfg.get("max_episodes_per_task", 12)),
    )
    if not sources:
        raise ValueError(
            "physical_state.share > 0 but load_task_sources produced nothing "
            "(missing init_files, bddl, or LeRobot episodes)."
        )
    sampler = OnlineStateSampler(
        sources,
        space=space,
        mix=dict(cfg.get("mix", {}) or {"robot_init": 0.5, "object_layout": 0.5}),
        capacity=int(cfg.get("capacity", 24)),
        resolution=int(cfg.get("resolution", 224)),
        robot_init_scale=float(cfg.get("robot_init_scale", 0.15)),
        object_radius=float(cfg.get("object_radius", 0.05)),
        action_horizon=int(cfg.get("action_horizon", 8)),
        seed=seed,
        per_rank_offset=per_rank_offset,
        render_config=dict(cfg.get("render", {}) or {}),
        refresh_every=int(cfg.get("refresh_every", 500) or 0),
        give_up_after=int(cfg.get("give_up_after", 20) or 20),
    )
    sampler.share = share
    return sampler
