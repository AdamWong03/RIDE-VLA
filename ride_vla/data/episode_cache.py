"""Generate accepted physical-state episodes once, and train from them without a simulator.

The online pool (`online_demo_generator`) couples three things that do not have to be
coupled: MuJoCo under EGL, a producer thread inside the training process, and the training
step. Every coupling has cost this project a run:

* the first physical-state arm measured 8.48 s/step because one rollout per sample sat on
  the critical path (§12.4 of the doc);
* the second still measured 3.5-4.2 s/step, and while the simulator was ruled out as a GPU
  consumer (four concurrent renderers left a 4096^3 bf16 GEMM unchanged), the producer is
  still 8 threads and ~8 GiB of images per rank inside the training process.

Offline generation removes all of it: the episodes are produced once, by
`tools/generate_episodes.py`, stored as one `.npz` per accepted episode, and the trainer
only reads arrays. No EGL in the training pod, no producer threads, no rollout in the step,
and the data becomes auditable — you can look at the episode a sample came from.

What is stored per episode (raw simulator space, converted at read time so the cache does
not depend on a normalization file):

======================  ======================================================
key                     shape / meaning
======================  ======================================================
``proprio``             (T, 8) end-effector pose + two finger positions
``actions``             (T, 7) OSC command actually sent to the controller
``img_<camera>``        (T, H, W, 3) uint8, one per camera
``var<k>_img_<camera>`` (T, H, W, 3) uint8, Level-2 re-render ``k``
``var<k>_cat``          perturbation category of variant ``k``
``task``, ``suite``, ``source``, ``seed``
======================  ======================================================
"""
from __future__ import annotations

import json
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from ride_vla.data.dataset_space import DatasetSpace, example_from_demo

LOG = logging.getLogger(__name__)

#: ``observation.state`` / ``action`` widths the loader expects (see dataset_space).
STATE_DIM = 8
ACTION_DIM = 7


@dataclass
class CachedEpisode:
    """One accepted rollout, as stored on disk."""

    path: Path
    task: str
    suite: str
    source: str
    seed: int
    proprio: np.ndarray
    actions: np.ndarray
    images: dict[str, np.ndarray] = field(default_factory=dict)
    variants: list[dict] = field(default_factory=list)

    @property
    def length(self) -> int:
        return int(self.proprio.shape[0])

    @property
    def nbytes(self) -> int:
        return sum(array.nbytes for array in self.images.values()) + sum(
            variant["images"][key].nbytes
            for variant in self.variants
            for key in variant["images"]
        )


def write_episode(root: Path, demo, index: int) -> Path:
    """Store one ``GeneratedDemo`` (or anything with the same fields) as ``.npz``."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stem = f"{demo.suite}__{demo.task.replace(' ', '_')[:60]}__{demo.source}__{index:05d}"
    path = root / f"{stem}.npz"
    payload: dict[str, Any] = {
        "proprio": np.asarray(demo.proprio, dtype=np.float32),
        "actions": np.asarray(demo.actions, dtype=np.float32),
        "task": np.asarray(demo.task),
        "suite": np.asarray(demo.suite),
        "source": np.asarray(demo.source),
        "seed": np.asarray(int(demo.seed)),
        "n_variants": np.asarray(len(demo.perturbed_variants or [])),
    }
    for key, frames in demo.images.items():
        payload[f"img_{key}"] = np.asarray(frames, dtype=np.uint8)
    for position, variant in enumerate(demo.perturbed_variants or []):
        for key, frames in variant["images"].items():
            payload[f"var{position}_img_{key}"] = np.asarray(frames, dtype=np.uint8)
        payload[f"var{position}_cat"] = np.asarray(
            str((variant.get("perturbation") or {}).get("category", "camera"))
        )
        payload[f"var{position}_params"] = np.asarray(
            json.dumps(variant.get("perturbation") or {}, sort_keys=True)
        )
    np.savez(path, **payload)
    return path


def read_episode(path: Path) -> CachedEpisode:
    """Load and validate one stored episode."""
    with np.load(Path(path), allow_pickle=False) as handle:
        proprio = np.asarray(handle["proprio"], dtype=np.float64)
        actions = np.asarray(handle["actions"], dtype=np.float64)
        if proprio.ndim != 2 or proprio.shape[1] != STATE_DIM:
            raise ValueError(f"{path}: proprio must be (T, {STATE_DIM}), got {proprio.shape}")
        if actions.shape != (proprio.shape[0], ACTION_DIM):
            raise ValueError(
                f"{path}: actions must be ({proprio.shape[0]}, {ACTION_DIM}), got {actions.shape}"
            )
        images = {key[len("img_"):]: np.asarray(handle[key]) for key in handle.files
                  if key.startswith("img_")}
        variants = []
        for position in range(int(handle["n_variants"])):
            prefix = f"var{position}_"
            variant_images = {key[len(prefix) + len("img_"):]: np.asarray(handle[key])
                              for key in handle.files
                              if key.startswith(prefix + "img_")}
            if not variant_images:
                continue
            category = str(handle[prefix + "cat"]) if prefix + "cat" in handle.files else "camera"
            params: dict = {}
            if prefix + "params" in handle.files:
                try:
                    params = json.loads(str(handle[prefix + "params"]))
                except json.JSONDecodeError:
                    params = {"category": category}
            variants.append({"images": variant_images,
                             "perturbation": params or {"category": category}})
        return CachedEpisode(
            path=Path(path),
            task=str(handle["task"]),
            suite=str(handle["suite"]),
            source=str(handle["source"]),
            seed=int(handle["seed"]),
            proprio=proprio,
            actions=actions,
            images=images,
            variants=variants,
        )


class EpisodeCache:
    """All stored episodes, loaded lazily and bounded in memory.

    Deliberately tiny: a training process only needs a handful of episodes in flight, so the
    cache keeps an LRU of ``max_resident`` episodes and reads the rest from (page-cached)
    files. Nothing here touches a simulator, and nothing here starts a thread.
    """

    def __init__(self, root: Path, *, max_resident: int = 16):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"episode cache not found: {self.root} -- build it with "
                "`python tools/generate_episodes.py --out <dir>`"
            )
        # Recursive on purpose: the 8-GPU generator writes one directory per shard
        # (`state_cache_v1/shard_00/...`), and there is nothing to merge.
        self.paths = sorted(self.root.rglob("*.npz"))
        if not self.paths:
            raise FileNotFoundError(f"episode cache at {self.root} holds no .npz episodes")
        self.max_resident = max(1, int(max_resident))
        self._resident: OrderedDict[Path, CachedEpisode] = OrderedDict()
        self.by_task: dict[str, list[Path]] = {}
        for path in self.paths:
            parts = path.stem.split("__")
            if len(parts) < 3:
                raise ValueError(f"{path}: episode name must be suite__task__source__index.npz")
            self.by_task.setdefault(parts[1], []).append(path)

    def __len__(self) -> int:
        return len(self.paths)

    def __iter__(self) -> Iterator[CachedEpisode]:
        for path in self.paths:
            yield self.get(path)

    def get(self, path: Path) -> CachedEpisode:
        path = Path(path)
        episode = self._resident.pop(path, None)
        if episode is None:
            episode = read_episode(path)
        self._resident[path] = episode
        while len(self._resident) > self.max_resident:
            _, dropped = self._resident.popitem(last=False)
            LOG.debug("evicted %s", dropped.path.name)
        return episode

    def sample(self, rng: np.random.Generator) -> CachedEpisode:
        return self.get(self.paths[int(rng.integers(0, len(self.paths)))])

    def summary(self) -> dict:
        """Per-task episode counts, for the log."""
        counts = {task: len(paths) for task, paths in self.by_task.items()}
        return {"episodes": len(self.paths), "tasks": len(counts),
                "per_task": counts,
                "resident": len(self._resident)}


class CachedStateSampler:
    """Batch substitution from the cache, with the pool's interface and none of its cost.

    Same contract as ``OnlineStateSampler``: replace at most ``share`` of a batch with a
    sample drawn from an accepted episode, in the loader's own tensor space, and report the
    share that was actually realised. What is gone is the simulator, the producer threads and
    the GPU rendering — the training step only reads arrays and converts two images.
    """

    def __init__(self, cache: EpisodeCache, *, space: DatasetSpace, action_horizon: int = 8,
                 seed: int = 0, per_rank_offset: int = 0, share: float = 0.0):
        self.cache = cache
        self.space = space
        self.action_horizon = int(action_horizon)
        self.share = float(share)
        self.rng = np.random.default_rng(int(seed) + 1_000_003 * int(per_rank_offset))
        self.offered = 0
        self.substituted_samples = 0
        self.share_by_task: dict[str, int] = {}
        usable = [episode for episode in cache.paths
                  if episode.stat().st_size > 0]  # noqa: SIM118 - cheap sanity check
        if not usable:
            raise ValueError(f"episode cache at {cache.root} holds no readable episode")

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> "CachedStateSampler":
        summary = self.cache.summary()
        LOG.info(
            "[state] cached episodes: %d over %d task(s), share=%.2f, no simulator in this "
            "process (per task: %s)", summary["episodes"], summary["tasks"], self.share,
            ", ".join(f"{task}={count}" for task, count in sorted(summary["per_task"].items())),
        )
        return self

    def stop(self) -> None:
        return

    # -- consumer ----------------------------------------------------------
    def _sample(self) -> dict | None:
        from PIL import Image

        episode = self.cache.sample(self.rng)
        horizon = self.action_horizon
        if episode.length < horizon + 1:
            return None
        start = int(self.rng.integers(0, episode.length - horizon))
        keys = list(episode.images)
        if not keys:
            return None
        sample = example_from_demo(
            images=[Image.fromarray(episode.images[key][start]) for key in keys],
            state=episode.proprio[start],
            actions=episode.actions[start:start + horizon],
            instruction=episode.task,
            space=self.space,
            source=episode.source,
        )
        if episode.variants:
            variant = episode.variants[int(self.rng.integers(0, len(episode.variants)))]
            images_pair = variant["images"]
            sample["_paired_image"] = [
                Image.fromarray(images_pair[key][start]) for key in images_pair
            ]
            sample["_paired_category"] = str(
                (variant.get("perturbation") or {}).get("category", "camera")
            )
        self.share_by_task[episode.task] = self.share_by_task.get(episode.task, 0) + 1
        return sample

    def substitute(self, examples: list[dict], share: float) -> tuple[list[dict], dict]:
        if share <= 0 or not examples:
            return examples, {"requested": share, "realized": 0.0, "available": len(self.cache)}
        count = int(round(share * len(examples)))
        if count <= 0:
            return examples, {"requested": share, "realized": 0.0, "available": len(self.cache)}
        out = list(examples)
        filled = 0
        for slot in self.rng.permutation(len(examples))[:count]:
            sample = self._sample()
            if sample is None:
                continue
            out[int(slot)] = sample
            filled += 1
        self.offered += len(examples)
        self.substituted_samples += filled
        return out, {"requested": share, "realized": filled / len(examples),
                     "available": len(self.cache), "filled": filled}

    # -- reporting ---------------------------------------------------------
    @property
    def generated_sample_share(self) -> float:
        return self.substituted_samples / self.offered if self.offered else 0.0

    def stats_dict(self) -> dict:
        summary = self.cache.summary()
        return {
            "generated_demo_success_rate": 1.0,  # only accepted episodes are stored
            "generated_sample_share": self.generated_sample_share,
            "generated_produced": summary["episodes"],
            "generated_available": summary["episodes"],
            "generated_render_pairs": sum(
                len(self.cache.get(path).variants) for path in self.cache.paths[:8]
            ),
            "generated_render_variants": 0,
            "generated_refreshed": 0,
            "generated_parked": [],
            "generated_render_errors": 0,
            "generated_cache": str(self.cache.root),
            "generated_by_source": {},
        }

