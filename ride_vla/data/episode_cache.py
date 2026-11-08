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

import io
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
class FrameSource:
    """One camera stream of one episode: either raw frames or a JPEG blob.

    Only the frame that a sample actually uses is ever decoded, which is what turns a random
    episode pick from a 114 MB read into a ~100 kB decode.
    """

    length_hint: int = 0
    frames: np.ndarray | None = None
    blob: np.ndarray | None = None
    offsets: np.ndarray | None = None

    @property
    def length(self) -> int:
        if self.frames is not None:
            return int(self.frames.shape[0])
        return int(self.offsets.shape[0] - 1) if self.offsets is not None else 0

    @property
    def nbytes(self) -> int:
        if self.frames is not None:
            return int(self.frames.nbytes)
        return int(self.blob.nbytes) + int(self.offsets.nbytes)

    @property
    def encoded(self) -> bool:
        return self.frames is None

    def frame(self, index: int):
        if self.frames is not None:
            from PIL import Image

            return Image.fromarray(self.frames[index])
        return _decode_frame(self.blob, self.offsets, index)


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
    images: dict[str, FrameSource] = field(default_factory=dict)
    variants: list[dict] = field(default_factory=list)
    #: Provenance of a teacher rollout (``tau``, ``wins``, ``repeats``, ``sigma``, ``teacher_id``).
    certified: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.proprio.shape[0])

    @property
    def nbytes(self) -> int:
        return sum(source.nbytes for source in self.images.values()) + sum(
            source.nbytes
            for variant in self.variants
            for source in variant["images"].values()
        )


def _encode_frames(frames: np.ndarray, quality: int) -> tuple[np.ndarray, np.ndarray]:
    """JPEG-encode ``(T, H, W, 3)`` uint8 frames into one blob plus per-frame offsets.

    Raw uint8 was a mistake worth writing down: 133 frames of two 224 px cameras plus two
    variants is 114 MB per episode, and a training process that picks a random episode per
    sample then re-reads ~114 MB from the network filesystem almost every step (measured:
    333 ms/step against 1.3 ms when the working set was small). At quality 95 the same
    episode is ~8 MB, which fits the page cache, and the training frames are AV1-decoded
    video anyway, so this does not add a new class of artefact.
    """
    from PIL import Image

    encoded = []
    for frame in np.asarray(frames, dtype=np.uint8):
        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="JPEG", quality=int(quality))
        encoded.append(buffer.getvalue())
    lengths = np.asarray([len(chunk) for chunk in encoded], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    blob = np.frombuffer(b"".join(encoded), dtype=np.uint8)
    return blob, offsets


def _decode_frame(blob: np.ndarray, offsets: np.ndarray, index: int):
    from PIL import Image

    start, end = int(offsets[index]), int(offsets[index + 1])
    return Image.open(io.BytesIO(blob[start:end].tobytes())).convert("RGB")


def _store_frames(payload: dict, prefix: str, frames: np.ndarray, quality: int) -> None:
    if quality and int(quality) > 0:
        blob, offsets = _encode_frames(frames, quality)
        payload[f"{prefix}_blob"] = blob
        payload[f"{prefix}_offsets"] = offsets
    else:  # uncompressed, for tests and for anyone who wants bit-exact frames
        payload[prefix] = np.asarray(frames, dtype=np.uint8)


def write_episode(root: Path, demo, index: int, *, quality: int = 95) -> Path:
    """Store one ``GeneratedDemo`` (or anything with the same fields) as ``.npz``.

    ``quality=0`` stores raw uint8 frames; anything else JPEG-encodes them (default 95).
    """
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
    certified = getattr(demo, "certified", None)
    if certified:
        payload["certified"] = np.asarray(json.dumps(certified, sort_keys=True))
    for key, frames in demo.images.items():
        _store_frames(payload, f"img_{key}", frames, quality)
    for position, variant in enumerate(demo.perturbed_variants or []):
        for key, frames in variant["images"].items():
            _store_frames(payload, f"var{position}_img_{key}", frames, quality)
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
        def frame_sources(prefix: str) -> dict[str, FrameSource]:
            """Camera -> FrameSource, from either the raw or the compressed key layout."""
            out: dict[str, FrameSource] = {}
            marker = prefix + "img_"
            for key in handle.files:
                if not key.startswith(marker):
                    continue
                rest = key[len(marker):]
                if rest.endswith("_offsets"):
                    camera = rest[: -len("_offsets")]
                    blob_key = marker + camera + "_blob"
                    if blob_key in handle.files:
                        out[camera] = FrameSource(blob=np.asarray(handle[blob_key]),
                                                  offsets=np.asarray(handle[key]))
                elif rest.endswith("_blob"):
                    continue  # consumed together with its offsets
                else:
                    out.setdefault(rest, FrameSource(frames=np.asarray(handle[key])))
            return out

        images = frame_sources("")
        variants = []
        for position in range(int(handle["n_variants"])):
            prefix = f"var{position}_"
            variant_images = frame_sources(prefix)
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
            certified=json.loads(str(handle["certified"])) if "certified" in handle.files else {},
        )


class EpisodeCache:
    """All stored episodes, loaded lazily and bounded in memory.

    Deliberately tiny: a training process only needs a handful of episodes in flight, so the
    cache keeps an LRU of ``max_resident`` episodes and reads the rest from (page-cached)
    files. Nothing here touches a simulator, and nothing here starts a thread.
    """

    def __init__(self, root: Path, *, max_resident: int = 512,
                 max_bytes: int = 4 * 2**30, shard: tuple[int, int] = (0, 1)):
        self.root = Path(root)
        self.shard = (int(shard[0]), max(int(shard[1]), 1))
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"episode cache not found: {self.root} -- build it with "
                "`python tools/generate_episodes.py --out <dir>`"
            )
        # Recursive on purpose: the 8-GPU generator writes one directory per shard
        # (`state_cache_v1/shard_00/...`), and there is nothing to merge.
        self.paths = self._discover()
        if not self.paths:
            raise FileNotFoundError(f"episode cache at {self.root} holds no .npz episodes")
        self.max_resident = max(1, int(max_resident))
        # The byte budget is the real limit; the count is a backstop. Keeping 16 of 84
        # episodes measured 46 ms per substituted sample, because ~80% of the random draws
        # were misses that re-read 14 MB each. The whole compressed cache is ~1 GB, so it
        # fits -- and then a draw costs two JPEG decodes instead of a filesystem read.
        self.max_bytes = int(max_bytes)
        self._resident_bytes = 0
        self._resident: OrderedDict[Path, CachedEpisode] = OrderedDict()
        self.by_task: dict[str, list[Path]] = {}
        self._index(self.paths)

    def _discover(self) -> list[Path]:
        """This rank's slice of the episodes on disk, in a stable order.

        Every rank holding the whole cache would multiply its memory by the rank count; a
        slice keeps it all resident, which is what makes a draw two JPEG decodes instead of a
        filesystem read.
        """
        index, count = self.shard
        return sorted(self.root.rglob("*.npz"))[index::count]

    def _index(self, paths: list[Path]) -> None:
        for path in paths:
            parts = path.stem.split("__")
            if len(parts) < 3:
                raise ValueError(f"{path}: episode name must be suite__task__source__index.npz")
            self.by_task.setdefault(parts[1], []).append(path)

    def refresh(self) -> int:
        """Pick up episodes an actor wrote since the last scan; returns how many are new.

        Appending to a sorted-then-sliced list would reassign episodes between ranks, so new
        files are sliced by themselves: rank membership of a file never changes once seen.
        """
        known = set(self.paths)
        index, count = self.shard
        new = [path for path in sorted(self.root.rglob("*.npz"))[index::count] if path not in known]
        if new:
            self.paths.extend(new)
            self._index(new)
        return len(new)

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
        else:
            # A hit must not count the same bytes twice: the first version did, which inflated
            # the budget until it evicted episodes it had just read.
            self._resident_bytes -= episode.nbytes
        self._resident[path] = episode
        self._resident_bytes += episode.nbytes
        while (len(self._resident) > self.max_resident
               or (self._resident_bytes > self.max_bytes and len(self._resident) > 1)):
            _, dropped = self._resident.popitem(last=False)
            self._resident_bytes -= dropped.nbytes
            LOG.debug("evicted %s", dropped.path.name)
        return episode

    def preload(self) -> float:
        """Read every episode into the resident window; returns the seconds it took."""
        import time as _time

        started = _time.perf_counter()
        for path in self.paths:
            self.get(path)
        return _time.perf_counter() - started

    @property
    def total_bytes(self) -> int:
        """Size of the whole cache as stored (encoded bytes, no decode)."""
        total = 0
        for path in self.paths:
            total += int(path.stat().st_size)
        return total

    def sample(self, rng: np.random.Generator) -> CachedEpisode:
        return self.get(self.paths[int(rng.integers(0, len(self.paths)))])

    def encoded(self) -> bool:
        """True when frames are stored compressed (the default from write_episode)."""
        return all(source.encoded
                   for path in self.paths[:4]
                   for source in self.get(path).images.values())

    def summary(self) -> dict:
        """Per-task episode counts, for the log."""
        counts = {task: len(paths) for task, paths in self.by_task.items()}
        return {"episodes": len(self.paths), "tasks": len(counts),
                "per_task": counts, "resident": len(self._resident),
                "resident_mib": round(self._resident_bytes / 2**20, 1),
                "encoded": self.encoded()}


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

    def _precompute(self) -> None:
        """Read the cache once and keep the numbers `stats_dict` needs.

        `stats_dict` is called every training step and must be O(1); the first version
        re-read twelve episodes per call (405 ms) because it asked the cache for details it
        could have counted once.
        """
        self._summary = self.cache.summary()
        self._variant_total = sum(len(self.cache.get(path).variants)
                                  for path in self.cache.paths)
        self._hours = 0.0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> "CachedStateSampler":
        # Read it all up front: the compressed cache is ~1 GB for 84 episodes, and a random
        # pick per step must not become a filesystem read per step.
        if self.cache.max_bytes >= self.cache.total_bytes:
            seconds = self.cache.preload()
            LOG.info("[state] preloaded %d episode(s), %.1f MiB in %.1fs",
                     len(self.cache.paths), self.cache._resident_bytes / 2**20, seconds)
        self._precompute()
        summary = self._summary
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
        episode = self.cache.sample(self.rng)
        horizon = self.action_horizon
        if episode.length < horizon + 1:
            return None
        start = int(self.rng.integers(0, episode.length - horizon))
        keys = list(episode.images)
        if not keys:
            return None
        sample = example_from_demo(
            images=[episode.images[key].frame(start) for key in keys],
            state=episode.proprio[start],
            actions=episode.actions[start:start + horizon],
            instruction=episode.task,
            space=self.space,
            source=episode.source,
        )
        if episode.variants:
            variant = episode.variants[int(self.rng.integers(0, len(episode.variants)))]
            images_pair = variant["images"]
            sample["_paired_image"] = [images_pair[key].frame(start) for key in images_pair]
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
        summary = getattr(self, "_summary", None) or self.cache.summary()
        return {
            "generated_demo_success_rate": 1.0,  # only accepted episodes are stored
            "generated_sample_share": self.generated_sample_share,
            "generated_produced": summary["episodes"],
            "generated_available": summary["episodes"],
            "generated_render_pairs": int(getattr(self, "_variant_total", 0)),
            "generated_render_variants": 0,
            "generated_refreshed": 0,
            "generated_parked": [],
            "generated_render_errors": 0,
            "generated_cache": str(self.cache.root),
            "generated_by_source": {},
        }



#: The two cameras in the policy's order. A variant's dict is keyed by name, and the policy
#: reads a positional list, so the order is stated rather than inherited from a file.
POLICY_CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")


class CertifiedStateSampler(CachedStateSampler):
    """Draw teacher-completed frames, each with the view the student is shown.

    A substituted sample holds the *standard* view in ``image`` (what the teacher sees) and
    the student's view in ``_paired_image``; ``_certified`` carries the sample's provenance.

    ``clean_view_prob`` is not a nuisance knob. The Robot-Init test keeps the standard camera,
    so a student shown only perturbed views would never practise that exact situation.
    A sample that is neither clean nor re-rendered leaves ``_paired_image`` unset, which sends
    it to the PIL sampler (sensor noise, appearance, verified paraphrases).
    """

    def __init__(self, cache: EpisodeCache, *, space: DatasetSpace, teacher_id: str,
                 clean_view_prob: float = 0.4, render_prob: float = 0.7, rescan_every: int = 0, **kwargs):
        super().__init__(cache, space=space, **kwargs)
        self.teacher_id = str(teacher_id)
        self.clean_view_prob = float(clean_view_prob)
        self.render_prob = float(render_prob)
        self.rescan_every = int(rescan_every)
        self._draws = 0
        self.trusted_samples = 0
        self.certified_samples = 0

    def is_trusted(self, certified: dict) -> bool:
        """Believe the teacher's velocity field only where its *unselected* behaviour succeeds.

        ``v_T`` is the teacher's average behaviour, failures included. Where every repeat at
        the unmodified noise scale succeeded, the successful actions are drawn from that same
        distribution and ``v_T`` is a lower-variance version of the label. Anywhere else it
        would point back at what selection threw away. A sample from another generation has
        no matching teacher in this run, so it keeps its label too.
        """
        return (float(certified.get("tau", -1.0)) == 1.0
                and int(certified.get("wins", -1)) == int(certified.get("repeats", -2))
                and str(certified.get("teacher_id", "")) == self.teacher_id)

    def _sample(self) -> dict | None:
        self._draws += 1
        if self.rescan_every and self._draws % self.rescan_every == 0:
            self.cache.refresh()
        episode = self.cache.sample(self.rng)
        horizon = self.action_horizon
        if episode.length < horizon + 1:
            return None
        start = int(self.rng.integers(0, episode.length - horizon))
        clean = [episode.images[key].frame(start) for key in POLICY_CAMERAS]
        sample = example_from_demo(images=clean, state=episode.proprio[start],
                                   actions=episode.actions[start:start + horizon],
                                   instruction=episode.task, space=self.space, source=episode.source)
        roll = float(self.rng.random())
        if roll < self.clean_view_prob:
            sample["_paired_image"] = list(clean)
            sample["_paired_category"] = "clean"
        elif episode.variants and float(self.rng.random()) < self.render_prob:
            variant = episode.variants[int(self.rng.integers(0, len(episode.variants)))]
            sample["_paired_image"] = [variant["images"][key].frame(start) for key in POLICY_CAMERAS]
            sample["_paired_category"] = str((variant.get("perturbation") or {}).get("category", "camera"))
        trust = self.is_trusted(episode.certified)
        sample["_certified"] = {"trust": trust, **episode.certified}
        self.certified_samples += 1
        self.trusted_samples += int(trust)
        self.share_by_task[episode.task] = self.share_by_task.get(episode.task, 0) + 1
        return sample
