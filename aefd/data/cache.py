"""Offline same-state render cache, written by aefd.data.render_cache.

PairedDataset reads raw state/action arrays and decodes only the selected frames. No
simulator runs in a training worker.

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
import mmap
from collections import OrderedDict
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from zipfile import ZIP_STORED

import numpy as np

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
    file_offset: int | None = None

    @classmethod
    def mapped(cls, mapping: mmap.mmap, start: int, offsets: np.ndarray) -> FrameSource:
        blob = np.frombuffer(mapping, dtype=np.uint8, offset=start, count=int(offsets[-1]))
        return cls(blob=blob, offsets=offsets, file_offset=start)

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
        return decode_frame(self.blob, self.offsets, index)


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
    #: ``(T, D)`` flattened MuJoCo states when the builder stored them (dev init states).
    states: np.ndarray | None = None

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


def encode_frames(frames: np.ndarray, quality: int) -> tuple[np.ndarray, np.ndarray]:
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


def decode_frame(blob: np.ndarray, offsets: np.ndarray, index: int):
    from PIL import Image

    start, end = int(offsets[index]), int(offsets[index + 1])
    return Image.open(io.BytesIO(blob[start:end])).convert("RGB")


def store_frames(payload: dict, prefix: str, frames: np.ndarray, quality: int) -> None:
    if quality and int(quality) > 0:
        blob, offsets = encode_frames(frames, quality)
        payload[f"{prefix}blob"] = blob
        payload[f"{prefix}offsets"] = offsets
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
    states = getattr(demo, "states", None)
    if states is not None:
        payload["states"] = np.asarray(states, dtype=np.float64)
    for key, frames in demo.images.items():
        store_frames(payload, f"img_{key}", frames, quality)
    for position, variant in enumerate(demo.perturbed_variants or []):
        for key, frames in variant["images"].items():
            store_frames(payload, f"var{position}_img_{key}", frames, quality)
        payload[f"var{position}_cat"] = np.asarray(
            str((variant.get("perturbation") or {}).get("category", "camera"))
        )
        payload[f"var{position}_params"] = np.asarray(
            json.dumps(variant.get("perturbation") or {}, sort_keys=True)
        )
    np.savez(path, **payload)
    return path


def read_episode(path: Path, *, include_clean: bool = True, include_perturbed: bool = True,
                 camera_names: Collection[str] | None = None, mmap_blobs: bool = False) -> CachedEpisode:
    """Read selected camera streams, retaining variant metadata even on clean-only runs."""
    with Path(path).open("rb") as source, np.load(source, allow_pickle=False) as handle:
        mapping = None

        def jpeg_stream(key: str, offsets: np.ndarray) -> FrameSource:
            nonlocal mapping
            info = handle.zip.getinfo(key + ".npy")
            if not mmap_blobs or info.compress_type != ZIP_STORED:
                return FrameSource(blob=handle[key], offsets=offsets)
            if mapping is None:
                mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
            # ZipFile.open has consumed the local header (including any ZIP64
            # fields). Read only the NPY header and share one mapping per episode.
            with handle.zip.open(info) as member:
                start = source.tell()
                version = np.lib.format.read_magic(member)
                if version != (1, 0):
                    return FrameSource(blob=handle[key], offsets=offsets)
                shape, _, dtype = np.lib.format.read_array_header_1_0(member)
                header = member.tell()
            size = int(offsets[-1])
            if dtype != np.uint8 or shape != (size,) or header + size != info.file_size:
                raise ValueError(f"{path}: invalid JPEG stream {key}")
            return FrameSource.mapped(mapping, start + header, offsets)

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
                if camera_names is not None and rest.removesuffix("offsets") not in camera_names:
                    continue
                if rest.endswith("offsets"):
                    camera = rest[: -len("offsets")]
                    blob_key = marker + camera + "blob"
                    if blob_key in handle.files:
                        out[camera] = jpeg_stream(blob_key, handle[key])
                elif rest.endswith("blob"):
                    continue  # consumed together with its offsets
                else:
                    out.setdefault(rest, FrameSource(frames=np.asarray(handle[key])))
            return out

        images = frame_sources("") if include_clean else {}
        variants = []
        for position in range(int(handle["n_variants"])):
            prefix = f"var{position}_"
            variant_images = frame_sources(prefix) if include_perturbed else {}
            if include_perturbed and not variant_images:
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
            states=np.asarray(handle["states"], dtype=np.float64) if "states" in handle.files else None,
        )


@dataclass
class _EpisodeIndex:
    """Validated byte ranges in an immutable NPZ, without holding its mapping or file descriptor."""

    header: CachedEpisode
    streams: list[dict[str, tuple[int, np.ndarray]]]
    nbytes: int

    @classmethod
    def from_episode(cls, episode: CachedEpisode) -> _EpisodeIndex | None:
        streams = []
        size = episode.proprio.nbytes + episode.actions.nbytes
        if episode.states is not None:
            size += episode.states.nbytes
        for view in [episode.images, *(variant["images"] for variant in episode.variants)]:
            indices = {}
            for name, source in view.items():
                if source.file_offset is None:  # raw arrays and ZIP-compressed members need the normal reader
                    return None
                indices[name] = (source.file_offset, source.offsets)
                size += source.offsets.nbytes
            streams.append(indices)
        header = replace(episode, images={}, variants=[v | {"images": {}} for v in episode.variants])
        return cls(header, streams, size)

    def reopen(self) -> CachedEpisode:
        with self.header.path.open("rb") as source:
            mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
        clean, *variants = [{name: FrameSource.mapped(mapping, *span) for name, span in view.items()}
                            for view in self.streams]
        return replace(self.header, images=clean, variants=[
            v | {"images": images} for v, images in zip(self.header.variants, variants, strict=True)
        ])


class EpisodeCache:
    """All stored episodes, loaded lazily and bounded in memory.

    Keep up to ``max_resident`` open episodes. For immutable datasets, ``retain_index``
    also keeps a small LRU of parsed metadata and JPEG byte ranges. Reopening an
    evicted episode then takes one mapping without any small ZIP member reads.
    """

    def __init__(self, root: Path, *, max_resident: int = 512,
                 max_bytes: int = 4 * 2**30, shard: tuple[int, int] = (0, 1),
                 include_clean: bool = True, include_perturbed: bool = True,
                 camera_names: Collection[str] | None = None, retain_index: bool = False):
        self.root = Path(root)
        if not (include_clean or include_perturbed):
            raise ValueError("at least one image view is required")
        self.include_clean = include_clean
        self.include_perturbed = include_perturbed
        self.camera_names = camera_names
        self.shard = (int(shard[0]), max(int(shard[1]), 1))
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"episode cache not found: {self.root} -- build it with "
                "`python tools/generate_episodes.py --out <dir>`"
            )
        # Recursive on purpose: the 8-GPU generator writes one directory per shard
        # (`state_cache_v1/shard_00/...`), and there is nothing to merge.
        self.paths = self.discover()
        if not self.paths:
            raise FileNotFoundError(f"episode cache at {self.root} holds no .npz episodes")
        self.max_resident = max(1, int(max_resident))
        # Never pin an extra file or image blob to retain an index. Charge its
        # arrays to the same worker budget as the resident image streams.
        self.max_bytes = int(max_bytes)
        self.resident_bytes = 0
        self.resident: OrderedDict[Path, CachedEpisode] = OrderedDict()
        self._index_budget = min(max(0, self.max_bytes // 16), 64 * 2**20) if retain_index else 0
        self._index_bytes = 0
        self._indices: OrderedDict[Path, _EpisodeIndex] = OrderedDict()
        self.by_task: dict[str, list[Path]] = {}
        self.index(self.paths)

    def discover(self) -> list[Path]:
        """This rank's slice of the episodes on disk, in a stable order.

        Every rank holding the whole cache would multiply its memory by the rank count; a
        slice keeps it all resident, which is what makes a draw two JPEG decodes instead of a
        filesystem read.
        """
        index, count = self.shard
        return sorted(self.root.rglob("*.npz"))[index::count]

    def index(self, paths: list[Path]) -> None:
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
            self.index(new)
        return len(new)

    def __len__(self) -> int:
        return len(self.paths)

    def __iter__(self) -> Iterator[CachedEpisode]:
        for path in self.paths:
            yield self.get(path)

    def get(self, path: Path) -> CachedEpisode:
        path = Path(path)
        episode = self.resident.pop(path, None)
        if episode is None and path in self._indices:
            index = self._indices.pop(path)
            self._index_bytes -= index.nbytes
            episode = index.reopen()
        elif episode is None:
            episode = read_episode(path, include_clean=self.include_clean, include_perturbed=self.include_perturbed,
                                   camera_names=self.camera_names, mmap_blobs=True)
        else:
            # A hit must not count the same bytes twice: the first version did, which inflated
            # the budget until it evicted episodes it had just read.
            self.resident_bytes -= episode.nbytes
        self.resident[path] = episode
        self.resident_bytes += episode.nbytes
        while (len(self.resident) > self.max_resident
               or (self.resident_bytes + self._index_bytes > self.max_bytes and len(self.resident) > 1)):
            _, dropped = self.resident.popitem(last=False)
            self.resident_bytes -= dropped.nbytes
            if self._index_budget:
                self._remember(dropped)
            LOG.debug("evicted %s", dropped.path.name)
        while self._indices and (self._index_bytes > self._index_budget or len(self._indices) > 2048
                                 or self.resident_bytes + self._index_bytes > self.max_bytes):
            _, oldest = self._indices.popitem(last=False)
            self._index_bytes -= oldest.nbytes
        return episode

    def _remember(self, episode: CachedEpisode) -> None:
        index = _EpisodeIndex.from_episode(episode)
        if index is None or index.nbytes > self._index_budget:
            return
        self._indices[episode.path] = index
        self._index_bytes += index.nbytes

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
        for path in self.paths[:4]:
            episode = self.get(path)
            groups = [episode.images] if self.include_clean else [v["images"] for v in episode.variants]
            if not all(source.encoded for group in groups for source in group.values()):
                return False
        return True

    def summary(self) -> dict:
        """Per-task episode counts, for the log."""
        counts = {task: len(paths) for task, paths in self.by_task.items()}
        return {"episodes": len(self.paths), "tasks": len(counts),
                "per_task": counts, "resident": len(self.resident),
                "resident_mib": round(self.resident_bytes / 2**20, 1),
                "encoded": self.encoded()}
