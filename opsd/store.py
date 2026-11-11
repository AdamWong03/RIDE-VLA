"""On-disk episodes: one directory per episode, one ``.npy`` per field, plus ``meta.json``.

Plain ``.npy`` so the trainer can memory-map frames instead of decompressing whole episodes.
A directory is written under a temporary name and renamed when complete, so a crashed actor
never leaves a half-written episode that looks finished.

Fields (``D`` = number of recorded steps; for rollouts these are the policy queries, for
demonstrations every frame):

=================  ==========================  =============================================
name               shape / dtype               meaning
=================  ==========================  =============================================
``base``           (D, 224, 224, 3) uint8      agent-view frame, as the policy saw it
``wrist``          (D, 224, 224, 3) uint8      wrist frame, as the policy saw it
``state``          (D, 8) float32              eef pos (3), axis-angle (3), gripper qpos (2)
``step``           (D,) int32                  env step (after the settle wait) of the frame
``sim``            (D, S) float64              flattened MuJoCo state, for restoring
``noise``          (D, H, A) float32           initial flow noise of the query
``path``           (D, K, H, A) float16        flow states x_t the sampler visited
``times``          (K,) float32                the flow times of ``path``
``chunk``          (D, H, A) float32           the sampled chunk, model (normalised) space
``executed``       (D, R, 7) float32           the raw actions actually sent to the env
``ref_index``      (D,) int32                  frame of the reference used (teacher rollouts)
``actions``        (D, 7) float32              raw actions (demonstrations only)
=================  ==========================  =============================================
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

META = "meta.json"


@dataclass
class Episode:
    """An episode as written by an actor or by ``prepare_demos``."""

    meta: dict
    arrays: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return str(self.meta["key"])


def write_episode(root: str | os.PathLike, episode: Episode) -> Path:
    """Write ``episode`` to ``root/<key>`` atomically. Overwrites an existing episode."""
    root = Path(root)
    final = root / episode.key
    tmp = root / f".tmp_{episode.key}_{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    meta = dict(episode.meta)
    meta["fields"] = sorted(episode.arrays)
    for name, value in episode.arrays.items():
        np.save(tmp / f"{name}.npy", np.ascontiguousarray(value))
    (tmp / META).write_text(json.dumps(meta, indent=1, sort_keys=True))
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return final


def episode_exists(root: str | os.PathLike, key: str) -> bool:
    return (Path(root) / key / META).exists()


class StoredEpisode:
    """Lazy view of an episode directory; arrays are memory-mapped on first access."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.meta = json.loads((self.path / META).read_text())
        self._cache: dict[str, np.ndarray] = {}

    @property
    def key(self) -> str:
        return str(self.meta["key"])

    @property
    def success(self) -> bool:
        return bool(self.meta.get("success", False))

    @property
    def length(self) -> int:
        return int(self.meta["num_frames"])

    def has(self, name: str) -> bool:
        return name in self.meta.get("fields", ())

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._cache:
            self._cache[name] = np.load(self.path / f"{name}.npy", mmap_mode="r")
        return self._cache[name]

    def __repr__(self) -> str:
        return f"StoredEpisode({self.key}, success={self.success}, frames={self.length})"


def iter_episodes(root: str | os.PathLike) -> Iterator[StoredEpisode]:
    """Every complete episode under ``root`` (recursively, so a round directory with actor
    subdirectories works), in a stable order."""
    root = Path(root)
    if not root.exists():
        return
    for meta in sorted(root.rglob(META)):
        if meta.parent.name.startswith(".tmp_"):
            continue
        yield StoredEpisode(meta.parent)


def load_episodes(roots, **filters) -> list[StoredEpisode]:
    """Episodes under any of ``roots`` whose meta matches every ``filters`` item."""
    if isinstance(roots, (str, os.PathLike)):
        roots = [roots]
    out = []
    for root in roots:
        for episode in iter_episodes(root):
            if all(episode.meta.get(k) == v for k, v in filters.items()):
                out.append(episode)
    return out
