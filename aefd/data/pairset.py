"""Frame-uniform sampling. The main process chooses every row and view before JPEG decoding."""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np

from aefd.data.cache import Shard, sha256
from aefd.data.pairs import VARIANTS
from aefd.data.space import normalize
from aefd.recipe import HORIZON, RECIPE, Arm

_OFFSETS = np.arange(HORIZON)


class Batches:
    """Round the clean quota stochastically per local batch, as in the original recipe."""

    def __init__(self, *, frames: int, batch: int, steps: int, seed: int, rank: int):
        self.frames, self.batch, self.steps = frames, batch, steps
        self.seed = (seed, rank)

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        expected = self.batch * RECIPE.clean_fm_prob
        for _ in range(self.steps):
            rows = rng.integers(self.frames, size=self.batch)
            slots = rng.integers(1, VARIANTS + 1, size=self.batch)
            count = int(expected + rng.random())
            slots[rng.permutation(self.batch)[:count]] = 0
            yield list(zip(rows.tolist(), slots.tolist(), strict=True))


class Pairs:
    """A key is a global frame and a view slot. Only DirectVel reads a second view."""

    def __init__(self, root: Path, inventory: dict, norm_stats: dict, arm: Arm):
        cv2.setNumThreads(1)
        self.reference = arm is Arm.DIRECT_VEL
        self.shards, self.starts, self.actions = [], [], []
        self.frames = 0
        for task in inventory["tasks"]:
            folder = root / task["key"]
            if sha256(folder / "index.npy") != task["index_sha256"]:
                raise ValueError(f"index digest mismatch in {folder}")
            shard = Shard(folder, task)
            actions = normalize(shard.rows["action"], norm_stats["actions"])
            self.starts.append(self.frames)
            self.shards.append(shard)
            self.actions.append(actions)
            self.frames += len(actions)

    def __len__(self):
        return self.frames

    def __getitem__(self, key):
        row, slot = key
        task = bisect_right(self.starts, row) - 1
        i = row - self.starts[task]
        shard = self.shards[task]
        indices = np.minimum(i + _OFFSETS, shard.rows["last"][i])
        student, reference = shard.views(i, slot, teacher=self.reference)
        sample = {"images": student, "actions": self.actions[task][indices], "task": task, "clean": slot == 0}
        if self.reference:
            sample["reference"] = reference
        return sample
