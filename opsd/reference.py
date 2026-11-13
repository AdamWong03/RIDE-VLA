"""Choosing the teacher's privileged reference frame. numpy only.

OPSD's teacher sees a verified solution to the problem the student is solving. Here the
solution is a *successful trajectory of the same task*, and what the teacher sees of it is one
frame: where that trajectory was ``offset`` env steps after the point that best matches the
student's current state. During SFT the same channel is trained on hindsight frames from the
demonstration itself (its own future), so the teacher learns to use the frame before it is
ever asked to correct anyone.

Where the trajectory comes from, best first:

1. a successful sibling from the same start (same group), i.e. the policy's own solution to
   exactly this problem -- the analogue of OPSD's reference solution;
2. another successful rollout of the same task (a different start);
3. a demonstration of the same task.

``mode="wrong_task"`` is the control that asks whether the gain comes from the reference
itself (cf. arXiv 2608.09228): a successful trajectory of a *different* task, indexed by
progress only.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from opsd.store import StoredEpisode, load_episodes

MODES = ("matched", "wrong_task")


@dataclass(frozen=True)
class AlignScale:
    """Distances that count as "one unit" when matching a student state to a reference frame."""

    position: float = 0.05   # metres of end-effector position
    gripper: float = 0.01    # metres of summed finger qpos
    step: float = 100.0      # env steps of elapsed time (a weak prior: progress, not position)


def align(ref_state: np.ndarray, ref_step: np.ndarray, state: np.ndarray, step: int,
          scale: AlignScale = AlignScale()) -> int:
    """Index of the reference frame whose robot state best matches ``state`` at ``step``."""
    ref_state = np.asarray(ref_state, dtype=np.float64)
    state = np.asarray(state, dtype=np.float64)
    position = np.linalg.norm(ref_state[:, :3] - state[:3], axis=1) / scale.position
    gripper = np.abs(ref_state[:, 6:8].sum(axis=1) - state[6:8].sum()) / scale.gripper
    elapsed = np.abs(np.asarray(ref_step, dtype=np.float64) - float(step)) / scale.step
    return int(np.argmin(position + gripper + elapsed))


def index_after(steps: np.ndarray, target_step: float) -> int:
    """First frame at or after ``target_step``, clipped to the last frame (the goal)."""
    steps = np.asarray(steps)
    return int(min(np.searchsorted(steps, target_step, side="left"), len(steps) - 1))


def hindsight_index(steps: np.ndarray, index: int, offset: int) -> int:
    """The episode's own frame ``offset`` env steps after frame ``index``."""
    return index_after(steps, float(steps[index]) + offset)


class ReferenceLibrary:
    """Successful trajectories, indexed by task prompt."""

    def __init__(self, episodes: Iterable[StoredEpisode]):
        self.by_prompt: dict[str, list[StoredEpisode]] = defaultdict(list)
        for episode in episodes:
            if episode.success:
                self.by_prompt[str(episode.meta["prompt"])].append(episode)

    @classmethod
    def from_roots(cls, roots: Sequence[str]) -> "ReferenceLibrary":
        return cls(load_episodes(list(roots)))

    def add(self, episode: StoredEpisode) -> None:
        if episode.success:
            self.by_prompt[str(episode.meta["prompt"])].append(episode)

    def __len__(self) -> int:
        return sum(len(v) for v in self.by_prompt.values())

    def tiers(self, prompt: str, *, group: str | None, exclude_key: str | None) -> list[list[StoredEpisode]]:
        pool = [e for e in self.by_prompt.get(prompt, []) if e.key != exclude_key]
        same_group = [e for e in pool if group is not None and e.meta.get("group") == group]
        rollouts = [e for e in pool if e.meta.get("source") == "rollout" and e not in same_group]
        demos = [e for e in pool if e.meta.get("source") == "demo"]
        return [same_group, rollouts, demos]

    def choose(self, prompt: str, rng: np.random.Generator, *, mode: str = "matched", group: str | None = None,
               exclude_key: str | None = None) -> tuple[StoredEpisode | None, int]:
        """A reference trajectory and its tier (0 same start, 1 other rollout, 2 demo, 3 wrong task)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode == "wrong_task":
            others = [p for p in self.by_prompt if p != prompt and self.by_prompt[p]]
            if not others:
                return None, 3
            pool = self.by_prompt[others[int(rng.integers(len(others)))]]
            return pool[int(rng.integers(len(pool)))], 3
        for tier, pool in enumerate(self.tiers(prompt, group=group, exclude_key=exclude_key)):
            if pool:
                return pool[int(rng.integers(len(pool)))], tier
        return None, -1

    @staticmethod
    def frame_index(reference: StoredEpisode, state: np.ndarray, step: int, offset: int, *,
                    mode: str = "matched", scale: AlignScale = AlignScale()) -> int:
        steps = np.asarray(reference["step"])
        if mode == "wrong_task":
            # No state correspondence exists across tasks; keep only the progress cue.
            return index_after(steps, float(step) + offset)
        matched = align(np.asarray(reference["state"]), steps, state, step, scale)
        return index_after(steps, float(steps[matched]) + offset)

    def lookup(self, prompt: str, state: np.ndarray, step: int, offset: int, rng: np.random.Generator, *,
               mode: str = "matched", group: str | None = None, exclude_key: str | None = None):
        """``(frame uint8 HWC, reference key, frame index, tier)`` or ``None`` if nothing is available."""
        reference, tier = self.choose(prompt, rng, mode=mode, group=group, exclude_key=exclude_key)
        if reference is None:
            return None
        index = self.frame_index(reference, state, step, offset, mode=mode)
        return np.asarray(reference["base"][index]), reference.key, index, tier


class OnlineReference:
    """Picks one reference trajectory per episode and follows it, for teacher-mode rollouts.

    Re-choosing the trajectory at every query would let the teacher flip between solutions
    mid-episode; one trajectory per episode is what "the teacher sees a solution" means.
    """

    def __init__(self, library: ReferenceLibrary, prompt: str, offset: int, rng: np.random.Generator, *,
                 mode: str = "matched", group: str | None = None):
        self.reference, self.tier = library.choose(prompt, rng, mode=mode, group=group)
        self.offset, self.mode = int(offset), mode

    @property
    def available(self) -> bool:
        return self.reference is not None

    def __call__(self, state: np.ndarray, step: int) -> tuple[np.ndarray, int]:
        index = ReferenceLibrary.frame_index(self.reference, state, step, self.offset, mode=self.mode)
        return np.asarray(self.reference["base"][index]), index
