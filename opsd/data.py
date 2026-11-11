"""Training samples. Every sample, whatever its source, comes out with the same keys:

``image``/``image_mask``/``state``/``tokenized_prompt``/``tokenized_prompt_mask`` (openpi's model
input, reference frame in the third slot), plus

* ``kind``: ``FM`` (flow-matching on a target chunk) or ``DISTILL`` (match the teacher);
* ``actions``: the FM target chunk in model space (zeros for ``DISTILL``);
* ``x_t``/``t``: the flow state and time the *student's sampler visited* (``DISTILL`` only).

Sources:

``DemoDataset``      few-shot demonstrations, FM, reference = the demo's own future frame
                     (hindsight), switched on with probability ``1 - ref_dropout``. This is
                     what teaches the teacher channel.
``SuccessDataset``   the student's successful rollouts, FM on the chunk it sampled, hindsight
                     reference with the same dropout. (rejection-sampling / RFT data)
``DistillDataset``   states the student visited, at the flow states it visited; the reference
                     is a successful trajectory of the same task (``reference.py``), shown only
                     to the teacher.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from opsd.inputs import ACTION_DIM_REAL, input_transform, norm_stats_digest
from opsd.reference import ReferenceLibrary, hindsight_index
from opsd.store import StoredEpisode

FM, DISTILL = 0, 1


def _rng(index: int) -> np.random.Generator:
    # Differs per worker (torch seeds each worker) and per item; reproducible given the seed.
    return np.random.default_rng((torch.initial_seed() * 1_000_003 + int(index)) % 2**63)


def _finalize(model_input: dict, *, kind: int, horizon: int, action_dim: int, actions=None, x_t=None,
              t: float = 0.0) -> dict:
    zeros = np.zeros((horizon, action_dim), dtype=np.float32)
    out = {k: model_input[k] for k in ("image", "image_mask", "state", "tokenized_prompt", "tokenized_prompt_mask")}
    out["kind"] = np.int64(kind)
    out["actions"] = zeros if actions is None else np.asarray(actions, dtype=np.float32)
    out["x_t"] = zeros if x_t is None else np.asarray(x_t, dtype=np.float32)
    out["t"] = np.float32(t)
    return out


def _model_space_chunk(chunk: np.ndarray, horizon: int, action_dim: int) -> np.ndarray:
    """A sampled chunk as an FM target: the padded channels are zero in every demo target, so
    they are zero here too rather than whatever the sampler left in them."""
    target = np.zeros((horizon, action_dim), dtype=np.float32)
    target[:, :ACTION_DIM_REAL] = np.asarray(chunk, dtype=np.float32)[:horizon, :ACTION_DIM_REAL]
    return target


# ----------------------------------------------------------------------------- demonstrations

def _episode_tasks(meta) -> dict[int, str]:
    """episode index -> task string, for the LeRobot metadata versions openpi pins."""
    episodes = meta.episodes
    items = episodes.items() if isinstance(episodes, dict) else enumerate(episodes)
    out = {}
    for index, info in items:
        tasks = info.get("tasks") or [meta.tasks[int(info["task_index"])]]
        out[int(info.get("episode_index", index))] = str(tasks[0])
    return out


def select_demo_episodes(repo_id: str, per_task: int, seed: int) -> dict[str, list[int]]:
    """``per_task`` demonstrations per task, drawn once and written down so every arm uses the
    same ones. ``per_task=1`` on ``physical-intelligence/libero`` is 40 trajectories, the
    few-shot budget piRL uses for pi0.5."""
    from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

    by_task: dict[str, list[int]] = defaultdict(list)
    for episode, task in sorted(_episode_tasks(LeRobotDatasetMetadata(repo_id)).items()):
        by_task[task].append(episode)
    rng = np.random.default_rng(seed)
    return {task: sorted(int(e) for e in rng.choice(eps, size=min(per_task, len(eps)), replace=False))
            for task, eps in sorted(by_task.items())}


def load_demo_selection(path: str | Path) -> list[int]:
    selection = json.loads(Path(path).read_text())
    return sorted(e for eps in selection["episodes"].values() for e in eps)


class DemoDataset(torch.utils.data.Dataset):
    def __init__(self, repo_id: str, episodes: Sequence[int], model_cfg, norm_stats, *,
                 ref_offsets: Sequence[int], ref_dropout: float):
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

        meta = LeRobotDatasetMetadata(repo_id)
        self.offsets = [0, *[int(o) for o in ref_offsets]]
        horizon = model_cfg.action_horizon
        self.dataset = LeRobotDataset(repo_id, episodes=list(episodes), delta_timestamps={
            "actions": [t / meta.fps for t in range(horizon)],
            # frame 0 is the current view; the rest are hindsight candidates (clamped at the end
            # of the episode by LeRobot, i.e. the goal frame).
            "image": [o / meta.fps for o in self.offsets],
        })
        self.tasks = meta.tasks
        self.transform = input_transform(model_cfg, norm_stats)
        self.ref_dropout = float(ref_dropout)
        self.horizon, self.action_dim = horizon, model_cfg.action_dim

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        rng = _rng(index)
        item = self.dataset[int(index)]
        frames = np.asarray(item["image"])  # (1 + len(offsets), C, H, W) float in [0, 1]
        choice = int(rng.integers(1, len(self.offsets)))
        sample = {
            "observation/image": frames[0],
            "observation/wrist_image": np.asarray(item["wrist_image"]),
            "observation/state": np.asarray(item["state"]),
            "observation/reference": frames[choice],
            "observation/reference_on": bool(rng.random() >= self.ref_dropout),
            "actions": np.asarray(item["actions"]),
            "prompt": self.tasks[int(item["task_index"])],
        }
        model_input = self.transform(sample)
        return _finalize(model_input, kind=FM, horizon=self.horizon, action_dim=self.action_dim,
                         actions=model_input["actions"])


# ----------------------------------------------------------------------------- rollouts

def check_digest(episodes: Sequence[StoredEpisode], norm_stats) -> None:
    digest = norm_stats_digest(norm_stats)
    bad = sorted({e.meta.get("norm_digest") for e in episodes} - {digest})
    if bad:
        raise ValueError(f"rollouts were sampled under norm stats {bad}, training uses {digest}: their flow "
                         "states and chunks are in a different normalised space")


class _RolloutBase(torch.utils.data.Dataset):
    def __init__(self, episodes: Sequence[StoredEpisode], model_cfg, norm_stats):
        check_digest(episodes, norm_stats)
        self.episodes = list(episodes)
        self.transform = input_transform(model_cfg, norm_stats)
        self.horizon, self.action_dim = model_cfg.action_horizon, model_cfg.action_dim
        self.rows: list[tuple] = []

    def __len__(self) -> int:
        return len(self.rows)

    def _raw(self, episode: StoredEpisode, d: int) -> dict:
        return {
            "observation/image": np.asarray(episode["base"][d]),
            "observation/wrist_image": np.asarray(episode["wrist"][d]),
            "observation/state": np.asarray(episode["state"][d]),
            "prompt": str(episode.meta["prompt"]),
        }


class SuccessDataset(_RolloutBase):
    """FM on the chunks of successful student rollouts (every query of every success)."""

    def __init__(self, episodes, model_cfg, norm_stats, *, ref_offsets: Sequence[int], ref_dropout: float):
        super().__init__([e for e in episodes if e.success], model_cfg, norm_stats)
        self.ref_offsets, self.ref_dropout = [int(o) for o in ref_offsets], float(ref_dropout)
        self.rows = [(i, d) for i, e in enumerate(self.episodes) for d in range(e.length)]

    def __getitem__(self, index: int) -> dict:
        rng = _rng(index)
        i, d = self.rows[int(index)]
        episode = self.episodes[i]
        sample = self._raw(episode, d)
        offset = self.ref_offsets[int(rng.integers(len(self.ref_offsets)))]
        sample["observation/reference"] = np.asarray(episode["base"][hindsight_index(episode["step"], d, offset)])
        sample["observation/reference_on"] = bool(rng.random() >= self.ref_dropout)
        model_input = self.transform(sample)
        target = _model_space_chunk(episode["chunk"][d], self.horizon, self.action_dim)
        return _finalize(model_input, kind=FM, horizon=self.horizon, action_dim=self.action_dim, actions=target)


class DistillDataset(_RolloutBase):
    """Student-visited (state, flow state) pairs with the reference the teacher will see.

    The reference is assigned once, when the dataset is built, so a sample's teacher target
    does not depend on which worker loads it. ``ref_mode="none"`` keeps the reference slot off
    for the teacher too: the self-distillation-without-privileged-information control.
    """

    def __init__(self, episodes, model_cfg, norm_stats, library: ReferenceLibrary, *, ref_offset: int,
                 ref_mode: str = "matched", distill_on: str = "all", path_steps: Sequence[int] | None = None,
                 seed: int = 0):
        if distill_on not in ("all", "failed"):
            raise ValueError("distill_on must be 'all' or 'failed'")
        pool = [e for e in episodes if distill_on == "all" or not e.success]
        super().__init__([e for e in pool if e.has("path")], model_cfg, norm_stats)
        self.ref_mode = ref_mode
        self.path_steps = None if path_steps is None else [int(k) for k in path_steps]
        self.references: dict[str, StoredEpisode] = {}
        rng = np.random.default_rng(seed)
        self.tiers = defaultdict(int)
        for i, episode in enumerate(self.episodes):
            for d in range(episode.length):
                if ref_mode == "none":
                    self.rows.append((i, d, None, -1))
                    continue
                found = library.lookup(str(episode.meta["prompt"]), np.asarray(episode["state"][d]),
                                       int(episode["step"][d]), ref_offset, rng, mode=ref_mode,
                                       group=episode.meta.get("group"), exclude_key=episode.key)
                if found is None:
                    self.tiers["missing"] += 1
                    continue
                _, ref_key, ref_index, tier = found
                self.tiers[tier] += 1
                self.rows.append((i, d, ref_key, ref_index))
        for episodes_ in library.by_prompt.values():
            for reference in episodes_:
                self.references[reference.key] = reference

    def __getitem__(self, index: int) -> dict:
        rng = _rng(index)
        i, d, ref_key, ref_index = self.rows[int(index)]
        episode = self.episodes[i]
        sample = self._raw(episode, d)
        if ref_key is not None:
            sample["observation/reference"] = np.asarray(self.references[ref_key]["base"][ref_index])
        else:
            sample["observation/reference"] = np.zeros_like(sample["observation/image"])
        sample["observation/reference_on"] = False  # the student's view; the trainer flips it for the teacher
        model_input = self.transform(sample)
        times = np.asarray(episode["times"])
        steps = self.path_steps if self.path_steps is not None else range(len(times))
        k = list(steps)[int(rng.integers(len(steps)))]
        return _finalize(model_input, kind=DISTILL, horizon=self.horizon, action_dim=self.action_dim,
                         x_t=np.asarray(episode["path"][d, k], dtype=np.float32), t=float(times[k]))

    def summary(self) -> dict:
        return {"rows": len(self.rows), "episodes": len(self.episodes),
                "reference_tiers": {str(k): v for k, v in sorted(self.tiers.items(), key=lambda kv: str(kv[0]))}}
