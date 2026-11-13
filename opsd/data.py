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
``SuccessDataset``   the student's successful rollouts, FM on the actions it executed,
                     hindsight reference with the same dropout. (rejection-sampling / RFT data)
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

from opsd.inputs import input_transform, norm_stats_digest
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
    """Frames of the selected demonstrations, with openpi's action window and a hindsight frame.

    The windows are built here rather than with LeRobot's ``delta_timestamps``: in the LeRobot
    revision openpi pins (0cf8648), ``_get_query_indices`` indexes the *subset's*
    ``episode_data_index`` with the *global* episode index, so any ``episodes=`` subset gets
    wrong (or out-of-range) windows. Same semantics as openpi otherwise: the action chunk is the
    next ``H`` actions, clamped to the last one at the episode end.
    """

    def __init__(self, repo_id: str, episodes: Sequence[int], model_cfg, norm_stats, *,
                 ref_offsets: Sequence[int], ref_dropout: float):
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

        meta = LeRobotDatasetMetadata(repo_id)
        self.offsets = [int(o) for o in ref_offsets]
        self.horizon, self.action_dim = model_cfg.action_horizon, model_cfg.action_dim
        self.dataset = LeRobotDataset(repo_id, episodes=sorted(int(e) for e in episodes))
        columns = self.dataset.hf_dataset.with_format("numpy")
        self.actions = np.stack(columns["actions"]).astype(np.float32)
        episode_index = np.asarray(columns["episode_index"]).reshape(-1)
        # Episode bounds from the rows themselves, so they cannot disagree with the row order.
        change = np.flatnonzero(np.diff(episode_index)) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [len(episode_index)]])
        if len(starts) != len(set(episode_index.tolist())):
            raise ValueError("demonstration rows are not grouped by episode")
        self.end_of_row = np.repeat(ends, ends - starts)
        self.tasks = meta.tasks
        self.transform = input_transform(model_cfg, norm_stats)
        self.ref_dropout = float(ref_dropout)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        rng = _rng(index)
        index = int(index)
        last = int(self.end_of_row[index]) - 1
        item = self.dataset[index]
        window = np.minimum(np.arange(index, index + self.horizon), last)
        offset = self.offsets[int(rng.integers(len(self.offsets)))]
        reference = self.dataset[min(index + offset, last)]["image"]  # past the end: the goal frame
        sample = {
            "observation/image": np.asarray(item["image"]),
            "observation/wrist_image": np.asarray(item["wrist_image"]),
            "observation/state": np.asarray(item["state"]),
            "observation/reference": np.asarray(reference),
            "observation/reference_on": bool(rng.random() >= self.ref_dropout),
            "actions": self.actions[window],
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
    """FM on successful student rollouts, every query of every success.

    The target is what the robot actually executed from that query on (the next ``H`` raw
    actions, across consecutive queries, clamped at the end), i.e. the part of the behaviour
    the success certifies, normalised by the same transform as a demonstration's actions.
    The sampled chunk's unexecuted tail (with replan 5, half of it) is never a target.
    """

    def __init__(self, episodes, model_cfg, norm_stats, *, ref_offsets: Sequence[int], ref_dropout: float):
        super().__init__([e for e in episodes if e.success and e.has("executed")], model_cfg, norm_stats)
        self.ref_offsets, self.ref_dropout = [int(o) for o in ref_offsets], float(ref_dropout)
        self.rows = [(i, d) for i, e in enumerate(self.episodes) for d in range(e.length)]

    def _executed_window(self, episode: StoredEpisode, d: int) -> np.ndarray:
        executed = np.asarray(episode["executed"][d:])  # (queries left, replan, 7)
        flat = executed.reshape(-1, executed.shape[-1])[: self.horizon]
        if len(flat) < self.horizon:
            flat = np.concatenate([flat, np.repeat(flat[-1:], self.horizon - len(flat), axis=0)])
        return flat.astype(np.float32)

    def __getitem__(self, index: int) -> dict:
        rng = _rng(index)
        i, d = self.rows[int(index)]
        episode = self.episodes[i]
        sample = self._raw(episode, d)
        offset = self.ref_offsets[int(rng.integers(len(self.ref_offsets)))]
        sample["observation/reference"] = np.asarray(episode["base"][hindsight_index(episode["step"], d, offset)])
        sample["observation/reference_on"] = bool(rng.random() >= self.ref_dropout)
        sample["actions"] = self._executed_window(episode, d)
        model_input = self.transform(sample)
        return _finalize(model_input, kind=FM, horizon=self.horizon, action_dim=self.action_dim,
                         actions=model_input["actions"])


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
            rows = range(episode.length)
            if ref_mode == "none":
                self.rows += [(i, d, None, -1) for d in rows]
                continue
            # One reference trajectory per episode (the teacher sees one solution, as in
            # ``OnlineReference``); the frame within it follows the student's state.
            reference, tier = library.choose(str(episode.meta["prompt"]), rng, mode=ref_mode,
                                             group=episode.meta.get("group"), exclude_key=episode.key)
            if reference is None:
                self.tiers["missing"] += episode.length
                continue
            self.tiers[tier] += episode.length
            states, steps = np.asarray(episode["state"]), np.asarray(episode["step"])
            for d in rows:
                index = library.frame_index(reference, states[d], int(steps[d]), ref_offset, mode=ref_mode)
                self.rows.append((i, d, reference.key, index))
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
