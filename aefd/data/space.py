"""Quantile statistics and action labels for the paired LIBERO cache.

Cache states and actions are raw simulator values. PairedDataset normalises action labels
on all seven channels, including the signed gripper. State is normalised only by Inputs,
using the same checkpoint statistics as evaluation.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: ``observation.state`` layout of the LIBERO LeRobot conversion: end-effector pose, then
#: the two finger positions as robosuite reports them (``robot0_gripper_qpos`` is
#: ``[+x, -x]``). Verified against ``meta/modality.json`` *and* the raw parquet.
STATE_LAYOUT = ("x", "y", "z", "roll", "pitch", "yaw", "gripper_joint0", "gripper_joint1")

#: ``action`` layout: 6 OSC deltas + 1 gripper command.
ACTION_LAYOUT = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """robosuite's xyzw rotation convention, as used by the OpenPI LIBERO client."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = float(np.clip(quat[3], -1.0, 1.0))
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def robot_state(obs: dict) -> np.ndarray:
    """Eight simulator-space values shared by offline replay and closed-loop evaluation."""
    return np.concatenate(
        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
    ).astype(np.float32)


def q99(x: np.ndarray, q01: np.ndarray, q99_stats: np.ndarray, channels: np.ndarray) -> np.ndarray:
    """Bit-for-bit openpi's ``Normalize._normalize_quantile``, applied on ``channels`` only.

    No clip. This used to squash the result into +-2.2, which is not what the reference does and
    which silently flattened the tails: 0.18% of the action values in this dataset exceed that
    range, the worst by 1.1 (rotation about z), so the demonstration chunks a policy imitates were
    not the chunks the reference model was trained on.
    """
    mask = channels & (q01 != q99_stats)
    out = np.array(x, dtype=np.float64, copy=True)
    out[..., mask] = 2.0 * (x[..., mask] - q01[mask]) / (q99_stats[mask] - q01[mask] + 1e-6) - 1.0
    return out


@dataclass(frozen=True)
class DatasetSpace:
    """The loader's state/action normalization, applicable to a simulated sample."""

    state_q01: np.ndarray
    state_q99: np.ndarray
    action_q01: np.ndarray
    action_q99: np.ndarray
    embodiment: str = "franka"

    # -- construction ------------------------------------------------------
    @classmethod
    def from_statistics(cls, source: Any, embodiment: str = "franka") -> DatasetSpace:
        """Read ``dataset_statistics.json`` (a path, or the parsed dict)."""
        data = source
        if isinstance(source, str | Path):
            path = Path(source).expanduser()
            if path.is_dir():
                path = path / "norm_stats.json"
            if not path.is_file():
                raise FileNotFoundError(f"dataset statistics not found: {path}")
            with path.open(encoding="utf-8") as handle:
                data = json.load(handle)
        if not isinstance(data, Mapping):
            raise TypeError("dataset statistics must be a mapping")
        if "norm_stats" in data:
            # openpi's own file: {"norm_stats": {"state": {...}, "actions": {...}}}. One key differs
            # from the dataset_statistics spelling ("actions" for "action"), and it is the format the
            # checkpoints on this disk ship, so it is recognised rather than converted by hand.
            inner = data["norm_stats"]
            data = {"state": inner["state"], "action": inner["actions"]}
        block = data.get(embodiment, data)
        if not isinstance(block, Mapping) or "state" not in block or "action" not in block:
            raise ValueError(
                f"dataset statistics carry no '{embodiment}' state/action block; keys = {sorted(data)}"
            )
        space = cls(
            state_q01=np.asarray(block["state"]["q01"], dtype=np.float64),
            state_q99=np.asarray(block["state"]["q99"], dtype=np.float64),
            action_q01=np.asarray(block["action"]["q01"], dtype=np.float64),
            action_q99=np.asarray(block["action"]["q99"], dtype=np.float64),
            embodiment=embodiment,
        )
        space.validate()
        return space

    @classmethod
    def from_norm_stats(cls, norm_stats: Mapping[str, Any], embodiment: str = "franka") -> DatasetSpace:
        """Build from OpenPI's already-loaded ``norm_stats`` mapping (``state``/``actions``)."""
        block = norm_stats.get(embodiment, norm_stats)
        state, action = block["state"], block["actions"]
        space = cls(
            state_q01=np.asarray(state.q01, dtype=np.float64),
            state_q99=np.asarray(state.q99, dtype=np.float64),
            action_q01=np.asarray(action.q01, dtype=np.float64),
            action_q99=np.asarray(action.q99, dtype=np.float64),
            embodiment=embodiment,
        )
        space.validate()
        return space

    def validate(self) -> None:
        for name, array, width in (
            ("state q01", self.state_q01, len(STATE_LAYOUT)),
            ("state q99", self.state_q99, len(STATE_LAYOUT)),
            ("action q01", self.action_q01, len(ACTION_LAYOUT)),
            ("action q99", self.action_q99, len(ACTION_LAYOUT)),
        ):
            if array.shape != (width,):
                raise ValueError(f"{name} must have shape ({width},), got {array.shape}")
        for name, q01, q99 in (
            ("state", self.state_q01, self.state_q99),
            ("action", self.action_q01, self.action_q99),
        ):
            if np.any(q99 < q01):
                raise ValueError(f"{name}: q99 < q01 in at least one channel")

    def action_channels(self) -> np.ndarray:
        """Channels whose q01/q99 differ, i.e. the ones a quantile map applies to."""
        return np.asarray(self.action_q01 != self.action_q99)

    # -- the two conversions ----------------------------------------------
    def action(self, sim_command: np.ndarray) -> np.ndarray:
        """Simulator OSC command -> the normalised action label openpi trains on.

        All seven channels go through the same q99 mapping, the gripper included. The shipped
        quantiles say so: the gripper's q01/q99 are -1.0/0.919, i.e. the dataset stores the
        controller's own ``OSC_POSE`` range, not the ``{0=closed, 1=open}`` of the older pipeline
        this module was first written against. Special-casing it here would put the demonstration
        chunks in a different space from the teacher's output and make every downstream comparison
        (compatibility distance, the ``a_star + eps`` control, the range check) meaningless.
        """
        value = np.asarray(sim_command, dtype=np.float64)
        if value.shape[-1] != len(ACTION_LAYOUT):
            raise ValueError(f"action must be {len(ACTION_LAYOUT)}-wide, got {value.shape}")
        return q99(value, self.action_q01, self.action_q99, self.action_channels())

    def action_to_sim(self, dataset_action: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`action`, for checking a round trip."""
        value = np.asarray(dataset_action, dtype=np.float64)
        out = np.array(value, dtype=np.float64, copy=True)
        mask = self.action_channels()
        denom = np.where(mask, self.action_q99 - self.action_q01 + 1e-6, 1.0)
        out[...] = np.where(
            mask,
            (value + 1.0) / 2.0 * denom + self.action_q01,
            value,
        )
        return out
