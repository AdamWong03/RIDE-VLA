"""Map a simulator rollout into the exact tensor space the LeRobot loader emits.

A generated episode (``online_demo_generator``) is recorded in *simulator* space: the
7-dim OSC command actually sent to the controller, and the 8-dim proprioception the
environment reports. The policy is trained on the *dataset* space, which is the same
numbers after two transforms the loader applies in ``transform/state_action.py``:

* per-channel ``q99`` -- ``2*(x-q01)/(q99-q01) - 1``, clipped to +-2.2, with the channel
  passed through unchanged when ``q01 == q99``;
* ``binary`` -- ``(x > 0.5)``, used for the gripper.

Skipping that step is not a cosmetic difference. ``pi05_intent._prepare_examples``
collates whatever the sample carries; it does not normalize. Feeding a rollout's raw
command as an action chunk would train the policy to reproduce OSC deltas where it
expects normalized ones -- and the squashed-by-design q99 range is roughly ±1, so the
error is invisible in the loss.

There is a *convention* difference on the gripper channel as well:

===================  =========================  =======================
space                channel 6 values           meaning
===================  =========================  =======================
dataset (LeRobot)    {0.0, 1.0}                 1.0 = open
simulator (OSC_POSE) [-1.0, +1.0]              -1.0 = open, +1.0 = close
===================  =========================  =======================

Measured on ``put the cream cheese in the bowl``: replaying a demonstration with
``1 - 2*dataset`` succeeds, with ``2*dataset - 1`` or with the dataset value passed
straight through it fails, and commanding -1/+1 directly opens/closes the fingers
(``robot0_gripper_qpos`` 0.0392 vs 0.0009). Getting this backwards makes every rollout
grasp at air, which is why it is a named function and not an inline expression.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

#: ``observation.state`` layout of the LIBERO LeRobot conversion: end-effector pose, then
#: the two finger positions as robosuite reports them (``robot0_gripper_qpos`` is
#: ``[+x, -x]``). Verified against ``meta/modality.json`` *and* the raw parquet.
STATE_LAYOUT = ("x", "y", "z", "roll", "pitch", "yaw", "gripper_joint0", "gripper_joint1")

#: ``action`` layout: 6 OSC deltas + 1 gripper command.
ACTION_LAYOUT = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")

#: Which normalization the loader applies to each channel. ``state[6]`` is named "pad"
#: upstream but carries the positive finger position, so it is normalized like the rest;
#: ``state[7]`` is the negative finger, and ``(x > 0.5)`` turns it into a constant 0.0.
#: Reproduced faithfully rather than "fixed": the policy was trained on that tensor.
STATE_MODES = ("q99",) * 7 + ("binary",)
ACTION_MODES = ("q99",) * 6 + ("binary",)

Q99_CLIP = 2.2
BINARY_THRESHOLD = 0.5


def dataset_gripper_to_sim(value: Any) -> np.ndarray:
    """``{0=closed, 1=open}`` -> ``{-1=open, +1=close}``, the OSC_POSE convention."""
    return 1.0 - 2.0 * np.asarray(value, dtype=np.float64)


def sim_gripper_to_dataset(value: Any) -> np.ndarray:
    """Inverse of :func:`dataset_gripper_to_sim`."""
    return (1.0 - np.asarray(value, dtype=np.float64)) / 2.0


def _q99(x: np.ndarray, q01: np.ndarray, q99: np.ndarray, channels: np.ndarray) -> np.ndarray:
    """Bit-for-bit the loader's ``Normalizer.forward`` q99 branch, on ``channels`` only."""
    mask = channels & (q01 != q99)
    out = np.array(x, dtype=np.float64, copy=True)
    out[..., mask] = 2.0 * (x[..., mask] - q01[mask]) / (q99[mask] - q01[mask]) - 1.0
    return np.clip(out, -Q99_CLIP, Q99_CLIP)


def _binary(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) > BINARY_THRESHOLD).astype(np.float64)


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
    def from_statistics(cls, source: Any, embodiment: str = "franka") -> "DatasetSpace":
        """Read ``dataset_statistics.json`` (a path, or the parsed dict)."""
        data = source
        if isinstance(source, (str, Path)):
            path = Path(source).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"dataset statistics not found: {path}")
            with path.open(encoding="utf-8") as handle:
                data = json.load(handle)
        if not isinstance(data, Mapping):
            raise ValueError("dataset statistics must be a mapping")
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

    @staticmethod
    def _state_channels() -> np.ndarray:
        # every channel but the last is q99; the last (negative finger) is binary
        return np.array([True] * (len(STATE_LAYOUT) - 1) + [False])

    @staticmethod
    def _action_channels() -> np.ndarray:
        return np.array([True] * (len(ACTION_LAYOUT) - 1) + [False])

    # -- the two conversions ----------------------------------------------
    def state(self, raw: np.ndarray) -> np.ndarray:
        """Simulator proprioception -> the tensor the policy was trained on."""
        value = np.asarray(raw, dtype=np.float64)
        if value.shape[-1] != len(STATE_LAYOUT):
            raise ValueError(f"state must be {len(STATE_LAYOUT)}-wide, got {value.shape}")
        out = _q99(value, self.state_q01, self.state_q99, self._state_channels())
        out[..., -1] = _binary(value[..., -1])
        return out

    def action(self, sim_command: np.ndarray) -> np.ndarray:
        """Simulator OSC command -> the action-label space of the dataset."""
        value = np.asarray(sim_command, dtype=np.float64)
        if value.shape[-1] != len(ACTION_LAYOUT):
            raise ValueError(f"action must be {len(ACTION_LAYOUT)}-wide, got {value.shape}")
        raw = np.array(value, dtype=np.float64, copy=True)
        raw[..., -1] = sim_gripper_to_dataset(value[..., -1])
        out = _q99(raw, self.action_q01, self.action_q99, self._action_channels())
        out[..., -1] = _binary(raw[..., -1])
        return out

    def action_to_sim(self, dataset_action: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`action`, for checking a round trip."""
        value = np.asarray(dataset_action, dtype=np.float64)
        out = np.array(value, dtype=np.float64, copy=True)
        mask = self.action_q01[:6] != self.action_q99[:6]
        denom = np.where(mask, self.action_q99[:6] - self.action_q01[:6], 1.0)
        out[..., :6] = np.where(
            mask,
            (np.clip(value[..., :6], -Q99_CLIP, Q99_CLIP) + 1.0) / 2.0 * denom + self.action_q01[:6],
            value[..., :6],
        )
        out[..., -1] = dataset_gripper_to_sim(value[..., -1])
        return out


def example_from_demo(
    *,
    images: Sequence[Any],
    state: np.ndarray,
    actions: np.ndarray,
    instruction: str,
    space: DatasetSpace,
    source: str,
) -> dict:
    """One training sample in the loader's own schema, from a simulated frame."""
    return {
        "image": list(images),
        "lang": instruction,
        "state": np.asarray(space.state(state), dtype=np.float32),
        "action": np.asarray(space.action(actions), dtype=np.float32),
        "_source": source,
    }
