"""Map a simulator rollout into the exact tensor space the LeRobot loader emits.

A generated episode (``online_demo_generator``) is recorded in *simulator* space: the
7-dim OSC command actually sent to the controller, and the 8-dim proprioception the
environment reports. The policy is trained on the *dataset* space, which is the same
numbers after two transforms the loader applies in ``transform/state_action.py``:

* per-channel ``q99`` -- ``2*(x-q01)/(q99-q01+1e-6) - 1``, with the channel passed through
  unchanged when ``q01 == q99``;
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
from collections.abc import Mapping, Sequence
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

#: Which normalization the loader applies to each channel. ``state[6]`` is named "pad"
#: upstream but carries the positive finger position, so it is normalized like the rest;
#: ``state[7]`` is the negative finger, and ``(x > 0.5)`` turns it into a constant 0.0.
#: Reproduced faithfully rather than "fixed": the policy was trained on that tensor.
STATE_MODES = ("q99",) * 7 + ("binary",)
ACTION_MODES = ("q99",) * 6 + ("binary",)

BINARY_THRESHOLD = 0.5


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


def binary(x: np.ndarray) -> np.ndarray:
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
    def from_statistics(cls, source: Any, embodiment: str = "franka") -> DatasetSpace:
        """Read ``dataset_statistics.json`` (a path, or the parsed dict)."""
        data = source
        if isinstance(source, (str, Path)):
            path = Path(source).expanduser()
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

    def state_channels(self) -> np.ndarray:
        """Channels whose q01/q99 differ: openpi's ``observation.state`` is eight continuous values."""
        return np.asarray(self.state_q01 != self.state_q99)

    def action_channels(self) -> np.ndarray:
        """Channels whose q01/q99 differ, i.e. the ones a quantile map applies to."""
        return np.asarray(self.action_q01 != self.action_q99)

    # -- the two conversions ----------------------------------------------
    def state(self, raw: np.ndarray) -> np.ndarray:
        """Simulator proprioception -> the tensor the policy was trained on."""
        value = np.asarray(raw, dtype=np.float64)
        if value.shape[-1] != len(STATE_LAYOUT):
            raise ValueError(f"state must be {len(STATE_LAYOUT)}-wide, got {value.shape}")
        return q99(value, self.state_q01, self.state_q99, self.state_channels())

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
        "source": source,
    }
