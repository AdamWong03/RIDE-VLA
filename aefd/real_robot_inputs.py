"""OpenPI ``Inputs`` subclass implementing the real-robot 7-D state/action contract.

Only the two real-robot widths are accepted: raw state is 7-D (6 joint angles + gripper feedback)
and normalised action labels are 7-D (6 joint targets + gripper target).  Both are quantile
normalised with the converter's 7-channel statistics and zero-padded to the 32-channel model
width.  LIBERO's ``DatasetSpace``/8-D state/OSC action layout is never used.
"""
from __future__ import annotations

import dataclasses

import torch

from aefd.model import Inputs, device_tensor, pad_to_action_width
from aefd.real_robot_contract import (
    MODEL_ACTION_DIM,
    REAL_ACTION_DIM,
    REAL_STATE_DIM,
    RealRobotContractError,
)


def _stat_value(stats, name: str) -> torch.Tensor:
    value = stats[name] if isinstance(stats, dict) else getattr(stats, name)
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.shape != (REAL_STATE_DIM,):
        raise RealRobotContractError(f"real-robot norm_stats.{name} must have shape ({REAL_STATE_DIM},), got {tuple(tensor.shape)}")
    if not bool(torch.isfinite(tensor).all()):
        raise RealRobotContractError(f"real-robot norm_stats.{name} contains non-finite values")
    return tensor


@dataclasses.dataclass(frozen=True)
class RealRobotInputs(Inputs):
    """Real-robot variant of :class:`aefd.model.Inputs` (7-D state/action -> 32-channel model)."""

    def __post_init__(self) -> None:
        if int(self.action_dim) != MODEL_ACTION_DIM:
            raise RealRobotContractError(f"real-robot model action_dim must be {MODEL_ACTION_DIM}, got {self.action_dim}")
        if not isinstance(self.norm_stats, dict) or "state" not in self.norm_stats or "actions" not in self.norm_stats:
            raise RealRobotContractError("real-robot norm_stats must contain 'state' and 'actions' blocks")
        for kind in ("state", "actions"):
            block = self.norm_stats[kind]
            for key in ("q01", "q99"):
                value = _stat_value(block, key)
                if bool((value != value).any()):
                    raise RealRobotContractError("real-robot norm_stats contains NaN")
            q01 = _stat_value(block, "q01")
            q99 = _stat_value(block, "q99")
            if bool((q99 < q01).any()):
                raise RealRobotContractError(f"real-robot norm_stats[{kind}] has q99 < q01")

    def normalised_state(self, state, device) -> torch.Tensor:
        raw = device_tensor(state, device, torch.float32)
        if raw.shape[-1] != REAL_STATE_DIM:
            raise RealRobotContractError(
                f"real-robot raw state must be {REAL_STATE_DIM}-D (6 joints + gripper feedback), got last dim {raw.shape[-1]}"
            )
        block = self.norm_stats["state"]
        q01 = device_tensor(_stat_value(block, "q01"), device, torch.float32)
        q99 = device_tensor(_stat_value(block, "q99"), device, torch.float32)
        return (raw - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0

    def actions(self, batch, device) -> torch.Tensor:
        actions = device_tensor(batch["actions"], device, torch.float32)
        if actions.shape[-1] != REAL_ACTION_DIM:
            raise RealRobotContractError(
                f"real-robot actions must be {REAL_ACTION_DIM}-D normalised labels, got last dim {actions.shape[-1]}"
            )
        return pad_to_action_width(actions, self.action_dim)
