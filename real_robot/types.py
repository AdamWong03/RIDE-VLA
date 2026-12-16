"""Shared data types for the NOSD real-robot acquisition stack.

All units are explicit in field names:

* joint angles / joint targets: degrees, 6-DOF absolute values, J1..J6
* gripper target / gripper value: device units 0..100 (candidate policy channels may be
  re-scaled later by the dataset converter; raw acquisition keeps device units)
* end-effector pose from ``pymycobot.get_coords()``: x,y,z mm and rx,ry,rz degrees in the
  robot base frame.  The Euler angle convention still requires on-site verification.
* timestamps: both ``time.monotonic_ns()`` (within-host ordering/alignment) and
  ``time.time_ns()`` (wall clock, can jump) are stored for every sample.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

JOINT_DIM = 6
ACTION_DIM = 7  # 6 absolute joint targets (deg) + 1 gripper target (0..100 device units)
GRIPPER_MIN = 0.0
GRIPPER_MAX = 100.0
INTERFACE_VERSION = "nosd-real-robot/1"


def now_ns() -> tuple[int, int]:
    """Return ``(monotonic_ns, wall_ns)`` sampled as close together as possible."""
    return time.monotonic_ns(), time.time_ns()


def wall_ns_to_iso(wall_ns: int) -> str:
    return datetime.fromtimestamp(wall_ns / 1e9, tz=timezone.utc).astimezone().isoformat(timespec="milliseconds")


def _as_float_tuple(values: Any, length: int, name: str) -> tuple[float, ...]:
    if values is None:
        raise ValueError(f"{name} must not be None")
    seq = tuple(values)
    if len(seq) != length:
        raise ValueError(f"{name} must have length {length}, got {len(seq)}")
    return tuple(float(v) for v in seq)


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


@dataclass(frozen=True)
class Action:
    """Expert/policy action: 6 absolute joint targets + 1 gripper target.

    This is deliberately not the LIBERO 7-axis OSC delta action.  Converting this action
    into policy-normalised labels is a separate dataset-converter concern.
    """

    joint_targets_deg: tuple[float, ...]
    gripper_target: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "joint_targets_deg", _as_float_tuple(self.joint_targets_deg, JOINT_DIM, "joint_targets_deg")
        )
        object.__setattr__(self, "gripper_target", float(self.gripper_target))

    @classmethod
    def from_vector(cls, values: Iterable[float]) -> "Action":
        seq = tuple(values)
        if len(seq) != ACTION_DIM:
            raise ValueError(f"action vector must have {ACTION_DIM} values, got {len(seq)}")
        return cls(tuple(float(v) for v in seq[:JOINT_DIM]), float(seq[JOINT_DIM]))

    def as_vector(self) -> tuple[float, ...]:
        return self.joint_targets_deg + (self.gripper_target,)

    def to_list(self) -> list[float]:
        return list(self.as_vector())

    def as_dict(self) -> dict[str, Any]:
        return {
            "joint_targets_deg": list(self.joint_targets_deg),
            "gripper_target": self.gripper_target,
        }

    def finite_violations(self) -> list[str]:
        problems: list[str] = []
        for i, v in enumerate(self.joint_targets_deg):
            if not _is_finite_number(v):
                problems.append(f"joint[{i}] is not finite: {v!r}")
        if not _is_finite_number(self.gripper_target):
            problems.append(f"gripper_target is not finite: {self.gripper_target!r}")
        return problems


@dataclass
class RobotState:
    """A read-only robot state sample."""

    t_mono_ns: int
    t_wall_ns: int
    joints_deg: tuple[float, ...]
    gripper_value: Optional[float] = None
    eef_pose_mm_deg: Optional[tuple[float, ...]] = None
    error_code: Optional[int] = None
    is_moving: Optional[bool] = None
    is_paused: Optional[bool] = None
    fresh_mode: Optional[int] = None
    power_on: Optional[int] = None
    controller_connected: Optional[int] = None
    source: str = "unknown"
    read_latency_ms: Optional[float] = None

    def __post_init__(self) -> None:
        self.joints_deg = _as_float_tuple(self.joints_deg, JOINT_DIM, "joints_deg")
        if self.gripper_value is not None:
            self.gripper_value = float(self.gripper_value)
        if self.eef_pose_mm_deg is not None:
            self.eef_pose_mm_deg = _as_float_tuple(self.eef_pose_mm_deg, JOINT_DIM, "eef_pose_mm_deg")

    def age_ns(self, now_mono_ns: Optional[int] = None) -> int:
        if now_mono_ns is None:
            now_mono_ns = time.monotonic_ns()
        return max(0, int(now_mono_ns - self.t_mono_ns))

    def finite_violations(self) -> list[str]:
        problems: list[str] = []
        for i, v in enumerate(self.joints_deg):
            if not _is_finite_number(v):
                problems.append(f"state joint[{i}] is not finite: {v!r}")
        if self.gripper_value is not None and not _is_finite_number(self.gripper_value):
            problems.append(f"state gripper_value is not finite: {self.gripper_value!r}")
        if self.eef_pose_mm_deg is not None:
            for i, v in enumerate(self.eef_pose_mm_deg):
                if not _is_finite_number(v):
                    problems.append(f"state eef_pose[{i}] is not finite: {v!r}")
        if self.error_code is not None and not isinstance(self.error_code, int):
            problems.append(f"state error_code is not an int: {self.error_code!r}")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_mono_ns": int(self.t_mono_ns),
            "t_wall_ns": int(self.t_wall_ns),
            "source": self.source,
            "joints_deg": list(self.joints_deg),
            "gripper_value": self.gripper_value,
            "eef_pose_mm_deg": list(self.eef_pose_mm_deg) if self.eef_pose_mm_deg is not None else None,
            "error_code": self.error_code,
            "is_moving": self.is_moving,
            "is_paused": self.is_paused,
            "fresh_mode": self.fresh_mode,
            "power_on": self.power_on,
            "controller_connected": self.controller_connected,
            "read_latency_ms": self.read_latency_ms,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RobotState":
        return cls(
            t_mono_ns=int(d["t_mono_ns"]),
            t_wall_ns=int(d["t_wall_ns"]),
            joints_deg=tuple(d["joints_deg"]),
            gripper_value=d.get("gripper_value"),
            eef_pose_mm_deg=tuple(d["eef_pose_mm_deg"]) if d.get("eef_pose_mm_deg") is not None else None,
            error_code=d.get("error_code"),
            is_moving=d.get("is_moving"),
            is_paused=d.get("is_paused"),
            fresh_mode=d.get("fresh_mode"),
            power_on=d.get("power_on"),
            controller_connected=d.get("controller_connected"),
            source=d.get("source", "unknown"),
            read_latency_ms=d.get("read_latency_ms"),
        )


@dataclass
class CommandResult:
    """Result of validating (and possibly dispatching) one requested action."""

    request_id: str
    t_request_mono_ns: int
    t_request_wall_ns: int
    action: Action
    accepted: bool
    violations: list[str] = field(default_factory=list)
    dry_run: bool = True
    dispatched: bool = False
    dispatched_action: Optional[Action] = None
    t_validate_mono_ns: Optional[int] = None
    t_dispatch_mono_ns: Optional[int] = None
    t_dispatch_wall_ns: Optional[int] = None
    feedback_state: Optional[RobotState] = None
    feedback_t_mono_ns: Optional[int] = None
    note: str = ""
    # Optional transport-level execution trace (planned control backend): exact send-call
    # start/complete timestamps and per-call details.  RobotInterface.t_dispatch_* is the
    # return timestamp of backend.apply_action(); trace timestamps locate the actual sends.
    dispatch_started_mono_ns: Optional[int] = None
    dispatch_completed_mono_ns: Optional[int] = None
    dispatch_trace: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "t_request_mono_ns": int(self.t_request_mono_ns),
            "t_request_wall_ns": int(self.t_request_wall_ns),
            "requested": self.action.as_dict(),
            "accepted": bool(self.accepted),
            "violations": list(self.violations),
            "dry_run": bool(self.dry_run),
            "dispatched": bool(self.dispatched),
            "dispatched_action": self.dispatched_action.as_dict() if self.dispatched_action else None,
            "t_validate_mono_ns": self.t_validate_mono_ns,
            "t_dispatch_mono_ns": self.t_dispatch_mono_ns,
            "t_dispatch_wall_ns": self.t_dispatch_wall_ns,
            "dispatch_started_mono_ns": self.dispatch_started_mono_ns,
            "dispatch_completed_mono_ns": self.dispatch_completed_mono_ns,
            "dispatch_trace": self.dispatch_trace,
            "feedback_state": self.feedback_state.to_dict() if self.feedback_state else None,
            "feedback_t_mono_ns": self.feedback_t_mono_ns,
            "note": self.note,
        }


def to_bool_or_none(value: Any) -> Optional[bool]:
    if value is None:
        return None
    return bool(value)
