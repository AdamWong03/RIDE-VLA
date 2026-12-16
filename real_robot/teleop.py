"""Dry-run teleoperation controller sharing the RobotInterface safety layer."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

from .config import JoystickConfig, TeleopConfig
from .joystick import JoystickIntent, JoystickMapper, JoystickSnapshot
from .robot import RobotInterface
from .types import Action, CommandResult, JOINT_DIM, RobotState, now_ns


@dataclass
class TeleopTick:
    t_mono_ns: int
    t_wall_ns: int
    snapshot: JoystickSnapshot
    intent: JoystickIntent
    candidate: Action
    result: CommandResult
    step_deg: float
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_mono_ns": self.t_mono_ns,
            "t_wall_ns": self.t_wall_ns,
            "snapshot": self.snapshot.to_dict(),
            "intent": self.intent.to_dict(),
            "candidate": self.candidate.as_dict(),
            "result": self.result.to_dict(),
            "step_deg": self.step_deg,
            "note": self.note,
        }


class TeleopController:
    """Turns joystick snapshots into candidate actions and asks RobotInterface to validate them.

    The controller never writes hardware directly.  It keeps a preview candidate target
    initialized from measured state; actions rejected by the safety layer are recorded and
    returned, never dispatched.
    """

    def __init__(
        self,
        robot: RobotInterface,
        cfg: TeleopConfig,
        *,
        joystick_cfg: Optional[JoystickConfig] = None,
        mapper: Optional[JoystickMapper] = None,
    ) -> None:
        self.robot = robot
        self.cfg = cfg
        self.joystick_cfg = joystick_cfg or JoystickConfig()
        self.mapper = mapper or JoystickMapper(self.joystick_cfg)
        self.preview_joints_deg: Optional[list[float]] = None
        self.preview_gripper: Optional[float] = None
        self.step_deg = float(cfg.step_default_deg)
        self._prev_step_up = False
        self._prev_step_down = False
        self._initialized = False

    def initialize_from_state(self, state: RobotState) -> None:
        self.preview_joints_deg = list(state.joints_deg)
        self.preview_gripper = (
            float(state.gripper_value)
            if state.gripper_value is not None
            else float(self.cfg.gripper_open_value)
        )
        self._initialized = True

    def _apply_preview_clamp(self, joints: list[float]) -> list[float]:
        lo, hi = self.cfg.preview_joint_min_deg, self.cfg.preview_joint_max_deg
        if lo is None or hi is None:
            return joints
        return [max(float(lo[i]), min(float(hi[i]), float(joints[i]))) for i in range(JOINT_DIM)]

    def reset_preview(self, state: RobotState) -> None:
        if not self._initialized:
            self.initialize_from_state(state)
            return
        self.preview_joints_deg = list(state.joints_deg)
        if state.gripper_value is not None:
            self.preview_gripper = float(state.gripper_value)

    def tick(self, snapshot: JoystickSnapshot, state: RobotState, *, source: str = "teleop") -> TeleopTick:
        now_m, now_w = now_ns()
        if not self._initialized:
            self.initialize_from_state(state)
        assert self.preview_joints_deg is not None
        assert self.preview_gripper is not None
        intent = self.mapper.compute(
            snapshot,
            gripper_open_value=self.cfg.gripper_open_value,
            gripper_close_value=self.cfg.gripper_close_value,
        )

        # Edge-detect step size buttons so holding L1/L2 changes the step once, not every tick.
        step_up_now = bool(snapshot.buttons.get(self.joystick_cfg.step_up_button, 0))
        step_down_now = bool(snapshot.buttons.get(self.joystick_cfg.step_down_button, 0))
        step_change = 0
        if step_up_now and not self._prev_step_up:
            step_change += 1
        if step_down_now and not self._prev_step_down:
            step_change -= 1
        self._prev_step_up, self._prev_step_down = step_up_now, step_down_now
        self.step_deg = max(
            float(self.cfg.step_min_deg),
            min(float(self.cfg.step_max_deg), self.step_deg + step_change),
        )

        if intent.reset_target:
            self.preview_joints_deg = list(state.joints_deg)
            if state.gripper_value is not None:
                self.preview_gripper = float(state.gripper_value)
        else:
            for j, d in enumerate(intent.joint_dirs):
                if d:
                    self.preview_joints_deg[j] += float(d) * self.step_deg
            self.preview_joints_deg = self._apply_preview_clamp(self.preview_joints_deg)
            if intent.gripper_set is not None:
                self.preview_gripper = float(intent.gripper_set)
            if intent.gripper_delta:
                self.preview_gripper += float(intent.gripper_delta) * float(self.cfg.gripper_step)
            self.preview_gripper = max(
                float(self.cfg.gripper_min), min(float(self.cfg.gripper_max), float(self.preview_gripper))
            )

        candidate = Action(tuple(self.preview_joints_deg), float(self.preview_gripper))
        raw_input = {
            "intent": intent.to_dict(),
            "step_deg": self.step_deg,
            "axes": {str(k): int(v) for k, v in sorted(snapshot.axes.items())},
            "buttons": {str(k): int(v) for k, v in sorted(snapshot.buttons.items())},
        }
        result = self.robot.request_action(candidate, source=source, state_hint=state, raw_input=raw_input)
        note = "dry_run_validated" if result.accepted and result.dry_run else ""
        if not result.accepted:
            note = "; ".join(result.violations)
        return TeleopTick(
            t_mono_ns=now_m,
            t_wall_ns=now_w,
            snapshot=snapshot,
            intent=intent,
            candidate=candidate,
            result=result,
            step_deg=self.step_deg,
            note=note,
        )
