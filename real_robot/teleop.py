"""Teleoperation controller sharing the RobotInterface safety layer.

Safety/UX rules:
* Hold-to-enable deadman (L2 by default): no action is requested unless the deadman is held.
* Releasing the deadman resets the preview target to measured state and suppresses dispatch;
  it never auto-homes or triggers a vendor initialization pose.
* Idle ticks, RESET/SELECT preview resets and duplicate constant targets are validated for
  display only (``preview_action``), never dispatched or recorded as executed actions.
* The preview target is initialized from measured state; no automatic homing exists.  SELECT
  only resets the preview to the current measured state.
* Joint-space control only: no end-effector IK is implemented here.
"""

from __future__ import annotations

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
    enable_held: bool = False
    action_requested: bool = False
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
            "enable_held": self.enable_held,
            "action_requested": self.action_requested,
            "note": self.note,
        }


class TeleopController:
    """Turns joystick snapshots into candidate actions and asks RobotInterface to validate them.

    The controller never writes hardware directly.  It keeps a preview candidate target
    initialized from measured state; actions rejected by the safety layer are recorded and
    returned, never dispatched.  Dispatches require the deadman to be held and a changed
    motion/gripper target.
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
        self._prev_step_change = 0
        self._initialized = False
        self._last_requested_action: Optional[Action] = None

    def initialize_from_state(self, state: RobotState) -> None:
        self.preview_joints_deg = list(state.joints_deg)
        self.preview_gripper = (
            float(state.gripper_value)
            if state.gripper_value is not None
            else float(self.cfg.gripper_open_value)
        )
        self._initialized = True
        self._last_requested_action = None

    def _apply_preview_clamp(self, joints: list[float]) -> list[float]:
        lo, hi = self.cfg.preview_joint_min_deg, self.cfg.preview_joint_max_deg
        if lo is None or hi is None:
            return joints
        return [max(float(lo[i]), min(float(hi[i]), float(joints[i]))) for i in range(JOINT_DIM)]

    def _reset_preview_to_state(self, state: RobotState) -> None:
        self.preview_joints_deg = list(state.joints_deg)
        if state.gripper_value is not None:
            self.preview_gripper = float(state.gripper_value)
        self._last_requested_action = None

    def reset_preview(self, state: RobotState) -> None:
        if not self._initialized:
            self.initialize_from_state(state)
            return
        self._reset_preview_to_state(state)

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

        # Edge-detect step-size changes so holding the button changes the step once, not every tick.
        step_now = int(intent.step_change)
        step_delta = 0
        if step_now > 0 and self._prev_step_change <= 0:
            step_delta = 1
        elif step_now < 0 and self._prev_step_change >= 0:
            step_delta = -1
        self._prev_step_change = step_now
        self.step_deg = max(
            float(self.cfg.step_min_deg),
            min(float(self.cfg.step_max_deg), self.step_deg + step_delta),
        )

        enable = bool(intent.enable and snapshot.connected)
        if (not enable) or intent.reset_target:
            # Deadman released / SELECT reset: preview snaps to measured state; no motion.
            self._reset_preview_to_state(state)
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
            "enable_held": enable,
            "axes": {str(k): int(v) for k, v in sorted(snapshot.axes.items())},
            "buttons": {str(k): int(v) for k, v in sorted(snapshot.buttons.items())},
        }
        has_motion_request = bool(
            any(intent.joint_dirs) or intent.gripper_delta or intent.gripper_set is not None
        )
        action_requested = False
        preview_note = ""
        if not enable:
            result = self.robot.preview_action(
                candidate,
                state_hint=state,
                extra_violations=["deadman_released"],
            )
        elif intent.reset_target:
            result = self.robot.preview_action(candidate, state_hint=state)
            preview_note = "reset_target_preview_only"
        elif not has_motion_request:
            result = self.robot.preview_action(candidate, state_hint=state)
        elif self._last_requested_action is not None and candidate == self._last_requested_action:
            result = self.robot.preview_action(candidate, state_hint=state)
            preview_note = "duplicate_target_suppressed"
        else:
            action_requested = True
            result = self.robot.request_action(candidate, source=source, state_hint=state, raw_input=raw_input)
            self._last_requested_action = result.action

        if not result.accepted:
            note = "; ".join(result.violations)
        elif preview_note:
            note = preview_note
        elif result.dispatched:
            note = "dispatched"
        elif result.dry_run:
            note = "dry_run_validated"
        else:
            note = "preview_validated"
        return TeleopTick(
            t_mono_ns=now_m,
            t_wall_ns=now_w,
            snapshot=snapshot,
            intent=intent,
            candidate=candidate,
            result=result,
            step_deg=self.step_deg,
            enable_held=enable,
            action_requested=action_requested,
            note=note,
        )
