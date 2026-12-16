"""Planned real control backend (offline transport design) + in-memory transport mock.

This module prepares the *future* Jetson-side write path without enabling real hardware
writes in this phase:

* ``PlannedPymycobotControlBackend`` accepts an injected transport object; it never creates
  a ``pymycobot.MyCobot`` instance and is NOT wired into ``load_config`` or
  ``RobotInterface.from_config``.  Real hardware writes remain disabled and an unverified
  safety profile still rejects every action at ``SafetyValidator``.
* ``FakePymycobotTransport`` is an offline in-memory transport used only by tests/offline
  review.  It records every send call with timestamps and supports injected failures so
  multi-command (angles then gripper) dispatch and partial-dispatch traces can be tested.

See ``docs/real_robot/control_backend_design_review.md`` for the design review, failure
modes, and the on-site gates required before any real transport may be authorized.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional

from .robot import HardwareWriteDisabled, RobotBackend, RobotError, RobotReadError
from .types import Action, JOINT_DIM, RobotState, now_ns


class FakePymycobotTransport:
    """Offline mock of the pymycobot transport surface used by the planned backend.

    Methods mirror the planned calls only; nothing here touches serial devices.
    """

    def __init__(
        self,
        *,
        joints_deg: tuple[float, ...] = (0.96, 12.21, -104.5, -13.88, 18.1, 40.86),
        eef_pose_mm_deg: tuple[float, ...] = (130.7, -47.3, 170.5, 156.02, 2.49, -133.02),
        gripper_value: float = 98.0,
        error_code: int = 0,
        power_on: int = 1,
        controller_connected: int = 1,
        fresh_mode: int = 1,
        is_moving: bool = False,
        is_paused: bool = False,
        latency_s: float = 0.0,
    ) -> None:
        self._lock = threading.RLock()
        self.joints_deg = tuple(float(v) for v in joints_deg)
        if len(self.joints_deg) != JOINT_DIM:
            raise ValueError("joints_deg must have length 6")
        self.eef_pose_mm_deg = tuple(float(v) for v in eef_pose_mm_deg)
        self.gripper_value = float(gripper_value)
        self.error_code = int(error_code)
        self.power_on = int(power_on)
        self.controller_connected = int(controller_connected)
        self.fresh_mode = int(fresh_mode)
        self.is_moving = bool(is_moving)
        self.is_paused = bool(is_paused)
        self.latency_s = float(latency_s)
        self.disconnected = False
        self.fail_angles_next = False
        self.fail_gripper_next = False
        self.auto_apply = True
        self.calls: list[dict[str, Any]] = []
        self.stop_calls: list[dict[str, Any]] = []
        self.read_calls = 0

    # -- read-only surface
    def get_angles_coords(self):
        with self._lock:
            if self.disconnected:
                raise OSError("mock transport disconnected")
            self.read_calls += 1
            return list(self.joints_deg) + list(self.eef_pose_mm_deg)

    def get_gripper_value(self):
        with self._lock:
            if self.disconnected:
                raise OSError("mock transport disconnected")
            return self.gripper_value

    def get_error_information(self):
        with self._lock:
            if self.disconnected:
                raise OSError("mock transport disconnected")
            return self.error_code

    def is_moving(self):
        return int(self.is_moving)

    def is_paused(self):
        return int(self.is_paused)

    def get_fresh_mode(self):
        return self.fresh_mode

    def is_power_on(self):
        return self.power_on

    def is_controller_connected(self):
        return self.controller_connected

    # -- planned write surface (mock only)
    def send_angles(self, angles, speed):
        started = time.monotonic_ns()
        with self._lock:
            call = {
                "method": "send_angles",
                "angles_deg": [float(v) for v in angles],
                "speed": int(speed),
                "started_mono_ns": started,
            }
            if self.latency_s > 0:
                time.sleep(self.latency_s)
            if self.disconnected:
                call.update({"ok": False, "error": "disconnected", "completed_mono_ns": time.monotonic_ns()})
                self.calls.append(call)
                raise OSError("mock transport disconnected")
            if self.fail_angles_next:
                self.fail_angles_next = False
                call.update({"ok": False, "error": "injected_send_angles_failure", "completed_mono_ns": time.monotonic_ns()})
                self.calls.append(call)
                raise RobotError("injected send_angles failure")
            call.update({"ok": True, "completed_mono_ns": time.monotonic_ns()})
            self.calls.append(call)
            if self.auto_apply:
                self.joints_deg = tuple(float(v) for v in angles)
            return True

    def set_gripper_value(self, gripper_value, speed):
        started = time.monotonic_ns()
        with self._lock:
            call = {
                "method": "set_gripper_value",
                "gripper_value": float(gripper_value),
                "speed": int(speed),
                "started_mono_ns": started,
            }
            if self.latency_s > 0:
                time.sleep(self.latency_s)
            if self.disconnected:
                call.update({"ok": False, "error": "disconnected", "completed_mono_ns": time.monotonic_ns()})
                self.calls.append(call)
                raise OSError("mock transport disconnected")
            if self.fail_gripper_next:
                self.fail_gripper_next = False
                call.update({"ok": False, "error": "injected_set_gripper_failure", "completed_mono_ns": time.monotonic_ns()})
                self.calls.append(call)
                raise RobotError("injected set_gripper_value failure")
            call.update({"ok": True, "completed_mono_ns": time.monotonic_ns()})
            self.calls.append(call)
            if self.auto_apply:
                self.gripper_value = float(gripper_value)
            return True

    def close(self):
        return None


class PlannedPymycobotControlBackend(RobotBackend):
    """Offline/planned real control backend with an injected pymycobot-like transport."""

    name = "pymycobot-planned-offline"
    supports_writes = True

    def __init__(
        self,
        transport: Any,
        *,
        speed: int = 30,
        gripper_speed: int = 50,
        status_cache_ttl_s: float = 1.0,
    ) -> None:
        if not (1 <= int(speed) <= 100) or not (1 <= int(gripper_speed) <= 100):
            raise ValueError("speed and gripper_speed must be within 1..100")
        self.transport = transport
        self.speed = int(speed)
        self.gripper_speed = int(gripper_speed)
        self.status_cache_ttl_s = float(status_cache_ttl_s)
        self.last_dispatch_trace: Optional[dict[str, Any]] = None
        self._status_cache: dict[str, Any] = {}
        self._status_cache_mono_ns = 0

    def _refresh_status_cache(self) -> dict[str, Any]:
        tr = self.transport
        values: dict[str, Any] = {}
        for name, fn_name in (
            ("is_moving", "is_moving"),
            ("is_paused", "is_paused"),
            ("fresh_mode", "get_fresh_mode"),
            ("power_on", "is_power_on"),
            ("controller_connected", "is_controller_connected"),
        ):
            try:
                fn = getattr(tr, fn_name, None)
                values[name] = fn() if callable(fn) else None
            except Exception:
                values[name] = None
        self._status_cache = values
        self._status_cache_mono_ns = time.monotonic_ns()
        return values

    def _get_status(self) -> dict[str, Any]:
        if (not self._status_cache) or (time.monotonic_ns() - self._status_cache_mono_ns) > int(self.status_cache_ttl_s * 1e9):
            return self._refresh_status_cache()
        return dict(self._status_cache)

    def read_state(self) -> RobotState:
        tr = self.transport
        try:
            qc = tr.get_angles_coords()
            if not (isinstance(qc, (list, tuple)) and len(qc) >= 12 and all(v is not None for v in qc[:12])):
                raise RobotReadError(f"get_angles_coords returned invalid value: {qc!r}")
            joints = [float(v) for v in qc[:6]]
            coords = [float(v) for v in qc[6:12]]
            gripper_raw = tr.get_gripper_value()
            if gripper_raw is None:
                raise RobotReadError("get_gripper_value returned None")
            error_raw = tr.get_error_information()
            if error_raw is None:
                raise RobotReadError("get_error_information returned None")
            error_code = int(error_raw[0]) if isinstance(error_raw, (list, tuple)) else int(error_raw)
            status = self._get_status()
            t_mono, t_wall = now_ns()
            state = RobotState(
                t_mono_ns=t_mono,
                t_wall_ns=t_wall,
                joints_deg=tuple(joints),
                gripper_value=float(gripper_raw),
                eef_pose_mm_deg=tuple(coords),
                error_code=error_code,
                is_moving=None if status.get("is_moving") is None else bool(status.get("is_moving")),
                is_paused=None if status.get("is_paused") is None else bool(status.get("is_paused")),
                fresh_mode=status.get("fresh_mode"),
                power_on=status.get("power_on"),
                controller_connected=status.get("controller_connected"),
                source="pymycobot-planned-offline-transport",
            )
        except RobotReadError:
            raise
        except Exception as exc:
            raise RobotReadError(f"planned control transport read failed: {type(exc).__name__}: {exc}") from exc
        problems = state.finite_violations()
        if problems:
            raise RobotReadError("invalid robot state: " + "; ".join(problems))
        return state

    def apply_action(self, action: Action) -> Action:
        problems = action.finite_violations()
        if problems:
            raise RobotError("invalid action: " + "; ".join(problems))
        tr = self.transport
        trace: dict[str, Any] = {
            "transport": "planned_pymycobot_offline_transport",
            "speed": self.speed,
            "gripper_speed": self.gripper_speed,
            "calls": [],
            "partial_dispatch": False,
            "angles_command_completed": False,
            "gripper_command_completed": False,
        }
        self.last_dispatch_trace = trace
        # Call 1: absolute joint targets (degrees), then call 2: gripper value (0..100).
        call1: dict[str, Any] = {
            "method": "send_angles",
            "angles_deg": list(action.joint_targets_deg),
            "speed": self.speed,
            "started_mono_ns": time.monotonic_ns(),
        }
        trace["send_started_mono_ns"] = call1["started_mono_ns"]
        try:
            tr.send_angles(list(action.joint_targets_deg), self.speed)
        except Exception as exc:
            call1.update({"ok": False, "error": f"{type(exc).__name__}: {exc}", "completed_mono_ns": time.monotonic_ns()})
            trace["calls"].append(call1)
            trace["send_completed_mono_ns"] = call1["completed_mono_ns"]
            trace["error"] = call1["error"]
            raise RobotError(f"send_angles failed: {type(exc).__name__}: {exc}") from exc
        call1.update({"ok": True, "completed_mono_ns": time.monotonic_ns()})
        trace["calls"].append(call1)
        trace["angles_command_completed"] = True
        call2: dict[str, Any] = {
            "method": "set_gripper_value",
            "gripper_value": float(action.gripper_target),
            "speed": self.gripper_speed,
            "started_mono_ns": time.monotonic_ns(),
        }
        try:
            tr.set_gripper_value(float(action.gripper_target), self.gripper_speed)
        except Exception as exc:
            call2.update({"ok": False, "error": f"{type(exc).__name__}: {exc}", "completed_mono_ns": time.monotonic_ns()})
            trace["calls"].append(call2)
            trace["send_completed_mono_ns"] = call2["completed_mono_ns"]
            trace["partial_dispatch"] = True
            trace["error"] = call2["error"]
            raise RobotError(
                f"set_gripper_value failed after send_angles succeeded (partial dispatch): {type(exc).__name__}: {exc}"
            ) from exc
        call2.update({"ok": True, "completed_mono_ns": time.monotonic_ns()})
        trace["calls"].append(call2)
        trace["gripper_command_completed"] = True
        trace["send_completed_mono_ns"] = call2["completed_mono_ns"]
        return action

    def safe_stop(self, reason: str) -> None:
        # A real software stop path (stop/pause/release_all_servos/...) has not been
        # validated on site and must not be guessed here; physical E-stop is mandatory.
        self.last_dispatch_trace = {
            "transport": "planned_pymycobot_offline_transport",
            "stop_requested_reason": str(reason),
            "stop_called": False,
            "error": "software_stop_disabled_pending_onsite_approval",
        }
        raise HardwareWriteDisabled(
            "planned control backend software stop path is disabled pending on-site stop-behavior validation"
        )

    def close(self) -> None:
        close = getattr(self.transport, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
