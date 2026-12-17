"""Real Jetson-side pymycobot control backend + offline transport mock.

The real write path is opt-in and gated by configuration/safety checks:

* ``PymycobotTransport`` is the only real serial transport.  It acquires the single-instance
  lock **before** opening ``pymycobot.mycobot.MyCobot``, exposes only getters, absolute
  ``send_angles``, quantized ``set_gripper_value`` and the official ``MyCobot.stop()``
  (ProtocolCode.STOP) method.  It never calls vendor startup/initialization helpers, never
  clears error codes, never changes modes/limits/calibration and has no auto-home path.
* ``PymycobotControlBackend`` validates state reads, detects error/status fields, applies
  actions as absolute joint targets followed by a gripper command, records a complete
  dispatch/stop trace, and checks the verified safety profile joint bounds against the
  firmware's read-only limit getters before enabling writes.
* ``FakePymycobotTransport`` is an offline in-memory transport for tests; it records every
  send/stop call with timestamps and supports injected failures so partial dispatch, stop,
  disconnect and error-state paths can be tested without touching serial devices.

Real writes remain disabled by default in ``configs/real_robot/jetcobot.yaml``; enabling them
requires a complete local verified safety profile plus an explicit on-site motion
authorization.  See ``docs/real_robot/phase6_onsite_control_checklist.md``.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Optional

from .config import RobotConfig, SafetyProfile
from .robot import (
    RobotBackend,
    RobotError,
    RobotReadError,
    SingleInstanceLock,
    UnsafeActionError,
)
from .types import Action, JOINT_DIM, RobotState, now_ns

REAL_CONTROL_SOURCE = "pymycobot-control"


class FakePymycobotTransport:
    """Offline mock of the pymycobot transport surface used by the control backend.

    Methods mirror the real transport calls only; nothing here touches serial devices.
    """

    label = "fake_pymycobot_transport"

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
        firmware_limits_deg: tuple[tuple[float, float], ...] = (
            (-168.0, 168.0),
            (-135.0, 135.0),
            (-150.0, 150.0),
            (-145.0, 145.0),
            (-165.0, 165.0),
            (-180.0, 180.0),
        ),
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
        self.firmware_limits_deg = tuple((float(lo), float(hi)) for lo, hi in firmware_limits_deg)
        if len(self.firmware_limits_deg) != JOINT_DIM:
            raise ValueError("firmware_limits_deg must have length 6")
        self.disconnected = False
        self.closed = False
        self.fail_angles_next = False
        self.fail_gripper_next = False
        self.fail_stop_next = False
        self.auto_apply = True
        self.calls: list[dict[str, Any]] = []
        self.stop_calls: list[dict[str, Any]] = []
        self.read_calls = 0
        self.limit_calls = 0

    # -- read-only surface
    def _require_open(self) -> None:
        if self.closed:
            raise OSError("mock transport closed")
        if self.disconnected:
            raise OSError("mock transport disconnected")

    def get_angles_coords(self):
        with self._lock:
            self._require_open()
            self.read_calls += 1
            return list(self.joints_deg) + list(self.eef_pose_mm_deg)

    def get_gripper_value(self):
        with self._lock:
            self._require_open()
            return self.gripper_value

    def get_error_information(self):
        with self._lock:
            self._require_open()
            return self.error_code

    def get_joint_limits(self):
        with self._lock:
            self._require_open()
            self.limit_calls += 1
            return [list(pair) for pair in self.firmware_limits_deg]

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

    # -- write surface (mock only)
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
            if self.closed or self.disconnected:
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
            if self.closed or self.disconnected:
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

    def stop(self):
        started = time.monotonic_ns()
        with self._lock:
            call = {"method": "stop", "started_mono_ns": started}
            if self.latency_s > 0:
                time.sleep(self.latency_s)
            if self.closed or self.disconnected:
                call.update({"ok": False, "error": "disconnected", "completed_mono_ns": time.monotonic_ns()})
                self.stop_calls.append(call)
                raise OSError("mock transport disconnected")
            if self.fail_stop_next:
                self.fail_stop_next = False
                call.update({"ok": False, "error": "injected_stop_failure", "completed_mono_ns": time.monotonic_ns()})
                self.stop_calls.append(call)
                raise RobotError("injected stop failure")
            self.is_moving = False
            call.update({"ok": True, "completed_mono_ns": time.monotonic_ns()})
            self.stop_calls.append(call)
            return True

    def close(self):
        with self._lock:
            self.closed = True
        return None


class PymycobotTransport:
    """Real pymycobot transport used only by the explicitly enabled control backend.

    Safety invariants:
    * acquire the single-instance lock before opening serial;
    * no vendor initialization/motion API is invoked on open;
    * only getters, absolute ``send_angles``, integer ``set_gripper_value`` and ``stop`` are
      forwarded.  No error-clear, mode/limit/calibration, power or home/init calls exist.
    """

    label = "pymycobot_real_transport"

    def __init__(
        self,
        cfg: RobotConfig,
        *,
        mc_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.cfg = cfg
        self._lock = SingleInstanceLock(cfg.lock_path)
        self._mc: Any = None
        self._closed = False
        self._lock.acquire()
        try:
            if not os.path.exists(cfg.port):
                raise RobotReadError(f"robot serial device not found: {cfg.port}")
            factory = mc_factory
            if factory is None:
                from pymycobot.mycobot import MyCobot  # lazy import; only needed on the Jetson

                factory = MyCobot
            self._mc = factory(cfg.port, cfg.baud, timeout=cfg.timeout_s)
        except Exception:
            self._lock.release()
            self._mc = None
            raise

    def _require_mc(self) -> Any:
        if self._mc is None or self._closed:
            raise RobotReadError("pymycobot transport is closed")
        return self._mc

    # -- read-only getters (direct SDK calls)
    def get_angles_coords(self):
        return self._require_mc().get_angles_coords()

    def get_angles(self):
        return self._require_mc().get_angles()

    def get_coords(self):
        return self._require_mc().get_coords()

    def get_gripper_value(self):
        return self._require_mc().get_gripper_value()

    def get_error_information(self):
        return self._require_mc().get_error_information()

    def is_moving(self):
        return self._require_mc().is_moving()

    def is_paused(self):
        return self._require_mc().is_paused()

    def get_fresh_mode(self):
        return self._require_mc().get_fresh_mode()

    def is_power_on(self):
        return self._require_mc().is_power_on()

    def is_controller_connected(self):
        return self._require_mc().is_controller_connected()

    def get_joint_limits(self) -> list[tuple[float, float]]:
        mc = self._require_mc()
        limits: list[tuple[float, float]] = []
        for joint_id in range(1, JOINT_DIM + 1):
            lo = mc.get_joint_min_angle(joint_id)
            hi = mc.get_joint_max_angle(joint_id)
            if lo is None or hi is None:
                raise RobotReadError(
                    f"firmware joint limit query returned None for J{joint_id}: min={lo!r} max={hi!r}"
                )
            limits.append((float(lo), float(hi)))
        return limits

    # -- writes
    def send_angles(self, angles, speed):
        mc = self._require_mc()
        return mc.send_angles([float(v) for v in angles], int(speed))

    def set_gripper_value(self, gripper_value, speed):
        mc = self._require_mc()
        # pymycobot serial frames require integer payload values; backend/interface already
        # normalize targets to the device integer resolution.
        return mc.set_gripper_value(int(round(float(gripper_value))), int(speed))

    def stop(self):
        # Official pymycobot MyCobot.stop() -> ProtocolCode.STOP (0x29).  Whether/when this
        # decelerates the arm must be verified on site; physical E-stop remains primary.
        mc = self._require_mc()
        return mc.stop()

    def close(self) -> None:
        mc, self._mc = self._mc, None
        self._closed = True
        try:
            if mc is not None:
                close_fn = getattr(mc, "close", None)
                if callable(close_fn):
                    close_fn()
                else:
                    serial_port = getattr(mc, "_serial_port", None)
                    if serial_port is not None:
                        serial_port.close()
        except Exception:
            pass
        finally:
            self._lock.release()


class PymycobotControlBackend(RobotBackend):
    """Validated real pymycobot control backend with an injected transport.

    The backend is transport-agnostic so all dispatch/failure/stop logic can be exhaustively
    tested offline with ``FakePymycobotTransport`` before any on-site motion authorization.
    """

    name = "pymycobot-control"
    supports_writes = True
    # Device gripper command resolution: pymycobot expects integer 0..100 values.
    gripper_resolution = 1.0

    def __init__(
        self,
        transport: Any,
        *,
        speed: int = 30,
        gripper_speed: int = 50,
        status_cache_ttl_s: float = 1.0,
        safety_profile: Optional[SafetyProfile] = None,
    ) -> None:
        if isinstance(speed, bool) or not (1 <= int(speed) <= 100):
            raise ValueError("speed must be within 1..100")
        if isinstance(gripper_speed, bool) or not (1 <= int(gripper_speed) <= 100):
            raise ValueError("gripper_speed must be within 1..100")
        if float(status_cache_ttl_s) < 0:
            raise ValueError("status_cache_ttl_s must be >= 0")
        self.transport = transport
        self.transport_label = str(getattr(transport, "label", "pymycobot_transport"))
        self.speed = int(speed)
        self.gripper_speed = int(gripper_speed)
        self.status_cache_ttl_s = float(status_cache_ttl_s)
        self.safety_profile = safety_profile
        self.firmware_joint_limits_deg: Optional[tuple[tuple[float, float], ...]] = None
        self.last_dispatch_trace: Optional[dict[str, Any]] = None
        self.last_stop_trace: Optional[dict[str, Any]] = None
        self._status_lock = threading.RLock()
        self._status_cache: dict[str, Any] = {}
        self._status_cache_mono_ns = 0
        self._last_status_errors: dict[str, str] = {}
        if safety_profile is not None:
            self._validate_profile_against_firmware(safety_profile)

    def _validate_profile_against_firmware(self, profile: SafetyProfile) -> None:
        if not profile.verified:
            raise UnsafeActionError("real control backend requires a verified safety profile")
        get_limits = getattr(self.transport, "get_joint_limits", None)
        if not callable(get_limits):
            raise RobotError("pymycobot control transport does not expose firmware joint limit getters")
        try:
            raw_limits = get_limits()
        except Exception as exc:
            raise RobotError(
                f"failed to read firmware joint limits via read-only getters: {type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(raw_limits, (list, tuple)) or len(raw_limits) != JOINT_DIM:
            raise RobotError(f"invalid firmware joint limits: {raw_limits!r}")
        limits: list[tuple[float, float]] = []
        for j, pair in enumerate(raw_limits):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise RobotError(f"invalid firmware joint limit J{j + 1}: {pair!r}")
            lo, hi = float(pair[0]), float(pair[1])
            if not (lo == lo and hi == hi) or lo > hi:
                raise RobotError(f"invalid firmware joint limit J{j + 1}: [{lo}, {hi}]")
            limits.append((lo, hi))
        self.firmware_joint_limits_deg = tuple(limits)
        if profile.joint_min_deg is not None and profile.joint_max_deg is not None:
            for j, ((slo, shi), (flo, fhi)) in enumerate(
                zip(zip(profile.joint_min_deg, profile.joint_max_deg), limits)
            ):
                if float(slo) < flo - 1e-6 or float(shi) > fhi + 1e-6:
                    raise UnsafeActionError(
                        f"verified safety profile J{j + 1} bounds [{slo}, {shi}] exceed firmware limits [{flo}, {fhi}]"
                    )

    def _refresh_status_cache(self) -> dict[str, Any]:
        tr = self.transport
        values: dict[str, Any] = {}
        errors: dict[str, str] = {}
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
                if not callable(fn):
                    errors[name] = "method_missing"
            except Exception as exc:
                values[name] = None
                errors[name] = f"{type(exc).__name__}: {exc}"
        with self._status_lock:
            self._status_cache = values
            self._last_status_errors = errors
            self._status_cache_mono_ns = time.monotonic_ns()
        return values

    def _get_status(self) -> dict[str, Any]:
        with self._status_lock:
            ttl_ns = int(self.status_cache_ttl_s * 1e9)
            fresh = bool(self._status_cache) and (time.monotonic_ns() - self._status_cache_mono_ns) <= ttl_ns
        if not fresh:
            return self._refresh_status_cache()
        with self._status_lock:
            return dict(self._status_cache)

    def read_state(self) -> RobotState:
        tr = self.transport
        t0 = time.perf_counter()
        try:
            qc = tr.get_angles_coords()
            if isinstance(qc, (list, tuple)) and len(qc) >= 12 and all(v is not None for v in qc[:12]):
                joints = [float(v) for v in qc[:6]]
                coords = [float(v) for v in qc[6:12]]
            else:
                get_angles = getattr(tr, "get_angles", None)
                get_coords = getattr(tr, "get_coords", None)
                if callable(get_angles) and callable(get_coords):
                    joints_raw = get_angles()
                    coords_raw = get_coords()
                    if not (isinstance(joints_raw, (list, tuple)) and len(joints_raw) == JOINT_DIM):
                        raise RobotReadError(f"get_angles() returned invalid value: {joints_raw!r}")
                    if not (isinstance(coords_raw, (list, tuple)) and len(coords_raw) == JOINT_DIM):
                        raise RobotReadError(f"get_coords() returned invalid value: {coords_raw!r}")
                    joints = [float(v) for v in joints_raw]
                    coords = [float(v) for v in coords_raw]
                else:
                    raise RobotReadError(f"get_angles_coords returned invalid value: {qc!r}")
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
                source=REAL_CONTROL_SOURCE,
                read_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        except RobotReadError:
            raise
        except Exception as exc:
            raise RobotReadError(f"pymycobot control read failed: {type(exc).__name__}: {exc}") from exc
        problems = state.finite_violations()
        if problems:
            raise RobotReadError("invalid robot state: " + "; ".join(problems))
        return state

    def apply_action(self, action: Action) -> Action:
        problems = action.finite_violations()
        if problems:
            raise RobotError("invalid action: " + "; ".join(problems))
        # Normalize gripper target to integer device units before any dispatch.  RobotInterface
        # also normalizes this before validation so requested/dispatched records match exactly.
        sent_gripper = float(int(round(float(action.gripper_target))))
        if self.safety_profile is not None:
            if not (float(self.safety_profile.gripper_min) - 1e-9 <= sent_gripper <= float(self.safety_profile.gripper_max) + 1e-9):
                raise UnsafeActionError(
                    f"quantized gripper target {sent_gripper} outside verified profile bounds "
                    f"[{self.safety_profile.gripper_min}, {self.safety_profile.gripper_max}]"
                )
        tr = self.transport
        normalized_action = Action(action.joint_targets_deg, sent_gripper)
        trace: dict[str, Any] = {
            "transport": self.transport_label,
            "transport_type": type(self.transport).__name__,
            "requested_action": action.as_dict(),
            "dispatched_action": normalized_action.as_dict(),
            "speed": self.speed,
            "gripper_speed": self.gripper_speed,
            "calls": [],
            "partial_dispatch": False,
            "angles_command_completed": False,
            "gripper_command_completed": False,
            "requested_gripper_value": float(action.gripper_target),
            "gripper_value_sent": sent_gripper,
            "gripper_quantized": abs(sent_gripper - float(action.gripper_target)) > 1e-9,
        }
        self.last_dispatch_trace = trace
        # Call 1: absolute joint targets (degrees), then call 2: integer gripper value (0..100).
        call1: dict[str, Any] = {
            "method": "send_angles",
            "angles_deg": list(normalized_action.joint_targets_deg),
            "speed": self.speed,
            "started_mono_ns": time.monotonic_ns(),
        }
        trace["send_started_mono_ns"] = call1["started_mono_ns"]
        try:
            tr.send_angles(list(normalized_action.joint_targets_deg), self.speed)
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
            "gripper_value": sent_gripper,
            "speed": self.gripper_speed,
            "started_mono_ns": time.monotonic_ns(),
        }
        try:
            tr.set_gripper_value(sent_gripper, self.gripper_speed)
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
        return normalized_action

    def safe_stop(self, reason: str) -> None:
        # Official pymycobot MyCobot.stop() -> ProtocolCode.STOP (0x29).  This is the only
        # software stop call this backend issues; it is NOT a substitute for the independent
        # physical E-stop and its deceleration/timing behavior must be verified on site.
        trace: dict[str, Any] = {
            "transport": self.transport_label,
            "transport_type": type(self.transport).__name__,
            "method": "stop",
            "stop_requested_reason": str(reason),
            "stop_called": False,
            "started_mono_ns": time.monotonic_ns(),
            "completed_mono_ns": None,
            "error": None,
            "note": "MyCobot.stop() ProtocolCode.STOP; physical E-stop remains primary; verify on site",
        }
        self.last_stop_trace = trace
        stop_fn = getattr(self.transport, "stop", None)
        if not callable(stop_fn):
            trace["error"] = "transport_stop_method_missing"
            trace["completed_mono_ns"] = time.monotonic_ns()
            raise RobotError("pymycobot control transport has no stop() method")
        try:
            stop_fn()
        except Exception as exc:
            trace["error"] = f"{type(exc).__name__}: {exc}"
            trace["completed_mono_ns"] = time.monotonic_ns()
            raise RobotError(f"safe_stop transport.stop failed: {type(exc).__name__}: {exc}") from exc
        trace["stop_called"] = True
        trace["completed_mono_ns"] = time.monotonic_ns()

    def close(self) -> None:
        close = getattr(self.transport, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


# Backwards-compatible import name from the phase-3 offline design review.
PlannedPymycobotControlBackend = PymycobotControlBackend
