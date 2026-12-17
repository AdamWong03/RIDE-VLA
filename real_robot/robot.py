"""RobotInterface, safety validation, serial lock, and mock/read-only/control backends.

Design constraints:

* The default real-hardware path remains read-only/dry-run: ``PymycobotReadOnlyBackend``
  implements getters only and an unverified safety profile rejects every action.
* Real pymycobot writes are possible only when a local on-site configuration explicitly sets
  ``safety.verified: true`` with a complete, audited profile and ``robot.allow_hardware_writes:
  true``; ``RobotInterface.from_config`` then wires ``PymycobotControlBackend`` with the
  single-instance serial transport and firmware joint-bound check.  This is a code gate, not
  an authorization to move: every real motion test still requires explicit on-site consent.
* Mock writes remain a separate test/dry-run path (``MockRobotBackend``); mock state is never
  used by the real backend.
* Safety limits are an explicit, separate ``SafetyProfile``.  No SDK nominal limits are used
  implicitly; an unverified/incomplete profile rejects every action.
"""

from __future__ import annotations

import errno
import os
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .config import AppConfig, RobotConfig, SafetyProfile, validate_real_safety_profile
from .types import Action, CommandResult, JOINT_DIM, RobotState, now_ns


class RobotError(RuntimeError):
    pass


class RobotReadError(RobotError):
    pass


class HardwareWriteDisabled(RobotError):
    pass


class SerialLockError(RobotError):
    pass


class UnsafeActionError(RobotError):
    pass


class SingleInstanceLock:
    """Advisory exclusive file lock preventing two processes from opening the robot serial port."""

    def __init__(self, path: str, timeout_s: float = 0.0) -> None:
        self.path = Path(path)
        self.timeout_s = float(timeout_s)
        self._fd: Optional[int] = None

    def acquire(self) -> None:
        if self._fd is not None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o644)
        except OSError as exc:
            raise SerialLockError(f"cannot open serial lock file {self.path}: {exc}") from exc
        try:
            import fcntl  # POSIX only; Jetson/Linux target

            deadline = time.monotonic() + self.timeout_s
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN):
                        raise
                    if time.monotonic() >= deadline:
                        raise SerialLockError(
                            f"serial lock {self.path} is held by another process; refusing to open robot port"
                        ) from exc
                    time.sleep(0.05)
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            info = f"pid={os.getpid()} host={socket.gethostname()} mono_ns={time.monotonic_ns()}\n".encode()
            os.write(fd, info)
            os.fsync(fd)
            self._fd = fd
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            import fcntl

            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "SingleInstanceLock":
        self.acquire()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()

    def __del__(self) -> None:
        self.release()


@dataclass
class SafetyCheckResult:
    ok: bool
    violations: list[str]

    def __bool__(self) -> bool:
        return self.ok


class SafetyValidator:
    """Pure action/state validator driven only by an explicit SafetyProfile."""

    def __init__(self, profile: SafetyProfile) -> None:
        self.profile = profile

    def validate(
        self,
        action: Action,
        state: RobotState,
        *,
        now_mono_ns: int,
        last_request_mono_ns: Optional[int] = None,
        last_accepted_target_deg: Optional[tuple[float, ...]] = None,
    ) -> SafetyCheckResult:
        p = self.profile
        v: list[str] = []

        if not p.verified:
            v.append(f"safety_profile_unverified:{p.profile_id}")

        v.extend(f"action_invalid:{m}" for m in action.finite_violations())
        v.extend(f"state_invalid:{m}" for m in state.finite_violations())

        if state.error_code is None:
            v.append("robot_error_code_missing")
        elif state.error_code not in p.allowed_error_codes:
            v.append(f"robot_error_code_nonzero:{state.error_code}")

        if p.require_power_on and state.power_on != 1:
            v.append(f"robot_not_powered_on:{state.power_on!r}")
        if p.require_controller_connected and state.controller_connected != 1:
            v.append(f"robot_controller_not_connected:{state.controller_connected!r}")
        if state.is_paused:
            v.append("robot_is_paused")

        age_s = state.age_ns(now_mono_ns) / 1e9
        if age_s > p.max_state_age_s:
            v.append(f"state_stale:{age_s:.3f}s>{p.max_state_age_s:.3f}s")

        if p.verified:
            if p.joint_min_deg is None or p.joint_max_deg is None:
                v.append("missing_safety_joint_limits")
            if p.max_joint_step_deg is None:
                v.append("missing_safety_max_joint_step")
            if p.max_gripper_step is None:
                v.append("missing_safety_max_gripper_step")

        if p.joint_min_deg is not None and p.joint_max_deg is not None:
            for j, (target, lo, hi) in enumerate(zip(action.joint_targets_deg, p.joint_min_deg, p.joint_max_deg)):
                if target < lo - 1e-9 or target > hi + 1e-9:
                    v.append(f"joint_limit:J{j + 1}:{target:.3f}not_in[{lo:.3f},{hi:.3f}]")

        if action.gripper_target < p.gripper_min - 1e-9 or action.gripper_target > p.gripper_max + 1e-9:
            v.append(
                f"gripper_limit:{action.gripper_target:.3f}not_in[{p.gripper_min:.3f},{p.gripper_max:.3f}]"
            )

        if p.max_joint_step_deg is not None:
            ref = last_accepted_target_deg if last_accepted_target_deg is not None else state.joints_deg
            for j, (target, base) in enumerate(zip(action.joint_targets_deg, ref)):
                delta = abs(target - base)
                if delta > p.max_joint_step_deg + 1e-9:
                    v.append(f"joint_step_exceeds:J{j + 1}:{delta:.3f}>{p.max_joint_step_deg:.3f}")

        if p.max_gripper_step is not None and state.gripper_value is not None:
            gdelta = abs(action.gripper_target - state.gripper_value)
            if gdelta > p.max_gripper_step + 1e-9:
                v.append(f"gripper_step_exceeds:{gdelta:.3f}>{p.max_gripper_step:.3f}")

        if p.workspace_min_mm is not None and p.workspace_max_mm is not None:
            if state.eef_pose_mm_deg is None:
                v.append("missing_eef_pose_for_workspace_check")
            else:
                for i, (val, lo, hi) in enumerate(
                    zip(state.eef_pose_mm_deg[:3], p.workspace_min_mm, p.workspace_max_mm)
                ):
                    if val < lo - 1e-9 or val > hi + 1e-9:
                        axis = "xyz"[i]
                        v.append(f"workspace_limit:{axis}={val:.2f}not_in[{lo:.2f},{hi:.2f}]")
                if p.workspace_orientation_min_deg is not None and p.workspace_orientation_max_deg is not None:
                    for i, (val, lo, hi) in enumerate(
                        zip(state.eef_pose_mm_deg[3:6], p.workspace_orientation_min_deg, p.workspace_orientation_max_deg)
                    ):
                        if val < lo - 1e-9 or val > hi + 1e-9:
                            axis = ("rx", "ry", "rz")[i]
                            v.append(f"orientation_limit:{axis}={val:.2f}not_in[{lo:.2f},{hi:.2f}]")

        if p.max_command_rate_hz and p.max_command_rate_hz > 0 and last_request_mono_ns is not None:
            min_interval_s = max(0.0, 1.0 / p.max_command_rate_hz - 0.015)
            dt_s = (now_mono_ns - last_request_mono_ns) / 1e9
            if dt_s < min_interval_s:
                v.append(f"command_rate_exceeded:dt={dt_s:.3f}s<{min_interval_s:.3f}s")

        return SafetyCheckResult(ok=not v, violations=v)


class RobotBackend:
    """Common backend interface."""

    name = "abstract"
    supports_writes = False

    def read_state(self) -> RobotState:
        raise NotImplementedError

    def apply_action(self, action: Action) -> Action:
        raise HardwareWriteDisabled(f"backend {self.name!r} is read-only")

    def safe_stop(self, reason: str) -> None:
        return None

    def close(self) -> None:
        return None


class MockRobotBackend(RobotBackend):
    """Deterministic simulated robot used for tests and mock dry-run UI."""

    name = "mock"
    supports_writes = True

    def __init__(
        self,
        *,
        initial_joints_deg: tuple[float, ...] = (0.0, 10.0, -30.0, 20.0, 0.0, -20.0),
        gripper_value: float = 80.0,
        eef_pose_mm_deg: tuple[float, ...] = (150.0, -40.0, 180.0, 150.0, 0.0, -130.0),
        error_code: int = 0,
        power_on: int = 1,
        controller_connected: int = 1,
        fresh_mode: int = 1,
        is_moving: bool = False,
        is_paused: bool = False,
        disconnected: bool = False,
        inject_nan_state: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self._joints = tuple(float(v) for v in initial_joints_deg)
        if len(self._joints) != JOINT_DIM:
            raise ValueError("initial_joints_deg must have length 6")
        self._gripper = float(gripper_value)
        self._eef_pose = tuple(float(v) for v in eef_pose_mm_deg)
        self.error_code = int(error_code)
        self.power_on = int(power_on)
        self.controller_connected = int(controller_connected)
        self.fresh_mode = int(fresh_mode)
        self.is_moving = bool(is_moving)
        self.is_paused = bool(is_paused)
        self.disconnected = bool(disconnected)
        self.inject_nan_state = bool(inject_nan_state)
        self.write_calls: list[Action] = []
        self.stop_calls: list[str] = []
        self.auto_apply = True
        self.fail_next_write = False
        self.read_count = 0
        self.read_latency_ms = 0.5

    def read_state(self) -> RobotState:
        with self._lock:
            if self.disconnected:
                raise RobotReadError("mock robot disconnected")
            self.read_count += 1
            t_mono, t_wall = now_ns()
            joints = self._joints
            if self.inject_nan_state:
                joints = (float("nan"),) + joints[1:]
            return RobotState(
                t_mono_ns=t_mono,
                t_wall_ns=t_wall,
                joints_deg=joints,
                gripper_value=self._gripper,
                eef_pose_mm_deg=self._eef_pose,
                error_code=self.error_code,
                is_moving=self.is_moving,
                is_paused=self.is_paused,
                fresh_mode=self.fresh_mode,
                power_on=self.power_on,
                controller_connected=self.controller_connected,
                source="mock",
                read_latency_ms=self.read_latency_ms,
            )

    def apply_action(self, action: Action) -> Action:
        with self._lock:
            if self.disconnected:
                raise RobotReadError("mock robot disconnected during write")
            if self.fail_next_write:
                self.fail_next_write = False
                raise RobotError("mock write failure injected")
            self.write_calls.append(action)
            if self.auto_apply:
                self._joints = tuple(action.joint_targets_deg)
                self._gripper = float(action.gripper_target)
            return action

    def safe_stop(self, reason: str) -> None:
        with self._lock:
            self.stop_calls.append(reason)
            self.is_paused = True

    def close(self) -> None:
        return None


class PymycobotReadOnlyBackend(RobotBackend):
    """Read-only pymycobot backend for the JetCobot serial port.

    Only getters are called.  Any attempt to apply an action raises HardwareWriteDisabled.
    """

    name = "pymycobot-readonly"
    supports_writes = False

    def __init__(self, cfg: RobotConfig) -> None:
        self.cfg = cfg
        self._lock = SingleInstanceLock(cfg.lock_path)
        self._lock.acquire()
        self._mc = None
        self._status_cache: dict[str, Any] = {}
        self._status_cache_mono_ns: int = 0
        self._status_cache_lock = threading.Lock()
        try:
            if not os.path.exists(cfg.port):
                raise RobotReadError(f"robot serial device not found: {cfg.port}")
            from pymycobot.mycobot import MyCobot  # lazy import; only needed on the Jetson

            self._mc = MyCobot(cfg.port, cfg.baud, timeout=cfg.timeout_s)
        except Exception:
            self._lock.release()
            raise

    def _refresh_status_cache(self) -> None:
        mc = self._mc
        assert mc is not None
        values: dict[str, Any] = {}
        for name, fn in (
            ("is_moving", mc.is_moving),
            ("is_paused", mc.is_paused),
            ("fresh_mode", mc.get_fresh_mode),
            ("power_on", mc.is_power_on),
            ("controller_connected", mc.is_controller_connected),
        ):
            try:
                values[name] = fn()
            except Exception:
                values[name] = None
        with self._status_cache_lock:
            self._status_cache = values
            self._status_cache_mono_ns = time.monotonic_ns()

    def _get_status(self) -> dict[str, Any]:
        ttl_ns = int(self.cfg.status_cache_ttl_s * 1e9)
        with self._status_cache_lock:
            fresh = self._status_cache and (time.monotonic_ns() - self._status_cache_mono_ns) <= ttl_ns
        if not fresh:
            self._refresh_status_cache()
        with self._status_cache_lock:
            return dict(self._status_cache)

    def read_state(self) -> RobotState:
        mc = self._mc
        if mc is None:
            raise RobotReadError("robot backend is closed")
        t0 = time.perf_counter()
        try:
            qc = mc.get_angles_coords()
            if isinstance(qc, (list, tuple)) and len(qc) >= 12 and all(v is not None for v in qc[:12]):
                joints = [float(v) for v in qc[:6]]
                coords = [float(v) for v in qc[6:12]]
            else:
                joints_raw = mc.get_angles()
                coords_raw = mc.get_coords()
                if not (isinstance(joints_raw, (list, tuple)) and len(joints_raw) == JOINT_DIM):
                    raise RobotReadError(f"get_angles() returned invalid value: {joints_raw!r}")
                if not (isinstance(coords_raw, (list, tuple)) and len(coords_raw) == JOINT_DIM):
                    raise RobotReadError(f"get_coords() returned invalid value: {coords_raw!r}")
                joints = [float(v) for v in joints_raw]
                coords = [float(v) for v in coords_raw]

            gripper_raw = mc.get_gripper_value()
            if gripper_raw is None:
                raise RobotReadError("get_gripper_value() returned None")
            gripper = float(gripper_raw)

            err_raw = mc.get_error_information()
            if err_raw is None:
                raise RobotReadError("get_error_information() returned None")
            error_code = int(err_raw) if not isinstance(err_raw, (list, tuple)) else int(err_raw[0])

            status = self._get_status()
            t_mono, t_wall = now_ns()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            state = RobotState(
                t_mono_ns=t_mono,
                t_wall_ns=t_wall,
                joints_deg=tuple(joints),
                gripper_value=gripper,
                eef_pose_mm_deg=tuple(coords),
                error_code=error_code,
                is_moving=None if status.get("is_moving") is None else bool(status.get("is_moving")),
                is_paused=None if status.get("is_paused") is None else bool(status.get("is_paused")),
                fresh_mode=status.get("fresh_mode"),
                power_on=status.get("power_on"),
                controller_connected=status.get("controller_connected"),
                source="pymycobot-readonly",
                read_latency_ms=round(latency_ms, 3),
            )
        except RobotReadError:
            raise
        except Exception as exc:  # serial/protocol/timeout errors
            raise RobotReadError(f"pymycobot read failed: {type(exc).__name__}: {exc}") from exc
        problems = state.finite_violations()
        if problems:
            raise RobotReadError("invalid robot state: " + "; ".join(problems))
        return state

    def apply_action(self, action: Action) -> Action:
        raise HardwareWriteDisabled(
            "pymycobot backend is read-only in this phase; hardware writes are disabled"
        )

    def safe_stop(self, reason: str) -> None:
        raise HardwareWriteDisabled("safe_stop write path is disabled on real hardware in this phase")

    def close(self) -> None:
        mc, self._mc = self._mc, None
        if mc is not None:
            try:
                mc.close()
            except Exception:
                pass
        self._lock.release()


class RobotInterface:
    """High-level validated action interface shared by teleoperation and future policy execution."""

    def __init__(
        self,
        backend: RobotBackend,
        safety_profile: SafetyProfile,
        *,
        allow_write: bool = False,
        dry_run: Optional[bool] = None,
        backend_label: Optional[str] = None,
    ) -> None:
        self.backend = backend
        self.safety = SafetyValidator(safety_profile)
        self.backend_label = backend_label or backend.name
        if allow_write and not safety_profile.verified:
            raise UnsafeActionError("cannot enable writes with an unverified safety profile")
        if allow_write and not backend.supports_writes:
            raise HardwareWriteDisabled(f"backend {backend.name!r} does not support writes")
        self.allow_write = bool(allow_write)
        self.dry_run = (not self.allow_write) if dry_run is None else bool(dry_run)
        if self.allow_write and self.dry_run:
            # explicit contradictory configuration is rejected
            raise ValueError("allow_write=True requires dry_run=False")
        self._state_lock = threading.RLock()
        self._last_state: Optional[RobotState] = None
        self._last_state_error: Optional[str] = None
        self._last_accepted_target_deg: Optional[tuple[float, ...]] = None
        self._last_request_mono_ns: Optional[int] = None
        self._stopped = False
        self._request_counter = 0

    @classmethod
    def from_config(
        cls,
        cfg: AppConfig,
        *,
        mock_backend: Optional[RobotBackend] = None,
        allow_write: Optional[bool] = None,
        dry_run: Optional[bool] = None,
    ) -> "RobotInterface":
        if cfg.robot.backend == "mock":
            backend: RobotBackend = mock_backend or MockRobotBackend()
            allow = bool(cfg.robot.allow_hardware_writes) if allow_write is None else bool(allow_write)
            dr = (not allow) if dry_run is None else bool(dry_run)
            return cls(backend, cfg.safety, allow_write=allow, dry_run=dr)

        if cfg.robot.backend != "pymycobot":
            raise ValueError(f"unknown robot backend: {cfg.robot.backend!r}")

        # Real hardware gate 1: callers cannot enable writes unless the loaded local config
        # explicitly opts in.  A verified profile by itself never enables motion.
        if allow_write is True and not cfg.robot.allow_hardware_writes:
            raise HardwareWriteDisabled(
                "robot.allow_hardware_writes is false in configuration; refusing write override"
            )
        # Real hardware gate 2: a verified profile must be complete/audited, and writes require
        # the profile to be verified.  Missing limits are never filled from nominal values.
        if cfg.safety.verified:
            validate_real_safety_profile(cfg.safety)
        if cfg.robot.allow_hardware_writes and not cfg.safety.verified:
            raise UnsafeActionError("allow_hardware_writes=true requires a verified on-site safety profile")

        allow = bool(cfg.robot.allow_hardware_writes) if allow_write is None else bool(allow_write)
        if allow:
            if dry_run is True:
                raise ValueError("allow_write=True requires dry_run=False")
            # Lazy imports avoid importing the write stack in default read-only paths.
            from .control_backend import PymycobotControlBackend, PymycobotTransport

            transport = PymycobotTransport(cfg.robot)
            try:
                backend = PymycobotControlBackend(
                    transport,
                    speed=cfg.robot.speed,
                    gripper_speed=cfg.robot.gripper_speed,
                    status_cache_ttl_s=cfg.robot.status_cache_ttl_s,
                    safety_profile=cfg.safety,
                )
            except Exception:
                try:
                    transport.close()
                except Exception:
                    pass
                raise
            return cls(
                backend,
                cfg.safety,
                allow_write=True,
                dry_run=False,
                backend_label=backend.name,
            )

        # Default real-hardware path: read-only getters with dry-run/unverified safety layer.
        backend = PymycobotReadOnlyBackend(cfg.robot)
        return cls(backend, cfg.safety, allow_write=False, dry_run=True)

    def read_state(self) -> RobotState:
        t0 = time.perf_counter()
        try:
            state = self.backend.read_state()
        except Exception as exc:
            with self._state_lock:
                self._last_state_error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, RobotReadError):
                raise
            raise RobotReadError(str(exc)) from exc
        problems = state.finite_violations()
        if problems:
            msg = "invalid robot state: " + "; ".join(problems)
            with self._state_lock:
                self._last_state_error = msg
            raise RobotReadError(msg)
        with self._state_lock:
            self._last_state = state
            self._last_state_error = None
        return state

    @property
    def last_state(self) -> Optional[RobotState]:
        with self._state_lock:
            return self._last_state

    @property
    def last_state_error(self) -> Optional[str]:
        with self._state_lock:
            return self._last_state_error

    @property
    def stopped(self) -> bool:
        return self._stopped

    def reset_stop(self) -> None:
        self._stopped = False

    def _normalize_action(self, action: Action) -> Action:
        """Apply backend device resolution before validation/dispatch.

        The real pymycobot backend declares ``gripper_resolution = 1.0`` because the serial
        protocol accepts integer gripper values.  Normalizing here keeps requested/dispatched
        action records identical for the dataset validator.
        """
        resolution = getattr(self.backend, "gripper_resolution", None)
        if resolution is None:
            return action
        step = float(resolution)
        if step <= 0:
            return action
        g = round(float(action.gripper_target) / step) * step
        if abs(g) < 1e-12:
            g = 0.0
        if g == action.gripper_target:
            return action
        return Action(action.joint_targets_deg, float(g))

    def preview_action(
        self,
        action: Action,
        *,
        state_hint: Optional[RobotState] = None,
        extra_violations: Optional[list[str]] = None,
    ) -> CommandResult:
        """Validate a candidate target for preview without dispatch or rate/history update.

        Used by teleoperation when the deadman is released, no motion is requested, or the
        target is a duplicate; it never writes hardware and does not consume command-rate
        budget or change the last accepted target.
        """
        action = self._normalize_action(action)
        self._request_counter += 1
        request_id = f"preview-{self._request_counter:06d}-{uuid.uuid4().hex[:8]}"
        t_req_mono, t_req_wall = now_ns()
        extras = list(extra_violations or [])
        now_m, _ = now_ns()
        if self._stopped:
            return CommandResult(
                request_id=request_id,
                t_request_mono_ns=t_req_mono,
                t_request_wall_ns=t_req_wall,
                action=action,
                accepted=False,
                violations=["robot_stopped_latched", *extras],
                dry_run=self.dry_run,
                t_validate_mono_ns=now_m,
                note="preview_only",
            )
        state: Optional[RobotState] = None
        if state_hint is not None and state_hint.age_ns(now_m) <= int(self.safety.profile.max_state_age_s * 1e9):
            state = state_hint
        else:
            try:
                state = self.read_state()
            except Exception as exc:
                return CommandResult(
                    request_id=request_id,
                    t_request_mono_ns=t_req_mono,
                    t_request_wall_ns=t_req_wall,
                    action=action,
                    accepted=False,
                    violations=[f"state_unavailable:{type(exc).__name__}:{exc}", *extras],
                    dry_run=self.dry_run,
                    t_validate_mono_ns=now_m,
                    note="preview_only",
                )
        check = self.safety.validate(
            action,
            state,
            now_mono_ns=now_m,
            last_request_mono_ns=None,
            last_accepted_target_deg=None,
        )
        violations = list(check.violations) + extras
        return CommandResult(
            request_id=request_id,
            t_request_mono_ns=t_req_mono,
            t_request_wall_ns=t_req_wall,
            action=action,
            accepted=not violations,
            violations=violations,
            dry_run=self.dry_run,
            t_validate_mono_ns=time.monotonic_ns(),
            note="preview_only",
        )

    def _auto_stop_after_failure(self, result: CommandResult, reason: str) -> None:
        """Best-effort backend stop after a dispatch/feedback failure; never clears latch."""
        if not (self.allow_write and self.backend.supports_writes and not self.dry_run):
            return
        info: dict[str, Any] = {"reason": reason, "called": False, "error": None, "trace": None}
        try:
            self.backend.safe_stop(reason)
            info["called"] = True
        except Exception as exc:
            info["error"] = f"{type(exc).__name__}: {exc}"
        raw_trace = getattr(self.backend, "last_stop_trace", None)
        if isinstance(raw_trace, dict):
            info["trace"] = dict(raw_trace)
        if result.dispatch_trace is None:
            result.dispatch_trace = {}
        result.dispatch_trace["auto_stop"] = info

    def request_action(
        self,
        action: Action,
        *,
        source: str = "unknown",
        state_hint: Optional[RobotState] = None,
        raw_input: Optional[dict[str, Any]] = None,
    ) -> CommandResult:
        action = self._normalize_action(action)
        self._request_counter += 1
        request_id = f"req-{self._request_counter:06d}-{uuid.uuid4().hex[:8]}"
        t_req_mono, t_req_wall = now_ns()
        note = ""
        if self._stopped:
            now_m, _ = now_ns()
            return CommandResult(
                request_id=request_id,
                t_request_mono_ns=t_req_mono,
                t_request_wall_ns=t_req_wall,
                action=action,
                accepted=False,
                violations=["robot_stopped_latched"],
                dry_run=self.dry_run,
                t_validate_mono_ns=now_m,
                note=note,
            )
        now_m, _ = now_ns()
        state: Optional[RobotState] = None
        if state_hint is not None and state_hint.age_ns(now_m) <= int(self.safety.profile.max_state_age_s * 1e9):
            state = state_hint
        else:
            try:
                state = self.read_state()
            except Exception as exc:
                return CommandResult(
                    request_id=request_id,
                    t_request_mono_ns=t_req_mono,
                    t_request_wall_ns=t_req_wall,
                    action=action,
                    accepted=False,
                    violations=[f"state_unavailable:{type(exc).__name__}:{exc}"],
                    dry_run=self.dry_run,
                    t_validate_mono_ns=now_m,
                    note=note,
                )
        check = self.safety.validate(
            action,
            state,
            now_mono_ns=now_m,
            last_request_mono_ns=self._last_request_mono_ns,
            last_accepted_target_deg=self._last_accepted_target_deg,
        )
        t_val_mono = time.monotonic_ns()
        self._last_request_mono_ns = t_req_mono
        if not check.ok:
            return CommandResult(
                request_id=request_id,
                t_request_mono_ns=t_req_mono,
                t_request_wall_ns=t_req_wall,
                action=action,
                accepted=False,
                violations=check.violations,
                dry_run=self.dry_run,
                t_validate_mono_ns=t_val_mono,
                note=note,
            )

        result = CommandResult(
            request_id=request_id,
            t_request_mono_ns=t_req_mono,
            t_request_wall_ns=t_req_wall,
            action=action,
            accepted=True,
            violations=[],
            dry_run=self.dry_run,
            t_validate_mono_ns=t_val_mono,
            note=note,
        )
        if self.allow_write and self.backend.supports_writes and not self.dry_run:
            try:
                sent = self.backend.apply_action(action)
                t_disp_mono, t_disp_wall = now_ns()
                result.dispatched = True
                result.dispatched_action = sent
                result.t_dispatch_mono_ns = t_disp_mono
                result.t_dispatch_wall_ns = t_disp_wall
                trace = getattr(self.backend, "last_dispatch_trace", None)
                if isinstance(trace, dict):
                    result.dispatch_trace = dict(trace)
                    if isinstance(trace.get("send_started_mono_ns"), int):
                        result.dispatch_started_mono_ns = trace["send_started_mono_ns"]
                    if isinstance(trace.get("send_completed_mono_ns"), int):
                        result.dispatch_completed_mono_ns = trace["send_completed_mono_ns"]
                try:
                    fb = self.backend.read_state()
                    result.feedback_state = fb
                    result.feedback_t_mono_ns = fb.t_mono_ns
                    with self._state_lock:
                        self._last_state = fb
                except Exception as exc:
                    # Communication/read failure after a dispatch is abnormal: latch the stop
                    # and attempt a best-effort backend stop immediately.
                    self._stopped = True
                    result.note = (
                        f"feedback_read_failed:{type(exc).__name__}:{exc}; robot_stop_latched"
                    )
                    self._auto_stop_after_failure(result, "feedback_read_failed")
            except Exception as exc:
                trace = getattr(self.backend, "last_dispatch_trace", None)
                if isinstance(trace, dict):
                    result.dispatch_trace = dict(trace)
                    if isinstance(trace.get("send_started_mono_ns"), int):
                        result.dispatch_started_mono_ns = trace["send_started_mono_ns"]
                    if isinstance(trace.get("send_completed_mono_ns"), int):
                        result.dispatch_completed_mono_ns = trace["send_completed_mono_ns"]
                    if trace.get("partial_dispatch"):
                        # A multi-command action was only partially sent; expose it in the
                        # execution record so validators/conversion can reject this episode.
                        result.dispatched = True
                        result.dispatched_action = action
                        result.note = "partial_dispatch; see dispatch_trace"
                # Any failed/partial dispatch latches the interface until explicit inspection
                # and reset/restart; no automatic retry, error-clear or recovery is performed.
                self._stopped = True
                result.accepted = False
                result.violations = [f"dispatch_failed:{type(exc).__name__}:{exc}"]
                result.note = (result.note + "; " if result.note else "") + "robot_stop_latched"
                self._auto_stop_after_failure(result, "dispatch_failed")
                return result
        self._last_accepted_target_deg = action.joint_targets_deg
        return result

    def safe_stop(self, reason: str = "operator_or_safety_stop") -> dict[str, Any]:
        self._stopped = True
        t_mono, t_wall = now_ns()
        acted = False
        error: Optional[str] = None
        trace: Optional[dict[str, Any]] = None
        if self.allow_write and self.backend.supports_writes and not self.dry_run:
            try:
                self.backend.safe_stop(reason)
                acted = True
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            raw_trace = getattr(self.backend, "last_stop_trace", None)
            if isinstance(raw_trace, dict):
                trace = dict(raw_trace)
        return {
            "reason": reason,
            "t_mono_ns": t_mono,
            "t_wall_ns": t_wall,
            "latched": True,
            "backend_stop_called": acted,
            "backend_trace": trace,
            "dry_run": self.dry_run,
            "error": error,
        }

    def close(self) -> None:
        try:
            self.backend.close()
        except Exception:
            pass
