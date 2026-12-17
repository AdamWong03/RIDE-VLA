"""Dry-run runtime wiring RobotInterface, cameras, joystick, teleop, recorder, and UI state."""

from __future__ import annotations

import copy
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Optional

from .cameras import CameraFrame, CameraSource, CameraStream
from .config import AppConfig
from .joystick import JoystickMapper, JoystickSnapshot, JoystickSource, LinuxJoystick, MockJoystickSource
from .recorder import EpisodeWriter
from .robot import RobotBackend, RobotInterface, MockRobotBackend
from .teleop import TeleopController, TeleopTick
from .types import RobotState, now_ns, wall_ns_to_iso
from .version import __version__, repo_git_commit


class LiveHub:
    """Thread-safe JSON-serializable state displayed by the local UI."""

    def __init__(self, cfg: AppConfig) -> None:
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {
            "schema_version": "nosd-real-robot-ui/1",
            "software_version": __version__,
            "git_commit": repo_git_commit(),
            "config_version": cfg.config_version(),
            "started_mono_ns": time.monotonic_ns(),
            "started_wall_ns": time.time_ns(),
            "started_iso": wall_ns_to_iso(time.time_ns()),
            "dry_run": True,
            "write_enabled": False,
            "robot_backend": cfg.robot.backend,
            "safety_profile_id": cfg.safety.profile_id,
            "safety_verified": cfg.safety.verified,
            "robot": {"state": None, "last_error": None, "last_update_mono_ns": None, "consecutive_errors": 0},
            "cameras": {},
            "joystick": {"snapshot": None, "intent": None, "mapping": cfg.joystick.to_dict()},
            "teleop": {
                "candidate_action": None,
                "accepted": None,
                "violations": [],
                "step_deg": cfg.teleop.step_default_deg,
                "enable_held": False,
                "action_requested": False,
                "fault_latched": False,
                "fault_reason": None,
            },
            "recording": {
                "active": False,
                "episode_id": None,
                "task_id": None,
                "instruction": None,
                "state_samples": 0,
                "action_requests": 0,
                "actions_dispatched": 0,
                "actions_rejected": 0,
                "cameras": {},
                "last_episode_id": None,
                "last_episode_dir": None,
                "last_episode_status": None,
                "last_episode_success": None,
            },
            "sync": {"max_latest_frame_skew_ms": None, "camera_count": 0},
            "recent_events": [],
        }

    def update(self, section: str, **fields: Any) -> None:
        with self._lock:
            if section not in self._data or not isinstance(self._data[section], dict):
                self._data[section] = {}
            self._data[section].update(fields)

    def set_camera(self, name: str, info: dict[str, Any]) -> None:
        with self._lock:
            self._data["cameras"][name] = info
            self._recompute_sync_locked()

    def _recompute_sync_locked(self) -> None:
        latest = []
        for cam in self._data["cameras"].values():
            ts = cam.get("latest_t_mono_ns")
            if isinstance(ts, int):
                latest.append(ts)
        self._data["sync"]["camera_count"] = len(self._data["cameras"])
        self._data["sync"]["max_latest_frame_skew_ms"] = (
            round((max(latest) - min(latest)) / 1e6, 2) if len(latest) >= 2 else None
        )

    def add_event(self, event_type: str, **detail: Any) -> None:
        t_mono, t_wall = now_ns()
        rec = {"t_mono_ns": t_mono, "t_wall_ns": t_wall, "type": event_type}
        rec.update(detail)
        with self._lock:
            ev = self._data["recent_events"]
            ev.append(rec)
            del ev[:-50]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)


class DryRunRuntime:
    """Integrates read-only hardware paths in a dry-run loop with optional mock writes."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        robot: Optional[RobotInterface] = None,
        joystick_source: Optional[JoystickSource] = None,
        camera_sources: Optional[dict[str, CameraSource]] = None,
        enable_robot: bool = True,
        enable_cameras: bool = True,
        enable_teleop: bool = True,
        mock_allow_write: bool = False,
    ) -> None:
        self.cfg = cfg
        self.hub = LiveHub(cfg)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._recording_lock = threading.RLock()
        self._recorder: Optional[EpisodeWriter] = None
        self._last_writer: Optional[EpisodeWriter] = None
        self._recording_errors_event_mono: dict[str, int] = {}
        self._state_poll_hz = float(cfg.teleop.loop_hz)
        self._teleop_hz = float(cfg.teleop.loop_hz)
        self._fault_lock = threading.RLock()
        self._fault_latched = False
        self._fault_reason: Optional[str] = None
        self._last_stop_result: Optional[dict[str, Any]] = None
        self._prev_buttons: dict[str, bool] = {
            "record": False,
            "success": False,
            "failure": False,
            "abort": False,
        }
        self.teleop_task_id = "pilot_task"
        self.teleop_instruction = "pick up the object"
        # Standalone teleop/ui: gamepad START/mark/abort buttons control local recording.
        # JetsonService (distributed unified-UI sessions) disables this so Windows UI session
        # state stays authoritative and gamepad buttons cannot desync the distributed session.
        self.gamepad_recording_control = True

        if robot is not None:
            self.robot = robot
        elif cfg.robot.backend == "mock":
            self.robot = RobotInterface(
                MockRobotBackend(),
                cfg.safety,
                allow_write=bool(mock_allow_write and cfg.safety.verified),
                dry_run=not bool(mock_allow_write and cfg.safety.verified),
            )
        else:
            self.robot = RobotInterface.from_config(cfg)
        # set immutable-ish flags through a small section update
        with self.hub._lock:  # same package, explicit
            self.hub._data["dry_run"] = bool(self.robot.dry_run)
            self.hub._data["write_enabled"] = bool(self.robot.allow_write)
            self.hub._data["robot_backend"] = self.robot.backend_label

        self.enable_robot = enable_robot
        self.enable_cameras = enable_cameras
        self.enable_teleop = enable_teleop
        self.camera_streams: dict[str, CameraStream] = {}
        self.camera_start_errors: dict[str, str] = {}
        if enable_cameras:
            for cam_cfg in cfg.cameras:
                src = (camera_sources or {}).get(cam_cfg.name)
                stream = CameraStream(
                    cam_cfg,
                    source=src,
                    on_frame=self._on_camera_frame,
                    on_error=lambda msg, name=cam_cfg.name: self._on_camera_error(name, msg),
                )
                try:
                    stream.start()
                    self.camera_streams[cam_cfg.name] = stream
                    self.hub.set_camera(cam_cfg.name, self._camera_hub_dict(cam_cfg.name, stream))
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    self.camera_start_errors[cam_cfg.name] = err
                    self.hub.set_camera(cam_cfg.name, {"info": cam_cfg.to_dict(), "last_error": err, "started": False})
                    self.hub.add_event("camera_error", camera=cam_cfg.name, error=err)
                    try:
                        stream.camera.close()
                    except Exception:
                        pass
        if joystick_source is None:
            if cfg.robot.backend == "mock" or cfg.joystick.device == "mock":
                joystick_source = MockJoystickSource()
            else:
                joystick_source = LinuxJoystick(cfg.joystick.device)
        self.joystick = joystick_source
        self.mapper = JoystickMapper(cfg.joystick)
        self.teleop = TeleopController(self.robot, cfg.teleop, joystick_cfg=cfg.joystick, mapper=self.mapper)
        if enable_robot and hasattr(self.joystick, "snapshot"):
            snap = self.joystick.snapshot()
            self.hub.update("joystick", snapshot=snap.to_dict())
        self._robot_state: Optional[RobotState] = None
        self._robot_state_lock = threading.RLock()

    # ------------------------------------------------------------------ camera callbacks
    def _camera_hub_dict(self, name: str, stream: CameraStream) -> dict[str, Any]:
        latest = stream.latest()
        info = stream.camera.info()
        return {
            "name": name,
            "info": info,
            "stats": stream.camera.stats_snapshot(),
            "latest_frame_index": latest.frame_index if latest else None,
            "latest_t_mono_ns": latest.t_capture_mono_ns if latest else None,
            "latest_t_wall_ns": latest.t_capture_wall_ns if latest else None,
            "last_error": stream.latest_error(),
            "started": True,
        }

    def _on_camera_frame(self, frame: CameraFrame) -> None:
        stream = self.camera_streams.get(frame.camera_name)
        with self._recording_lock:
            recorder = self._recorder
        if recorder is not None:
            recorder.submit_camera_frame(frame)
        if stream is not None:
            info = self._camera_hub_dict(frame.camera_name, stream)
            info["latest_frame_index"] = frame.frame_index
            info["latest_t_mono_ns"] = frame.t_capture_mono_ns
            info["latest_t_wall_ns"] = frame.t_capture_wall_ns
            self.hub.set_camera(frame.camera_name, info)

    def _on_camera_error(self, name: str, msg: str) -> None:
        with self.hub._lock:
            cam = self.hub._data["cameras"].setdefault(name, {"name": name})
            cam["last_error"] = msg
            cam["error_mono_ns"] = time.monotonic_ns()
        self._event_rate_limited(f"camera_error:{name}", "camera_error", camera=name, error=msg)

    def _event_rate_limited(self, key: str, event_type: str, **detail: Any) -> None:
        now = time.monotonic_ns()
        last = self._recording_errors_event_mono.get(key, 0)
        if now - last < 1_000_000_000:
            return
        self._recording_errors_event_mono[key] = now
        self.hub.add_event(event_type, **detail)
        with self._recording_lock:
            if self._recorder is not None:
                self._recorder.add_event(event_type, **detail)

    # ------------------------------------------------------------------ fault/stop helpers
    @property
    def fault_latched(self) -> bool:
        with self._fault_lock:
            return self._fault_latched

    def set_teleop_task(self, task_id: str, instruction: str) -> None:
        self.teleop_task_id = str(task_id)
        self.teleop_instruction = str(instruction)

    def _finalize_stop(
        self,
        reason: str,
        *,
        fault: bool,
        detail: Optional[dict[str, Any]],
        res: dict[str, Any],
    ) -> dict[str, Any]:
        with self._fault_lock:
            if not fault:
                self._fault_latched = True
                if self._fault_reason is None:
                    self._fault_reason = str(reason)
            self._last_stop_result = res
        fault_reason = self._fault_reason
        self.hub.update(
            "teleop",
            fault_latched=True,
            fault_reason=fault_reason,
            enable_held=False,
            action_requested=False,
        )
        event = {
            "reason": str(reason),
            "fault": bool(fault),
            "detail": dict(detail or {}),
            "stop_result": res,
            "backend_stop_called": res.get("backend_stop_called"),
            "error": res.get("error"),
            "dry_run": res.get("dry_run"),
        }
        self.hub.add_event("safety_stop", **event)
        with self._recording_lock:
            if self._recorder is not None:
                self._recorder.add_event("safety_stop", **event)
        # Abort an active recording so a fault/stop episode can never be marked successful.
        try:
            with self._recording_lock:
                active = self._recorder is not None
            if active:
                self.stop_recording(aborted=True, reason=("fault:" if fault else "stop:") + str(reason))
        except Exception:
            pass
        return res

    def _latch_fault(self, reason: str, **detail: Any) -> dict[str, Any]:
        with self._fault_lock:
            if self._fault_latched:
                return {"already_latched": True, "reason": self._fault_reason, "stop_result": self._last_stop_result}
            self._fault_latched = True
            self._fault_reason = str(reason)
        try:
            res = self.robot.safe_stop(f"fault:{reason}")
        except Exception as exc:
            res = {
                "reason": f"fault:{reason}",
                "latched": True,
                "dry_run": self.robot.dry_run,
                "backend_stop_called": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        return self._finalize_stop(reason, fault=True, detail=detail, res=res)

    def _check_robot_health(self, state: RobotState) -> None:
        if self.fault_latched:
            return
        profile = self.robot.safety.profile
        if state.error_code is None:
            self._latch_fault("robot_error_code_missing")
        elif state.error_code not in profile.allowed_error_codes:
            self._latch_fault(f"robot_error_code_{state.error_code}", error_code=state.error_code)
        elif profile.require_power_on and state.power_on != 1:
            self._latch_fault(f"robot_power_on_invalid_{state.power_on}", power_on=state.power_on)
        elif profile.require_controller_connected and state.controller_connected != 1:
            self._latch_fault(
                f"robot_controller_connected_invalid_{state.controller_connected}",
                controller_connected=state.controller_connected,
            )
        elif state.is_paused:
            self._latch_fault("robot_paused", is_paused=state.is_paused)

    def _toggle_recording_from_joystick(self) -> None:
        with self._recording_lock:
            active = self._recorder is not None
        try:
            if active:
                meta = self.stop_recording(aborted=False, reason="joystick_stop_recording")
                self.hub.add_event(
                    "recording_toggle",
                    action="stopped",
                    episode_id=meta.get("episode_id"),
                    status=meta.get("status"),
                )
            else:
                writer = self.start_recording(self.teleop_task_id, self.teleop_instruction)
                self.hub.add_event("recording_toggle", action="started", episode_id=writer.episode_id)
        except Exception as exc:
            self.hub.add_event(
                "episode_error",
                error=f"joystick_recording_toggle_failed:{type(exc).__name__}:{exc}",
            )

    def _handle_teleop_buttons(self, snap: JoystickSnapshot) -> None:
        cfg = self.cfg.joystick

        def pressed(button: Optional[int]) -> bool:
            return bool(button is not None and snap.buttons.get(int(button), 0))

        current = {
            "record": pressed(cfg.record_toggle_button),
            "success": pressed(cfg.mark_success_button),
            "failure": pressed(cfg.mark_failure_button),
            "abort": pressed(cfg.abort_button),
        }
        prev = self._prev_buttons
        self._prev_buttons = current
        if not self.gamepad_recording_control:
            return
        if current["record"] and not prev["record"]:
            self._toggle_recording_from_joystick()
        if current["success"] and not prev["success"]:
            with self._recording_lock:
                active = self._recorder is not None
            if active:
                self.mark_success(True, note="joystick_button")
        if current["failure"] and not prev["failure"]:
            with self._recording_lock:
                active = self._recorder is not None
            if active:
                self.mark_success(False, note="joystick_button")
        if current["abort"] and not prev["abort"]:
            self.safe_stop("joystick_abort_button")

    # ------------------------------------------------------------------ loops
    def start(self) -> "DryRunRuntime":
        if self.enable_robot:
            t = threading.Thread(target=self._robot_loop, name="robot-poll", daemon=True)
            self._threads.append(t)
            t.start()
        if self.enable_teleop:
            t = threading.Thread(target=self._teleop_loop, name="teleop", daemon=True)
            self._threads.append(t)
            t.start()
        return self

    def _robot_loop(self) -> None:
        period_s = 1.0 / max(1e-3, self._state_poll_hz)
        next_t = time.monotonic()
        consecutive_errors = 0
        while not self._stop.is_set():
            try:
                state = self.robot.read_state()
                consecutive_errors = 0
                with self._robot_state_lock:
                    self._robot_state = state
                self.hub.update(
                    "robot",
                    state=state.to_dict(),
                    last_error=None,
                    last_update_mono_ns=time.monotonic_ns(),
                    consecutive_errors=0,
                )
                with self._recording_lock:
                    recorder = self._recorder
                if recorder is not None:
                    recorder.submit_robot_state(state, read_latency_ms=state.read_latency_ms)
                self._check_robot_health(state)
            except Exception as exc:
                consecutive_errors += 1
                msg = f"{type(exc).__name__}: {exc}"
                self.hub.update(
                    "robot",
                    last_error=msg,
                    last_update_mono_ns=time.monotonic_ns(),
                    consecutive_errors=consecutive_errors,
                )
                self._event_rate_limited("state_read_error", "state_read_error", error=msg)
                if not self.fault_latched:
                    self._latch_fault("state_read_error", error=msg)
            next_t += period_s
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0:
                self._stop.wait(min(sleep_s, 0.2))
            else:
                next_t = time.monotonic()

    def _teleop_loop(self) -> None:
        period_s = 1.0 / max(1e-3, self._teleop_hz)
        next_t = time.monotonic()
        while not self._stop.is_set():
            try:
                self.joystick.poll_events(max_events=256)
                snap = self.joystick.snapshot()
                if not snap.connected:
                    # Disconnected joystick: latch a fault and stop new commands; never reuse
                    # stale held axes, never auto-recover after reconnection.
                    self._latch_fault("joystick_disconnected", error=snap.error, device=snap.device)
                    snap = JoystickSnapshot(
                        connected=False,
                        device=snap.device,
                        axes={},
                        buttons={},
                        last_event_mono_ns=snap.last_event_mono_ns,
                        events_received=snap.events_received,
                        error=snap.error,
                        backend=snap.backend,
                    )
                if self.fault_latched:
                    self.hub.update("joystick", snapshot=snap.to_dict())
                else:
                    self._handle_teleop_buttons(snap)
                    if self.fault_latched:
                        self.hub.update("joystick", snapshot=snap.to_dict())
                    else:
                        with self._robot_state_lock:
                            state = self._robot_state
                        if state is not None:
                            tick = self.teleop.tick(snap, state, source="teleop")
                            self._publish_teleop_tick(tick)
                            if tick.action_requested and not tick.result.accepted:
                                violations = list(tick.result.violations)
                                if any(
                                    v.startswith(("dispatch_failed:", "state_unavailable:"))
                                    for v in violations
                                ):
                                    self._latch_fault(
                                        "teleop_dispatch_or_state_failure",
                                        violations=violations,
                                    )
                                elif "robot_stopped_latched" in violations:
                                    self._latch_fault("robot_stopped_latched")
                            if "feedback_read_failed" in (tick.result.note or ""):
                                self._latch_fault("feedback_read_failed", note=tick.result.note)
                        else:
                            self.hub.update("joystick", snapshot=snap.to_dict())
            except Exception as exc:
                self._event_rate_limited("teleop_error", "teleop_error", error=f"{type(exc).__name__}: {exc}")
            next_t += period_s
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0:
                self._stop.wait(min(sleep_s, 0.2))
            else:
                next_t = time.monotonic()

    def _publish_teleop_tick(self, tick: TeleopTick) -> None:
        self.hub.update("joystick", snapshot=tick.snapshot.to_dict(), intent=tick.intent.to_dict())
        self.hub.update(
            "teleop",
            candidate_action=tick.candidate.as_dict(),
            accepted=bool(tick.result.accepted),
            violations=list(tick.result.violations),
            step_deg=tick.step_deg,
            enable_held=bool(tick.enable_held),
            action_requested=bool(tick.action_requested),
            t_mono_ns=tick.t_mono_ns,
            note=tick.note,
            dry_run=bool(tick.result.dry_run),
            dispatched=bool(tick.result.dispatched),
        )
        with self._recording_lock:
            recorder = self._recorder
        # Only actual action requests are recorded as dataset actions; idle/deadman/reset/
        # duplicate preview ticks stay UI-only so real episodes contain no non-dispatched
        # "accepted" preview records.
        if recorder is not None and tick.action_requested:
            raw = {
                "intent": tick.intent.to_dict(),
                "step_deg": tick.step_deg,
                "enable_held": bool(tick.enable_held),
                "axes": {str(k): int(v) for k, v in sorted(tick.snapshot.axes.items())},
                "buttons": {str(k): int(v) for k, v in sorted(tick.snapshot.buttons.items())},
            }
            recorder.record_action(tick.result, source="teleop", raw_input=raw)

    # ------------------------------------------------------------------ recording API
    def start_recording(
        self,
        task_id: str,
        instruction: str,
        *,
        operator: Optional[str] = None,
        notes: Optional[str] = None,
        episode_id: Optional[str] = None,
        episodes_dir: Optional[str | Path] = None,
        extra_meta: Optional[dict[str, Any]] = None,
    ) -> EpisodeWriter:
        if self.fault_latched:
            raise RuntimeError("fault/stop is latched; inspect hardware and restart runtime before recording")
        with self._recording_lock:
            if self._recorder is not None:
                raise RuntimeError("recording already active")
            cam_infos = {name: stream.camera.info() for name, stream in self.camera_streams.items()}
            writer = EpisodeWriter(
                self.cfg,
                task_id=task_id,
                instruction=instruction,
                cameras=self.cfg.cameras,
                episodes_dir=episodes_dir,
                episode_id=episode_id,
                operator=operator,
                notes=notes,
                dry_run=self.robot.dry_run,
                write_enabled=self.robot.allow_write,
                camera_infos=cam_infos,
                extra_meta=extra_meta,
            )
            self._recorder = writer
            self._last_writer = writer
            self.hub.update(
                "recording",
                active=True,
                episode_id=writer.episode_id,
                task_id=task_id,
                instruction=instruction,
                state_samples=0,
                action_requests=0,
                actions_dispatched=0,
                actions_rejected=0,
                cameras={
                    cam.name: {
                        "frames": 0,
                        "dropped": 0,
                        "queue_dropped": 0,
                    }
                    for cam in self.cfg.cameras
                },
                started_mono_ns=writer._started_mono_ns,
                status="recording",
                success=None,
            )
            self.hub.add_event("recording_started", episode_id=writer.episode_id)
            return writer

    def _refresh_recording_hub(self, writer: Optional[EpisodeWriter] = None) -> None:
        writer = writer or self._recorder or self._last_writer
        if writer is None:
            return
        counts = writer.current_counts()
        cams = {}
        for name, st in counts.get("cameras", {}).items():
            cams[name] = {
                "frames": st.get("frames_written", 0),
                "dropped": st.get("capture_dropped_sum", 0),
                "queue_dropped": st.get("frames_queue_dropped", 0),
            }
        self.hub.update(
            "recording",
            state_samples=counts.get("state_samples", 0),
            action_requests=counts.get("action_requests", 0),
            actions_dispatched=counts.get("actions_dispatched", 0),
            actions_rejected=counts.get("actions_rejected", 0),
            cameras=cams,
            status=counts.get("status"),
            success=counts.get("success"),
        )

    def stop_recording(self, *, aborted: bool = False, reason: Optional[str] = None) -> dict[str, Any]:
        with self._recording_lock:
            writer = self._recorder
            if writer is None:
                raise RuntimeError("no active recording")
            self._recorder = None
        self._refresh_recording_hub(writer)
        if aborted:
            meta = writer.abort(reason or "manual_abort")
        else:
            meta = writer.finalize(status="completed", stop_reason=reason or "operator_stop")
        self.hub.update(
            "recording",
            active=False,
            last_episode_id=meta.get("episode_id"),
            last_episode_dir=str(writer.episode_dir),
            last_episode_status=meta.get("status"),
            last_episode_success=meta.get("success"),
            status=meta.get("status"),
            success=meta.get("success"),
        )
        self.hub.add_event("recording_stopped", episode_id=meta.get("episode_id"), status=meta.get("status"))
        return meta

    def mark_success(self, value: bool | None, note: str = "") -> bool:
        with self._recording_lock:
            writer = self._recorder or self._last_writer
        if writer is None:
            return False
        ok = writer.mark_success(value, note=note)
        if ok:
            self.hub.update("recording", success=(None if value is None else bool(value)))
            self.hub.add_event("success_marked", value=value, episode_id=writer.episode_id)
        return ok

    def safe_stop(self, reason: str = "operator_safety_stop") -> dict[str, Any]:
        try:
            res = self.robot.safe_stop(reason)
        except Exception as exc:
            res = {
                "reason": reason,
                "latched": True,
                "dry_run": self.robot.dry_run,
                "backend_stop_called": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        return self._finalize_stop(reason, fault=False, detail={}, res=res)

    def latest_frame(self, camera_name: Optional[str] = None) -> Optional[CameraFrame]:
        if not self.camera_streams:
            return None
        if camera_name is None:
            camera_name = next(iter(self.camera_streams))
        stream = self.camera_streams.get(camera_name)
        return stream.latest() if stream is not None else None

    def camera_names(self) -> list[str]:
        return list(self.camera_streams.keys())

    def refresh_counts(self) -> None:
        self._refresh_recording_hub()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=3.0)
        self._threads.clear()
        # For an enabled real write session, closing the runtime sends the official stop
        # command (if not already stopped) before closing the serial transport.  This is a
        # best-effort shutdown stop; physical E-stop remains the safety-rated stop.
        if self.robot.allow_write and not self.robot.dry_run and not self.robot.stopped:
            try:
                self.safe_stop("runtime_shutdown")
            except Exception:
                pass
        with self._recording_lock:
            writer = self._recorder
            self._recorder = None
        if writer is not None:
            try:
                writer.abort("runtime_shutdown")
            except Exception:
                pass
        for stream in list(self.camera_streams.values()):
            try:
                stream.stop()
            except Exception:
                pass
        try:
            self.joystick.close()
        except Exception:
            pass
        try:
            self.robot.close()
        except Exception:
            pass
