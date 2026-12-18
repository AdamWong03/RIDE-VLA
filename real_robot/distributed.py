"""Three-camera distributed recording: Jetson service, Windows session recorder, and merge.

Architecture (Phase 3 final):

* Jetson runs ``JetsonService`` locally: reads robot state, runs dry-run teleoperation,
  captures the wrist camera, records raw local state/action/wrist data independent of the
  network, and answers four-timestamp time-sync requests plus recording-control commands.
  All safety decisions remain local on the Jetson; the Windows side never sends motion.
* Windows runs the external cameras and a ``DistributedSessionRecorder``: it generates the
  session/episode ID, handshakes prepare/start/stop with the Jetson, writes its own raw
  camera data and session metadata, then automatically pulls the Jetson episode (with
  SHA-256 verification) and merges both sides into the existing ``nosd-real-robot/1``
  episode format on the Windows reference monotonic clock.
* Raw host monotonic timestamps are preserved in ``*_host_mono_ns`` fields; unified
  ``*_mono_ns`` fields in a merged episode are on the Windows reference clock obtained by
  applying the TimeSync calibration to Jetson timestamps.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from .config import AppConfig, CameraConfig, ValidatorConfig
from .netlink import JsonLineClient, JsonLineServer, LinkError
from .recorder import _atomic_write_json, generate_episode_id
from .runtime import DryRunRuntime
from .timesync import (
    ClockCalibration,
    TimeSyncClient,
    fit_clock_calibration,
    make_timesync_handler,
)
from .types import now_ns, wall_ns_to_iso
from .validator import DatasetValidator
from .version import __version__, repo_git_commit

DISTRIBUTED_SCHEMA = "nosd-distributed-session/1"
DEFAULT_CAMERA_ROLES = {
    "external_a": "nominal_scene",
    "external_b": "perturbed_scene",
    "wrist": "shared_wrist",
}
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class DistributedError(RuntimeError):
    def __init__(self, message: str, payload: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.payload = payload or {}


def _require_safe_id(value: str, name: str) -> str:
    s = str(value)
    if not _SAFE_ID_RE.match(s) or ".." in s:
        raise DistributedError(f"invalid {name}: {value!r}")
    return s


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _summary_session(session: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not session:
        return None
    keys = (
        "session_id",
        "episode_id",
        "task_id",
        "instruction",
        "state",
        "status",
        "success",
        "aborted",
        "error",
        "prepared_mono_ns",
        "prepared_wall_ns",
        "started_mono_ns",
        "started_wall_ns",
        "stopped_mono_ns",
        "stopped_wall_ns",
        "windows_started_mono_ns",
        "windows_started_wall_ns",
        "windows_stopped_mono_ns",
        "windows_stopped_wall_ns",
        "success_marked",
        "stop_reason",
    )
    out = {k: session.get(k) for k in keys if k in session}
    out["counts"] = session.get("counts")
    return out


class JetsonService:
    """Local Jetson recording/time-sync/control service (read-only/dry-run robot by default)."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        host: str = "0.0.0.0",
        port: int = 8766,
        root: str | Path = "runs/real_robot/jetson",
        server_id: str = "jetson",
        runtime: Optional[DryRunRuntime] = None,
        mock_allow_write: bool = False,
    ) -> None:
        self.cfg = cfg
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.sessions_root = self.root / "sessions"
        self.sessions_root.mkdir(parents=True, exist_ok=True)
        self.server_id = str(server_id)
        self.runtime = runtime or DryRunRuntime(cfg, mock_allow_write=mock_allow_write)
        # Distributed sessions are started/stopped/marked through the service protocol/UI;
        # ignore local gamepad recording/marking buttons so session state cannot desync.
        self.runtime.gamepad_recording_control = False
        self._lock = threading.RLock()
        self._session: Optional[dict[str, Any]] = None
        self._timesync_handler = make_timesync_handler(self.server_id)
        self._link_log_path = self.root / "link_requests.jsonl"
        self._link_log_lock = threading.Lock()
        self._server = JsonLineServer(host, port, self._handle, name=f"jetson-{self.server_id}")
        self.host = self._server.host
        self.port = self._server.port
        self._started = False

    # ------------------------------------------------------------------ lifecycle
    def start_background(self) -> "JetsonService":
        if not self._started:
            self.runtime.start()
            self._server.start_background()
            self.port = self._server.port
            self._started = True
        return self

    def serve_forever(self) -> None:
        self.start_background()
        assert self._server._server is not None
        try:
            while not self._server._stop_event.is_set():
                time.sleep(0.2)
        finally:
            self.stop()

    def stop(self) -> None:
        with self._lock:
            s = self._session
            if s and s.get("state") == "recording":
                try:
                    meta = self.runtime.stop_recording(aborted=True, reason="service_shutdown")
                    s["state"] = "stopped"
                    s["aborted"] = True
                    s["status"] = meta.get("status")
                    s["error"] = "service_shutdown_during_recording"
                    s["stopped_mono_ns"] = meta.get("ended_mono_ns")
                    s["stopped_wall_ns"] = meta.get("ended_wall_ns")
                    self._persist_session()
                except Exception as exc:
                    s["error"] = f"service_shutdown_stop_failed:{type(exc).__name__}: {exc}"
                    self._persist_session()
        try:
            self.runtime.stop()
        finally:
            self._server.stop()
            self._started = False

    # ------------------------------------------------------------------ persistence/logging
    def _persist_session(self) -> None:
        s = self._session
        if not s:
            return
        s["updated_mono_ns"] = time.monotonic_ns()
        sess_dir = self.sessions_root / s["session_id"]
        sess_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(sess_dir / "session.json", s)
        ep_dir = sess_dir / s["episode_id"]
        if ep_dir.exists():
            _atomic_write_json(ep_dir / "service_session.json", s)

    def _mark_mismatch(self, expected: dict[str, Any], got_session: Any, got_episode: Any, op: str) -> None:
        s = self._session
        if s is not None and (
            str(got_session) != str(s.get("session_id")) or str(got_episode) != str(s.get("episode_id"))
        ):
            s["error"] = f"session_id_mismatch_during_{op}: expected {s.get('session_id')}/{s.get('episode_id')} got {got_session}/{got_episode}"
            s["abnormal"] = True
            try:
                self._persist_session()
            except Exception:
                pass

    def _log_link(self, req: dict[str, Any], resp: dict[str, Any], ctx: dict[str, Any]) -> None:
        rec = {
            "t_mono_ns": ctx.get("recv_mono_ns"),
            "t_wall_ns": time.time_ns(),
            "peer": ctx.get("peer"),
            "type": req.get("type"),
            "ok": bool(resp.get("ok", True)),
            "session_id": req.get("session_id"),
            "episode_id": req.get("episode_id"),
        }
        if not rec["ok"]:
            rec["error"] = str(resp.get("error"))[:200]
        with self._link_log_lock:
            with self._link_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ protocol
    def _handle(self, req: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        typ = req.get("type")
        if typ == "timesync":
            return self._timesync_handler(req, ctx)
        try:
            if typ == "ping":
                return {
                    "ok": True,
                    "type": "pong",
                    "server_id": self.server_id,
                    "server_mono_ns": time.monotonic_ns(),
                    "server_wall_ns": time.time_ns(),
                }
            if typ == "status":
                return self._status()
            if typ == "preview":
                return self._preview(req)
            if typ == "record_prepare":
                return self._prepare(req)
            if typ == "record_start":
                return self._start_recording(req)
            if typ == "record_confirm_start":
                return self._confirm_start(req)
            if typ == "record_mark_success":
                return self._mark_success(req)
            if typ == "record_stop":
                return self._stop_recording(req)
            if typ == "record_confirm_stop":
                return self._confirm_stop(req)
            if typ == "episode_manifest":
                return self._episode_manifest(req)
            if typ == "read_file":
                return self._read_file(req)
            if typ == "list_sessions":
                return self._list_sessions()
            return {"ok": False, "error": f"unknown_request_type:{typ!r}"}
        except DistributedError as exc:
            return {"ok": False, "error": str(exc), **exc.payload}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def _status(self) -> dict[str, Any]:
        hub = self.runtime.hub.snapshot()
        slim = {
            "dry_run": hub.get("dry_run"),
            "write_enabled": hub.get("write_enabled"),
            "robot_backend": hub.get("robot_backend"),
            "safety_profile_id": hub.get("safety_profile_id"),
            "safety_verified": hub.get("safety_verified"),
            "robot": hub.get("robot"),
            "cameras": hub.get("cameras"),
            "joystick": hub.get("joystick"),
            "teleop": hub.get("teleop"),
            "recording": hub.get("recording"),
            "sync": hub.get("sync"),
            "recent_events": hub.get("recent_events", [])[-10:],
        }
        with self._lock:
            session = _summary_session(self._session)
        return {
            "ok": True,
            "type": "status",
            "server_id": self.server_id,
            "server_mono_ns": time.monotonic_ns(),
            "server_wall_ns": time.time_ns(),
            "software_version": __version__,
            "git_commit": repo_git_commit(),
            "config_version": self.cfg.config_version(),
            "cameras_configured": [c.name for c in self.cfg.cameras],
            "runtime": slim,
            "session": session,
        }

    def _preview(self, req: dict[str, Any]) -> dict[str, Any]:
        import cv2

        cam_name = req.get("camera")
        frame = self.runtime.latest_frame(cam_name)
        if frame is None:
            return {"ok": True, "type": "preview", "jpeg_b64": None, "reason": "no_frame_yet"}
        quality = int(req.get("quality", 70))
        ok, buf = cv2.imencode(".jpg", frame.image, [int(cv2.IMWRITE_JPEG_QUALITY), max(10, min(95, quality))])
        if not ok:
            return {"ok": False, "error": "jpeg_encode_failed"}
        return {
            "ok": True,
            "type": "preview",
            "camera_name": frame.camera_name,
            "frame_index": frame.frame_index,
            "t_capture_mono_ns": frame.t_capture_mono_ns,
            "t_capture_wall_ns": frame.t_capture_wall_ns,
            "t_capture_host_mono_ns": frame.t_capture_mono_ns,
            "t_receive_mono_ns": frame.t_receive_mono_ns,
            "t_device_ns": frame.t_device_ns,
            "t_driver_ns": frame.t_driver_ns,
            "timestamp_source": frame.timestamp_source,
            "orientation_applied": frame.orientation_applied,
            "width": frame.width,
            "height": frame.height,
            "pixel_format": frame.pixel_format,
            "jpeg_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            "server_mono_ns": time.monotonic_ns(),
        }

    def _prepare(self, req: dict[str, Any]) -> dict[str, Any]:
        try:
            session_id = _require_safe_id(req["session_id"], "session_id")
            episode_id = _require_safe_id(req["episode_id"], "episode_id")
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        task_id = str(req.get("task_id") or "").strip()
        instruction = str(req.get("instruction") or "").strip()
        if not task_id or not instruction:
            return {"ok": False, "error": "task_id_and_instruction_required"}
        with self._lock:
            if self._session and self._session.get("state") in ("prepared", "recording"):
                return {
                    "ok": False,
                    "error": "session_already_active",
                    "active_session": _summary_session(self._session),
                }
            ep_dir = self.sessions_root / session_id / episode_id
            if ep_dir.exists():
                return {"ok": False, "error": "episode_directory_already_exists"}
            mono, wall = now_ns()
            self._session = {
                "schema_version": DISTRIBUTED_SCHEMA,
                "server_id": self.server_id,
                "session_id": session_id,
                "episode_id": episode_id,
                "task_id": task_id,
                "instruction": instruction,
                "operator": str(req.get("operator") or ""),
                "notes": str(req.get("notes") or ""),
                "state": "prepared",
                "prepared_mono_ns": mono,
                "prepared_wall_ns": wall,
                "started_mono_ns": None,
                "started_wall_ns": None,
                "stopped_mono_ns": None,
                "stopped_wall_ns": None,
                "windows_host": req.get("windows_host"),
                "windows_client_id": req.get("client_id"),
                "windows_started_mono_ns": None,
                "windows_started_wall_ns": None,
                "windows_stopped_mono_ns": None,
                "windows_stopped_wall_ns": None,
                "aborted": False,
                "abnormal": False,
                "error": None,
                "status": None,
                "success": None,
                "success_marked": None,
                "stop_reason": None,
                "counts": None,
                "software_version": __version__,
                "git_commit": repo_git_commit(),
                "config_version": self.cfg.config_version(),
                "dry_run": bool(self.runtime.robot.dry_run),
                "write_enabled": bool(self.runtime.robot.allow_write),
                "robot_backend": self.runtime.robot.backend_label,
                "safety_profile_id": self.cfg.safety.profile_id,
                "safety_verified": bool(self.cfg.safety.verified),
                "cameras": [c.to_dict() for c in self.cfg.cameras],
            }
            self._persist_session()
            return {
                "ok": True,
                "type": "record_prepare_ack",
                "session_id": session_id,
                "episode_id": episode_id,
                "server_id": self.server_id,
                "server_mono_ns": time.monotonic_ns(),
                "prepared_mono_ns": mono,
                "prepared_wall_ns": wall,
                "config_version": self.cfg.config_version(),
                "dry_run": self._session["dry_run"],
                "write_enabled": self._session["write_enabled"],
                "safety_verified": self._session["safety_verified"],
                "robot_backend": self._session["robot_backend"],
                "cameras": [c.name for c in self.cfg.cameras],
            }

    def _check_session(self, req: dict[str, Any], op: str) -> Optional[dict[str, Any]]:
        s = self._session
        if s is None:
            return {"ok": False, "error": f"no_session_for_{op}"}
        if str(req.get("session_id")) != s["session_id"] or str(req.get("episode_id")) != s["episode_id"]:
            self._mark_mismatch(s, req.get("session_id"), req.get("episode_id"), op)
            return {
                "ok": False,
                "error": "session_id_mismatch",
                "expected": {"session_id": s["session_id"], "episode_id": s["episode_id"]},
            }
        return None

    def _start_recording(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            err = self._check_session(req, "start")
            if err:
                return err
            s = self._session
            assert s is not None
            if s["state"] != "prepared":
                return {"ok": False, "error": f"invalid_session_state_for_start:{s['state']}"}
            try:
                writer = self.runtime.start_recording(
                    s["task_id"],
                    s["instruction"],
                    operator=s.get("operator") or None,
                    notes=s.get("notes") or None,
                    episode_id=s["episode_id"],
                    episodes_dir=self.sessions_root / s["session_id"],
                    extra_meta={
                        "distributed": {
                            "schema_version": DISTRIBUTED_SCHEMA,
                            "role": "jetson",
                            "session_id": s["session_id"],
                            "episode_id": s["episode_id"],
                            "server_id": self.server_id,
                            "windows_host": s.get("windows_host"),
                            "windows_client_id": s.get("windows_client_id"),
                        }
                    },
                )
            except Exception as exc:
                s["state"] = "error"
                s["error"] = f"start_recording_failed:{type(exc).__name__}: {exc}"
                s["abnormal"] = True
                self._persist_session()
                return {"ok": False, "error": s["error"]}
            s["state"] = "recording"
            s["started_mono_ns"] = writer._started_mono_ns
            s["started_wall_ns"] = writer._started_wall_ns
            s["episode_dir"] = str(writer.episode_dir)
            self._persist_session()
            return {
                "ok": True,
                "type": "record_start_ack",
                "session_id": s["session_id"],
                "episode_id": s["episode_id"],
                "started_mono_ns": s["started_mono_ns"],
                "started_wall_ns": s["started_wall_ns"],
                "server_id": self.server_id,
                "server_mono_ns": time.monotonic_ns(),
                "episode_dir_name": writer.episode_dir.name,
            }

    def _confirm_start(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            err = self._check_session(req, "confirm_start")
            if err:
                return err
            s = self._session
            assert s is not None
            s["windows_started_mono_ns"] = req.get("windows_started_mono_ns")
            s["windows_started_wall_ns"] = req.get("windows_started_wall_ns")
            self._persist_session()
            return {
                "ok": True,
                "type": "record_confirm_start_ack",
                "session_id": s["session_id"],
                "episode_id": s["episode_id"],
                "server_mono_ns": time.monotonic_ns(),
            }

    def _mark_success(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            err = self._check_session(req, "mark_success")
            if err:
                return err
            s = self._session
            assert s is not None
            if s["state"] not in ("recording", "stopped", "aborted"):
                return {"ok": False, "error": f"invalid_session_state_for_mark_success:{s['state']}"}
            value = req.get("value")
            value = None if value is None else bool(value)
            note = str(req.get("note") or "")
            ok = self.runtime.mark_success(value, note=note)
            if not ok:
                return {"ok": False, "error": "mark_success_rejected_by_recorder"}
            s["success_marked"] = value
            self._persist_session()
            return {
                "ok": True,
                "type": "record_mark_success_ack",
                "session_id": s["session_id"],
                "episode_id": s["episode_id"],
                "value": value,
                "server_mono_ns": time.monotonic_ns(),
            }

    def _stop_recording(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            err = self._check_session(req, "stop")
            if err:
                return err
            s = self._session
            assert s is not None
            if s["state"] in ("stopped", "aborted"):
                meta_path = self.sessions_root / s["session_id"] / s["episode_id"] / "meta.json"
                meta = _read_json(meta_path) if meta_path.exists() else {}
                return {
                    "ok": True,
                    "type": "record_stop_ack",
                    "session_id": s["session_id"],
                    "episode_id": s["episode_id"],
                    "status": meta.get("status", s.get("status")),
                    "success": meta.get("success", s.get("success")),
                    "manual_abort": meta.get("manual_abort", s.get("aborted")),
                    "ended_mono_ns": meta.get("ended_mono_ns", s.get("stopped_mono_ns")),
                    "ended_wall_ns": meta.get("ended_wall_ns", s.get("stopped_wall_ns")),
                    "counts": meta.get("counts", s.get("counts")),
                    "idempotent": True,
                }
            if s["state"] != "recording":
                return {"ok": False, "error": f"invalid_session_state_for_stop:{s['state']}"}
            aborted = bool(req.get("aborted", False))
            reason = str(req.get("reason") or ("manual_abort" if aborted else "operator_stop"))
            try:
                meta = self.runtime.stop_recording(aborted=aborted, reason=reason)
            except Exception as exc:
                s["error"] = f"stop_recording_failed:{type(exc).__name__}: {exc}"
                s["abnormal"] = True
                s["state"] = "error"
                self._persist_session()
                return {"ok": False, "error": s["error"]}
            s["state"] = "stopped"
            s["aborted"] = bool(meta.get("manual_abort") or aborted)
            s["status"] = meta.get("status")
            s["success"] = meta.get("success")
            s["stop_reason"] = meta.get("stop_reason")
            s["stopped_mono_ns"] = meta.get("ended_mono_ns")
            s["stopped_wall_ns"] = meta.get("ended_wall_ns")
            s["counts"] = meta.get("counts")
            self._persist_session()
            return {
                "ok": True,
                "type": "record_stop_ack",
                "session_id": s["session_id"],
                "episode_id": s["episode_id"],
                "status": meta.get("status"),
                "success": meta.get("success"),
                "manual_abort": meta.get("manual_abort"),
                "stop_reason": meta.get("stop_reason"),
                "ended_mono_ns": meta.get("ended_mono_ns"),
                "ended_wall_ns": meta.get("ended_wall_ns"),
                "counts": meta.get("counts"),
                "server_id": self.server_id,
                "server_mono_ns": time.monotonic_ns(),
            }

    def _confirm_stop(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            err = self._check_session(req, "confirm_stop")
            if err:
                return err
            s = self._session
            assert s is not None
            s["windows_stopped_mono_ns"] = req.get("windows_stopped_mono_ns")
            s["windows_stopped_wall_ns"] = req.get("windows_stopped_wall_ns")
            self._persist_session()
            return {
                "ok": True,
                "type": "record_confirm_stop_ack",
                "session_id": s["session_id"],
                "episode_id": s["episode_id"],
                "server_mono_ns": time.monotonic_ns(),
            }

    def _episode_dir(self, req: dict[str, Any]) -> Path:
        sid = _require_safe_id(req["session_id"], "session_id")
        eid = _require_safe_id(req["episode_id"], "episode_id")
        ep_dir = (self.sessions_root / sid / eid).resolve()
        base = self.sessions_root.resolve()
        try:
            ep_dir.relative_to(base)
        except ValueError as exc:
            raise DistributedError("invalid episode path") from exc
        if not ep_dir.is_dir():
            raise DistributedError("episode_directory_not_found")
        return ep_dir

    def _episode_manifest(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._session and self._session.get("state") == "recording":
                if str(req.get("session_id")) == self._session["session_id"]:
                    return {"ok": False, "error": "recording_active_cannot_export"}
        ep_dir = self._episode_dir(req)
        files = []
        total = 0
        for p in sorted(ep_dir.rglob("*")):
            if p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(ep_dir).as_posix()
            size = p.stat().st_size
            total += size
            files.append({"path": rel, "size": size, "sha256": _sha256_file(p)})
        service_session = None
        try:
            sp = ep_dir / "service_session.json"
            if sp.exists():
                service_session = _read_json(sp)
        except Exception:
            service_session = None
        return {
            "ok": True,
            "type": "episode_manifest",
            "session_id": req.get("session_id"),
            "episode_id": req.get("episode_id"),
            "files": files,
            "total_bytes": total,
            "session": service_session,
            "server_id": self.server_id,
            "server_mono_ns": time.monotonic_ns(),
        }

    def _read_file(self, req: dict[str, Any]) -> dict[str, Any]:
        ep_dir = self._episode_dir(req)
        rel = str(req.get("path") or "")
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            return {"ok": False, "error": "invalid_path"}
        p = (ep_dir / rel).resolve()
        try:
            p.relative_to(ep_dir)
        except ValueError:
            return {"ok": False, "error": "path_escape"}
        if not p.is_file():
            return {"ok": False, "error": "file_not_found"}
        offset = int(req.get("offset", 0))
        max_bytes = int(req.get("max_bytes", 512 * 1024))
        max_bytes = max(1, min(max_bytes, 2 * 1024 * 1024))
        size = p.stat().st_size
        if offset < 0 or offset > size:
            return {"ok": False, "error": "invalid_offset"}
        with p.open("rb") as f:
            f.seek(offset)
            chunk = f.read(max_bytes)
        return {
            "ok": True,
            "type": "file_chunk",
            "path": rel,
            "offset": offset,
            "size": len(chunk),
            "total_bytes": size,
            "eof": offset + len(chunk) >= size,
            "sha256": _sha256_file(p) if (offset + len(chunk) >= size) else None,
            "data_b64": base64.b64encode(chunk).decode("ascii"),
        }

    def _list_sessions(self) -> dict[str, Any]:
        sessions = []
        if self.sessions_root.exists():
            for p in sorted(self.sessions_root.glob("*/session.json")):
                try:
                    sessions.append(_summary_session(_read_json(p)))
                except Exception:
                    continue
        return {"ok": True, "type": "sessions", "sessions": sessions}


class DistributedJetsonClient:
    """Windows-side TCP client: time sync + control + verified raw-file pull."""

    def __init__(
        self,
        host: str,
        port: int = 8766,
        *,
        client_id: str = "windows",
        timeout_s: float = 5.0,
        connect_timeout_s: float = 2.0,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.client_id = str(client_id)
        self.link = JsonLineClient(self.host, self.port, timeout_s=timeout_s, connect_timeout_s=connect_timeout_s, client_id=client_id)
        self.timesync = TimeSyncClient(
            self.host, self.port, client_id=client_id, timeout_s=min(2.0, timeout_s), connect_timeout_s=connect_timeout_s
        )

    def close(self) -> None:
        self.link.close()
        self.timesync.close()

    def request(self, req: dict[str, Any]) -> dict[str, Any]:
        return self.link.request(req)

    def _call(self, req: dict[str, Any]) -> dict[str, Any]:
        resp = self.link.request(req)
        if not resp.get("ok"):
            raise DistributedError(str(resp.get("error", "remote_error")), payload=resp)
        return resp

    def ping(self) -> dict[str, Any]:
        return self._call({"type": "ping", "client_id": self.client_id})

    def status(self) -> dict[str, Any]:
        return self._call({"type": "status", "client_id": self.client_id})

    def preview(self, camera: str = "wrist", quality: int = 70) -> dict[str, Any]:
        return self._call({"type": "preview", "camera": camera, "quality": int(quality)})

    def prepare(self, *, session_id: str, episode_id: str, task_id: str, instruction: str, operator: str = "", notes: str = "", windows_host: Optional[str] = None) -> dict[str, Any]:
        return self._call(
            {
                "type": "record_prepare",
                "client_id": self.client_id,
                "session_id": session_id,
                "episode_id": episode_id,
                "task_id": task_id,
                "instruction": instruction,
                "operator": operator,
                "notes": notes,
                "windows_host": windows_host or socket.gethostname(),
            }
        )

    def start(self, session_id: str, episode_id: str) -> dict[str, Any]:
        return self._call({"type": "record_start", "client_id": self.client_id, "session_id": session_id, "episode_id": episode_id})

    def confirm_start(self, session_id: str, episode_id: str, windows_started_mono_ns: int, windows_started_wall_ns: int) -> dict[str, Any]:
        return self._call(
            {
                "type": "record_confirm_start",
                "client_id": self.client_id,
                "session_id": session_id,
                "episode_id": episode_id,
                "windows_started_mono_ns": int(windows_started_mono_ns),
                "windows_started_wall_ns": int(windows_started_wall_ns),
            }
        )

    def mark_success(self, session_id: str, episode_id: str, value: Optional[bool], note: str = "") -> dict[str, Any]:
        return self._call(
            {
                "type": "record_mark_success",
                "client_id": self.client_id,
                "session_id": session_id,
                "episode_id": episode_id,
                "value": value,
                "note": note,
            }
        )

    def stop(self, session_id: str, episode_id: str, *, aborted: bool = False, reason: Optional[str] = None) -> dict[str, Any]:
        return self._call(
            {
                "type": "record_stop",
                "client_id": self.client_id,
                "session_id": session_id,
                "episode_id": episode_id,
                "aborted": bool(aborted),
                "reason": reason,
            }
        )

    def confirm_stop(self, session_id: str, episode_id: str, windows_stopped_mono_ns: int, windows_stopped_wall_ns: int) -> dict[str, Any]:
        return self._call(
            {
                "type": "record_confirm_stop",
                "client_id": self.client_id,
                "session_id": session_id,
                "episode_id": episode_id,
                "windows_stopped_mono_ns": int(windows_stopped_mono_ns),
                "windows_stopped_wall_ns": int(windows_stopped_wall_ns),
            }
        )

    def episode_manifest(self, session_id: str, episode_id: str) -> dict[str, Any]:
        return self._call({"type": "episode_manifest", "client_id": self.client_id, "session_id": session_id, "episode_id": episode_id})

    def pull_episode(self, session_id: str, episode_id: str, dest_dir: str | Path, *, chunk_bytes: int = 512 * 1024) -> dict[str, Any]:
        """Download a Jetson episode with per-file SHA-256 verification."""
        manifest = self.episode_manifest(session_id, episode_id)
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        verified = []
        for f in manifest.get("files", []):
            rel = str(f.get("path"))
            if not rel or rel.startswith("/") or ".." in Path(rel).parts:
                raise DistributedError(f"unsafe remote path {rel!r}")
            target = (dest / rel).resolve()
            try:
                target.relative_to(dest.resolve())
            except ValueError as exc:
                raise DistributedError(f"remote path escapes destination: {rel!r}") from exc
            target.parent.mkdir(parents=True, exist_ok=True)
            offset = 0
            expected_size = int(f.get("size", 0))
            with target.open("wb") as out:
                while True:
                    resp = self._call(
                        {
                            "type": "read_file",
                            "client_id": self.client_id,
                            "session_id": session_id,
                            "episode_id": episode_id,
                            "path": rel,
                            "offset": offset,
                            "max_bytes": int(chunk_bytes),
                        }
                    )
                    chunk = base64.b64decode(resp.get("data_b64", ""))
                    out.write(chunk)
                    offset += len(chunk)
                    if resp.get("eof"):
                        break
                    if not chunk:
                        raise DistributedError(f"empty chunk before EOF for {rel}")
            if target.stat().st_size != expected_size:
                raise DistributedError(f"size mismatch for {rel}: {target.stat().st_size} != {expected_size}")
            digest = _sha256_file(target)
            if digest != f.get("sha256"):
                raise DistributedError(f"sha256 mismatch for {rel}")
            verified.append({"path": rel, "size": expected_size, "sha256": digest})
        (dest / "pull_manifest.json").write_text(
            json.dumps(
                {
                    "session_id": session_id,
                    "episode_id": episode_id,
                    "pulled_mono_ns": time.monotonic_ns(),
                    "files": verified,
                    "remote_session": manifest.get("session"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return {"dest_dir": str(dest), "files": verified, "session": manifest.get("session"), "total_bytes": manifest.get("total_bytes")}


# --------------------------------------------------------------------------- timestamp merge helpers
def _map_mono_fields(rec: dict[str, Any], cal: ClockCalibration, fields: tuple[str, ...]) -> None:
    rec["source_host"] = "jetson"
    rec["clock_domain"] = "windows_reference"
    for f in fields:
        v = rec.get(f)
        if isinstance(v, int) and not isinstance(v, bool):
            host_field = (f[: -len("_mono_ns")] + "_host_mono_ns") if f.endswith("_mono_ns") else (f + "_host_mono_ns")
            rec[host_field] = v
            rec[f] = cal.server_to_client_int(v)


def _map_action_record(rec: dict[str, Any], cal: ClockCalibration) -> dict[str, Any]:
    r = dict(rec)
    _map_mono_fields(
        r,
        cal,
        (
            "t_request_mono_ns",
            "t_validate_mono_ns",
            "t_dispatch_mono_ns",
            "feedback_t_mono_ns",
            "state_mono_ns_at_request",
        ),
    )
    # keep request wall timestamp as original host wall; add host copy for clarity
    if isinstance(r.get("t_request_wall_ns"), int):
        r["t_request_wall_host_ns"] = r["t_request_wall_ns"]
    if isinstance(r.get("t_dispatch_wall_ns"), int):
        r["t_dispatch_wall_host_ns"] = r["t_dispatch_wall_ns"]
    fb = r.get("feedback_state")
    if isinstance(fb, dict):
        fb = dict(fb)
        _map_mono_fields(fb, cal, ("t_mono_ns",))
        if isinstance(fb.get("t_wall_ns"), int):
            fb["t_wall_host_ns"] = fb["t_wall_ns"]
        r["feedback_state"] = fb
    return r


def _map_event_record(rec: dict[str, Any], cal: ClockCalibration) -> dict[str, Any]:
    r = dict(rec)
    _map_mono_fields(r, cal, ("t_mono_ns",))
    if isinstance(r.get("t_wall_ns"), int):
        r["t_wall_host_ns"] = r["t_wall_ns"]
    return r


def _map_camera_frame_record(rec: dict[str, Any], cal: Optional[ClockCalibration], *, source_host: str) -> dict[str, Any]:
    r = dict(rec)
    r["source_host"] = source_host
    r["clock_domain"] = "windows_reference"
    if source_host == "jetson":
        mapping = (
            ("t_capture_mono_ns", "t_capture_host_mono_ns"),
            ("t_receive_mono_ns", "t_receive_host_mono_ns"),
            ("t_write_mono_ns", "t_write_host_mono_ns"),
        )
        if cal is None:
            # Missing calibration: never invent unified Windows-clock times.  Preserve the raw
            # Jetson host values in *_host_mono_ns, leave the unified fields explicitly unmapped
            # (merge marks the episode abnormal/error because timesync_calibration_present failed).
            for src_field, host_field in mapping:
                v = r.get(src_field)
                if isinstance(v, int) and not isinstance(v, bool):
                    r[host_field] = v
            r["clock_domain"] = "jetson_host_raw_unmapped"
            r["clock_mapped"] = False
        else:
            for src_field, host_field in mapping:
                v = r.get(src_field)
                if isinstance(v, int) and not isinstance(v, bool):
                    r[host_field] = v
                    r[src_field] = cal.server_to_client_int(v)
            r["clock_mapped"] = True
    else:
        # Windows frames are already on the Windows reference monotonic clock; preserve raw host field.
        for src_field, host_field in (
            ("t_capture_mono_ns", "t_capture_host_mono_ns"),
            ("t_receive_mono_ns", "t_receive_host_mono_ns"),
            ("t_write_mono_ns", "t_write_host_mono_ns"),
        ):
            v = r.get(src_field)
            if isinstance(v, int) and not isinstance(v, bool):
                r[host_field] = v
        r["clock_mapped"] = True
    return r


def load_calibration_from_jsonl(path: str | Path) -> ClockCalibration:
    """Fit a calibration from all successful exchange records in a TimeSync JSONL log."""
    exchanges: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("type") == "exchange" and rec.get("ok"):
            exchanges.append(rec)
    if not exchanges:
        raise DistributedError(f"no successful timesync exchanges in {path}")
    return fit_clock_calibration(exchanges)


def _load_calibration_from_source(calibration: Any, session: dict[str, Any], calibration_json: Optional[str | Path]) -> Optional[ClockCalibration]:
    if isinstance(calibration, ClockCalibration):
        return calibration
    if isinstance(calibration, dict) and "offset_ns" in calibration:
        return ClockCalibration.from_dict(calibration)
    if calibration_json is not None:
        data = _read_json(Path(calibration_json))
        if "exchanges" in data:
            return fit_clock_calibration(data["exchanges"])
        if "type" in data and data.get("type") == "calibration":
            return ClockCalibration.from_dict(data)
        if "offset_ns" in data:
            return ClockCalibration.from_dict(data)
        if isinstance(data, dict) and "calibrations" in data and data["calibrations"]:
            return ClockCalibration.from_dict(data["calibrations"][-1])
    tc = session.get("timesync_calibration")
    if isinstance(tc, dict) and "offset_ns" in tc:
        return ClockCalibration.from_dict(tc)
    # optional saved exchanges in session
    ex = session.get("timesync_exchanges")
    if isinstance(ex, list) and ex:
        try:
            return fit_clock_calibration(ex)
        except Exception:
            pass
    return None


def _copy_camera_with_mapping(
    src_dir: Path,
    dst_dir: Path,
    cal: Optional[ClockCalibration],
    source_host: str,
) -> dict[str, Any]:
    """Copy camera_<name> dir; rewrite frames.jsonl with unified/host timestamps."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    idx_src = src_dir / "frames.jsonl"
    frames = _read_jsonl(idx_src)
    mapped_frames = []
    bytes_total = 0
    for rec in frames:
        r = _map_camera_frame_record(rec, cal, source_host=source_host)
        mapped_frames.append(r)
        fn = rec.get("filename")
        if fn:
            src_img = src_dir / fn
            dst_img = dst_dir / fn
            if src_img.is_file():
                dst_img.parent.mkdir(parents=True, exist_ok=True)
                if not dst_img.exists():
                    shutil.copy2(src_img, dst_img)
                bytes_total += dst_img.stat().st_size
    _write_jsonl(dst_dir / "frames.jsonl", mapped_frames)
    return {
        "frames": len(mapped_frames),
        "bytes_written": bytes_total,
        "capture_dropped_sum": sum(int(r.get("dropped_since_prev", 0) or 0) for r in mapped_frames),
        "source_host": source_host,
    }


def merge_distributed_episode(
    windows_raw_dir: str | Path,
    jetson_raw_dir: str | Path,
    merged_dir: str | Path,
    *,
    calibration: Any = None,
    calibration_json: Optional[str | Path] = None,
    validator_cfg: Optional[ValidatorConfig] = None,
    run_validator: bool = True,
) -> dict[str, Any]:
    """Merge Windows external-camera raw session + pulled Jetson raw episode into one episode.

    This reuses the existing ``nosd-real-robot/1`` episode layout: ``meta.json``, ``COMPLETE``,
    ``robot_state.jsonl``, ``actions.jsonl``, ``events.jsonl`` and ``camera_<name>/``.
    Raw host monotonic timestamps are kept in ``*_host_mono_ns``; unified ``*_mono_ns`` fields
    are on the Windows reference clock.  Session-ID mismatch, missing/incomplete files,
    missing clock calibration, device errors or non-completed sides mark the merged episode
    ``status="error"`` so it is never accepted as a valid training demonstration.
    """
    wdir = Path(windows_raw_dir)
    jdir = Path(jetson_raw_dir)
    mdir = Path(merged_dir)
    if mdir.exists() and any(mdir.iterdir()):
        raise DistributedError(f"merged directory already exists and is non-empty: {mdir}")
    mdir.mkdir(parents=True, exist_ok=True)

    checks: list[dict[str, Any]] = []
    abnormal: list[str] = []

    def add_check(name: str, ok: bool, detail: Any = None, *, critical: bool = True) -> bool:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok and critical:
            abnormal.append(f"{name}:{detail}" if detail is not None else name)
        return bool(ok)

    w_session_path = wdir / "session.json"
    w_session = _read_json(w_session_path) if w_session_path.exists() else {}
    add_check("windows_session_present", bool(w_session), str(w_session_path))
    j_session = {}
    for cand in (jdir / "service_session.json", jdir / "session.json"):
        if cand.exists():
            try:
                j_session = _read_json(cand)
                break
            except Exception:
                pass
    add_check("jetson_service_session_present", bool(j_session), "service_session.json")

    session_id = w_session.get("session_id") or j_session.get("session_id")
    episode_id = w_session.get("episode_id") or j_session.get("episode_id") or mdir.name
    if session_id:
        add_check(
            "session_id_match",
            str(w_session.get("session_id")) == str(j_session.get("session_id")),
            f"windows={w_session.get('session_id')} jetson={j_session.get('session_id')}",
        )
        add_check(
            "episode_id_match",
            str(w_session.get("episode_id")) == str(j_session.get("episode_id")),
            f"windows={w_session.get('episode_id')} jetson={j_session.get('episode_id')}",
        )
    else:
        add_check("session_id_present", False, "no session ID in either side")

    # Windows side status
    w_state = w_session.get("state")
    j_meta_path = jdir / "meta.json"
    j_meta = _read_json(j_meta_path) if j_meta_path.exists() else {}
    j_meta_status = j_meta.get("status")
    w_aborted = bool(w_session.get("aborted") or w_state == "aborted")
    j_aborted = bool(j_session.get("aborted") or j_session.get("state") == "aborted" or j_meta.get("manual_abort") or j_meta_status == "aborted")
    aborted_flag = bool(w_aborted or j_aborted)
    add_check("windows_session_stopped", w_state in ("stopped", "aborted"), w_state)
    if not aborted_flag:
        add_check("windows_session_not_aborted", not w_aborted, w_session.get("aborted"))
    if w_session.get("error"):
        add_check("windows_session_error_free", False, w_session.get("error"))

    # Jetson side status / completeness
    add_check("jetson_meta_present", bool(j_meta), str(j_meta_path))
    add_check("jetson_complete_marker_present", (jdir / "COMPLETE").exists(), "COMPLETE")
    j_state = j_session.get("state")
    add_check("jetson_session_stopped", j_state in ("stopped", "aborted"), j_state)
    if aborted_flag:
        add_check("aborted_sides_consistent", w_aborted and j_aborted, f"windows_aborted={w_aborted} jetson_aborted={j_aborted}")
        add_check("jetson_aborted_status", j_meta_status == "aborted" and bool(j_meta.get("manual_abort")), f"status={j_meta_status} manual_abort={j_meta.get('manual_abort')}")
    else:
        add_check("jetson_meta_completed", j_meta_status == "completed", j_meta_status)
        add_check("jetson_not_manual_aborted", not bool(j_meta.get("manual_abort")), j_meta.get("manual_abort"))
    if j_session.get("error"):
        add_check("jetson_session_error_free", False, j_session.get("error"))

    # required raw streams
    j_state_path = jdir / "robot_state.jsonl"
    j_actions_path = jdir / "actions.jsonl"
    j_events_path = jdir / "events.jsonl"
    for p, name in (
        (j_state_path, "jetson_robot_state_file"),
        (j_actions_path, "jetson_actions_file"),
        (j_events_path, "jetson_events_file"),
    ):
        add_check(name + "_present", p.is_file(), p.name)

    # calibration
    cal = _load_calibration_from_source(calibration, w_session, calibration_json)
    add_check("timesync_calibration_present", cal is not None, "required for Jetson->Windows timestamp mapping")
    if cal is not None and session_id:
        add_check("calibration_server_id_match", (not j_session.get("server_id")) or (cal.server_id == j_session.get("server_id")), f"{cal.server_id} vs {j_session.get('server_id')}", critical=False)

    # copy cameras and map timestamps
    camera_sources: list[tuple[str, Path, Optional[ClockCalibration], str]] = []
    if wdir.is_dir():
        for d in sorted(wdir.glob("camera_*")):
            if d.is_dir():
                camera_sources.append((d.name[len("camera_") :], d, None, "windows"))
    if jdir.is_dir():
        for d in sorted(jdir.glob("camera_*")):
            if d.is_dir():
                camera_sources.append((d.name[len("camera_") :], d, cal, "jetson"))
    # check duplicates / required cameras
    names_seen = [c[0] for c in camera_sources]
    add_check("no_duplicate_camera_names", len(names_seen) == len(set(names_seen)), names_seen)
    roles = {}
    roles.update(DEFAULT_CAMERA_ROLES)
    roles.update(w_session.get("camera_roles") or {})
    for role_name in ("external_a", "external_b", "wrist"):
        if role_name in ("external_a", "external_b"):
            present = any((wdir / f"camera_{role_name}" / "frames.jsonl").is_file() for _ in [0])
        else:
            present = any((jdir / f"camera_{role_name}" / "frames.jsonl").is_file() for _ in [0])
        add_check(f"required_camera_{role_name}", present, role_name)

    camera_stats: dict[str, Any] = {}
    camera_meta: list[dict[str, Any]] = []
    w_cam_cfgs = {c.get("name"): c for c in (w_session.get("camera_configs") or []) if isinstance(c, dict)}
    j_cam_cfgs = {c.get("name"): c for c in (j_meta.get("cameras") or []) if isinstance(c, dict)}
    roles_by_camera = dict(roles)

    def _camera_meta(name: str) -> dict[str, Any]:
        if name in w_cam_cfgs:
            m = dict(w_cam_cfgs[name])
            m["position_label"] = roles_by_camera.get(name, m.get("position_label", "unlabeled"))
            m["role"] = roles_by_camera.get(name)
            return m
        if name in j_cam_cfgs:
            m = dict(j_cam_cfgs[name])
            m["position_label"] = roles_by_camera.get(name, m.get("position_label", "unlabeled"))
            m["role"] = roles_by_camera.get(name)
            return m
        return {"name": name, "role": roles_by_camera.get(name), "width": None, "height": None, "fps": None}

    for name, src_dir, c_cal, host in camera_sources:
        if host == "jetson" and c_cal is None:
            # cannot map; copy raw index with identity mapping but episode is already abnormal
            add_check(f"camera_{name}_mapped", False, "missing calibration")
        st = _copy_camera_with_mapping(src_dir, mdir / f"camera_{name}", c_cal, host)
        # keep original writer drop info from session if available
        writer_info = {}
        if host == "windows":
            writer_info = (w_session.get("writers") or {}).get(name) or {}
        else:
            writer_info = (((j_meta.get("counts") or {}).get("cameras") or {}).get(name)) or {}
        queue_dropped = int(writer_info.get("frames_queue_dropped", 0) or 0)
        write_errors = list(writer_info.get("write_errors") or [])
        camera_stats[name] = {
            "camera_name": name,
            "frames_written": st["frames"],
            "frames_queue_dropped": queue_dropped,
            "capture_dropped_sum": st["capture_dropped_sum"],
            "bytes_written": st["bytes_written"],
            "write_errors": write_errors,
            "source_host": host,
        }
        camera_meta.append(_camera_meta(name))

    # map robot states / actions / events
    states_raw = _read_jsonl(j_state_path)
    states: list[dict[str, Any]] = []
    for rec in states_raw:
        r = dict(rec)
        if cal is not None:
            _map_mono_fields(r, cal, ("t_mono_ns",))
            if isinstance(r.get("t_wall_ns"), int):
                r["t_wall_host_ns"] = r["t_wall_ns"]
        r["source_host"] = "jetson"
        states.append(r)
    actions_raw = _read_jsonl(j_actions_path)
    actions: list[dict[str, Any]] = []
    for rec in actions_raw:
        r = _map_action_record(rec, cal) if cal is not None else dict(rec)
        actions.append(r)
    events_raw = _read_jsonl(j_events_path)
    events: list[dict[str, Any]] = []
    for rec in events_raw:
        r = _map_event_record(rec, cal) if cal is not None else dict(rec)
        events.append(r)
    # add Windows lifecycle events (Windows reference clock)
    if w_session.get("windows_started_mono_ns") is not None:
        events.append(
            {
                "t_mono_ns": int(w_session["windows_started_mono_ns"]),
                "t_wall_ns": int(w_session.get("windows_started_wall_ns") or 0),
                "type": "windows_recording_started",
                "source_host": "windows",
                "session_id": session_id,
                "episode_id": episode_id,
            }
        )
    if w_session.get("windows_stopped_mono_ns") is not None:
        events.append(
            {
                "t_mono_ns": int(w_session["windows_stopped_mono_ns"]),
                "t_wall_ns": int(w_session.get("windows_stopped_wall_ns") or 0),
                "type": "windows_recording_stopped",
                "source_host": "windows",
                "session_id": session_id,
                "episode_id": episode_id,
                "aborted": bool(w_session.get("aborted")),
                "state": w_session.get("state"),
            }
        )
    events.sort(key=lambda e: int(e.get("t_mono_ns") or 0))

    _write_jsonl(mdir / "robot_state.jsonl", states)
    _write_jsonl(mdir / "actions.jsonl", actions)

    # status resolution
    if abnormal:
        status = "error"
        final_success = None
        error_text = "; ".join(abnormal)
        manual_abort = True
    elif aborted_flag:
        status = "aborted"
        final_success = None
        error_text = None
        manual_abort = True
    elif j_meta_status == "completed" and w_state == "stopped":
        status = "completed"
        final_success = j_meta.get("success")
        error_text = None
        manual_abort = False
    else:
        status = "error"
        final_success = None
        error_text = "unresolved_session_state"
        manual_abort = True

    now_mono, now_wall = now_ns()
    events.append(
        {
            "t_mono_ns": now_mono,
            "t_wall_ns": now_wall,
            "type": "distributed_merge_finalized",
            "source_host": "windows",
            "status": status,
            "error": error_text,
            "abnormal_reasons": list(abnormal),
        }
    )
    _write_jsonl(mdir / "events.jsonl", events)

    # times
    w_start = w_session.get("windows_started_mono_ns")
    w_end = w_session.get("windows_stopped_mono_ns") or w_session.get("windows_finalized_mono_ns")
    j_start_client = cal.server_to_client_int(int(j_session["started_mono_ns"])) if (cal and isinstance(j_session.get("started_mono_ns"), int)) else None
    j_end_client = cal.server_to_client_int(int(j_session["stopped_mono_ns"])) if (cal and isinstance(j_session.get("stopped_mono_ns"), int)) else None
    starts = [int(x) for x in (w_start, j_start_client) if isinstance(x, (int, float))]
    ends = [int(x) for x in (w_end, j_end_client) if isinstance(x, (int, float))]
    created_mono = min(starts) if starts else (int(j_meta.get("created_mono_ns") or now_mono))
    created_wall = int(w_session.get("windows_started_wall_ns") or j_meta.get("created_wall_ns") or now_wall)
    ended_mono = max(ends) if ends else now_mono
    ended_wall = int(w_session.get("windows_stopped_wall_ns") or j_meta.get("ended_wall_ns") or now_wall)

    # counts consistent with actual files
    action_dispatched = sum(1 for a in actions if a.get("dispatched"))
    action_rejected = sum(1 for a in actions if not a.get("accepted", False))
    safety_types = {"safety_violation", "safety_stop", "action_rejected", "aborted", "state_read_error", "camera_error", "episode_error"}
    safety_events = sum(1 for e in events if e.get("type") in safety_types)
    counts = {
        "state_samples": len(states),
        "action_requests": len(actions),
        "actions_dispatched": action_dispatched,
        "actions_rejected": action_rejected,
        "events": len(events),
        "safety_events": safety_events,
        "cameras": camera_stats,
    }
    # config version for merged snapshot
    combined_snapshot = {
        "windows": {"camera_configs": w_session.get("camera_configs"), "camera_roles": w_session.get("camera_roles")},
        "jetson": j_meta.get("config_snapshot"),
    }
    config_version = hashlib.sha256(json.dumps(combined_snapshot, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    meta: dict[str, Any] = {
        "schema_version": "nosd-real-robot/1",
        "episode_id": episode_id,
        "task_id": w_session.get("task_id") or j_meta.get("task_id"),
        "instruction": w_session.get("instruction") or j_meta.get("instruction"),
        "operator": w_session.get("operator") or j_meta.get("operator") or "",
        "notes": w_session.get("notes") or j_meta.get("notes") or "",
        "created_mono_ns": int(created_mono),
        "created_wall_ns": int(created_wall),
        "created_iso": wall_ns_to_iso(int(created_wall)),
        "software_version": __version__,
        "git_commit": repo_git_commit(),
        "config_version": config_version,
        "config_snapshot": combined_snapshot,
        "hostname": j_meta.get("hostname") or platform.node(),
        "platform": j_meta.get("platform") or platform.platform(),
        "python": j_meta.get("python") or platform.python_version(),
        "dry_run": bool(j_meta.get("dry_run", True)),
        "write_enabled": bool(j_meta.get("write_enabled", False)),
        "safety_profile": j_meta.get("safety_profile") or {},
        "cameras": camera_meta,
        "camera_roles": {cam: roles_by_camera.get(cam) for cam in sorted(camera_stats)},
        "recorder": j_meta.get("recorder") or {},
        "teleop": j_meta.get("teleop") or {},
        "state_target_hz": j_meta.get("state_target_hz"),
        "status": status,
        "ended_mono_ns": int(ended_mono),
        "ended_wall_ns": int(ended_wall),
        "ended_iso": wall_ns_to_iso(int(ended_wall)),
        "duration_s": (int(ended_mono) - int(created_mono)) / 1e9,
        "stop_reason": "distributed_" + str(w_session.get("stop_reason") or j_meta.get("stop_reason") or status),
        "manual_abort": bool(manual_abort),
        "success": final_success,
        "success_marked_mono_ns": None,
        "counts": counts,
        "error": error_text,
        "merged_from": {"windows_raw": str(wdir), "jetson_raw": str(jdir)},
        "distributed": {
            "schema_version": DISTRIBUTED_SCHEMA,
            "session_id": session_id,
            "episode_id": episode_id,
            "windows": {
                "state": w_state,
                "windows_started_mono_ns": w_start,
                "windows_stopped_mono_ns": w_end,
                "windows_stopped_wall_ns": w_session.get("windows_stopped_wall_ns"),
                "windows_finalized_mono_ns": w_session.get("windows_finalized_mono_ns"),
                "hostname": w_session.get("windows_host"),
                "aborted": bool(w_session.get("aborted")),
            },
            "jetson": {
                "server_id": j_session.get("server_id"),
                "state": j_state,
                "started_mono_ns_host": j_session.get("started_mono_ns"),
                "stopped_mono_ns_host": j_session.get("stopped_mono_ns"),
                "started_mono_ns_windows": j_start_client,
                "stopped_mono_ns_windows": j_end_client,
                "status": j_meta_status,
                "success": j_meta.get("success"),
                "windows_started_mono_ns_host": j_session.get("windows_started_mono_ns"),
                "windows_stopped_mono_ns_host": j_session.get("windows_stopped_mono_ns"),
            },
            "timesync_calibration": cal.to_dict() if cal else None,
            "checks": checks,
            "abnormal_reasons": list(abnormal),
            "clock_domain": "windows_reference_monotonic",
        },
        "extra": {"distributed": {"session_id": session_id, "episode_id": episode_id}},
    }
    _atomic_write_json(mdir / "meta.json", meta)
    complete = {
        "schema_version": "nosd-real-robot/1",
        "episode_id": episode_id,
        "status": status,
        "success": final_success,
        "manual_abort": bool(manual_abort),
        "error": error_text,
        "ended_mono_ns": int(ended_mono),
        "ended_wall_ns": int(ended_wall),
    }
    _atomic_write_json(mdir / "COMPLETE", complete)

    report: dict[str, Any] = {
        "session_id": session_id,
        "episode_id": episode_id,
        "merged_dir": str(mdir),
        "status": status,
        "success": final_success,
        "manual_abort": bool(manual_abort),
        "abnormal_reasons": list(abnormal),
        "checks": checks,
        "counts": counts,
        "times": {
            "windows_start_mono_ns": w_start,
            "windows_end_mono_ns": w_end,
            "jetson_start_windows_mono_ns": j_start_client,
            "jetson_end_windows_mono_ns": j_end_client,
            "created_mono_ns": int(created_mono),
            "ended_mono_ns": int(ended_mono),
            "duration_s": (int(ended_mono) - int(created_mono)) / 1e9,
        },
        "camera_roles": meta["camera_roles"],
        "timesync_calibration": cal.to_dict() if cal else None,
        "validation": None,
        "valid_demonstration": None,
    }
    if run_validator:
        vc = validator_cfg or ValidatorConfig()
        rep = DatasetValidator(vc).validate_episode(mdir)
        report["validation"] = {
            "valid_demonstration": rep.valid_demonstration,
            "errors": [{"code": e.code, "message": e.message} for e in rep.errors],
            "warnings": [{"code": w.code, "message": w.message} for w in rep.warnings],
            "metrics": rep.metrics,
            "demo_invalid_reasons": rep.demo_invalid_reasons,
        }
        report["valid_demonstration"] = rep.valid_demonstration
    _atomic_write_json(mdir / "merge_report.json", report)
    return report


# --------------------------------------------------------------------------- Windows distributed session recorder
class DistributedSessionRecorder:
    """Windows-side coordinator: raw external-camera writers + Jetson handshake + auto pull/merge."""

    def __init__(
        self,
        windows_root: str | Path,
        client: DistributedJetsonClient,
        camera_cfgs: list[CameraConfig],
        *,
        camera_roles: Optional[dict[str, str]] = None,
        operator: str = "",
        notes: str = "",
        calibration_provider: Optional[Callable[[], Optional[ClockCalibration]]] = None,
        validator_cfg: Optional[ValidatorConfig] = None,
        episodes_dir: Optional[str | Path] = None,
    ) -> None:
        self.windows_root = Path(windows_root)
        self.windows_root.mkdir(parents=True, exist_ok=True)
        self.client = client
        self.camera_cfgs = list(camera_cfgs)
        self.camera_roles = dict(DEFAULT_CAMERA_ROLES)
        if camera_roles:
            self.camera_roles.update(camera_roles)
        self.operator = operator
        self.notes = notes
        self.calibration_provider = calibration_provider
        self.validator_cfg = validator_cfg
        self.episodes_dir = Path(episodes_dir) if episodes_dir else (self.windows_root / "episodes")
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._active = False
        self._session: Optional[dict[str, Any]] = None
        self._writers: dict[str, Any] = {}

    @property
    def active(self) -> bool:
        return bool(self._active)

    def session(self) -> Optional[dict[str, Any]]:
        with self._lock:
            return json.loads(json.dumps(self._session)) if self._session else None

    def _raw_dir(self, session: dict[str, Any]) -> Path:
        return self.windows_root / "sessions" / session["session_id"] / session["episode_id"]

    def _save_session(self, session: dict[str, Any]) -> None:
        raw_dir = self._raw_dir(session)
        raw_dir.mkdir(parents=True, exist_ok=True)
        session["updated_mono_ns"] = time.monotonic_ns()
        _atomic_write_json(raw_dir / "session.json", session)

    def _current_calibration(self) -> Optional[ClockCalibration]:
        cal = None
        if self.calibration_provider is not None:
            try:
                cal = self.calibration_provider()
            except Exception:
                cal = None
        if cal is None and self.client is not None:
            try:
                cal = self.client.timesync.latest_calibration
            except Exception:
                cal = None
        return cal

    def prepare(
        self,
        task_id: str,
        instruction: str,
        *,
        episode_id: Optional[str] = None,
        session_id: Optional[str] = None,
        operator: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._session and self._session.get("state") in ("prepared", "recording"):
                raise DistributedError("session already prepared/recording")
            session_id = session_id or ("sess_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
            session_id = _require_safe_id(session_id, "session_id")
            if episode_id is None:
                slug = re.sub(r"[^A-Za-z0-9_-]+", "-", str(task_id)).strip("-")[:40] or "task"
                episode_id = f"ep_{time.strftime('%Y%m%d_%H%M%S')}_{slug}_{uuid.uuid4().hex[:6]}"
            episode_id = _require_safe_id(episode_id, "episode_id")
            op = self.operator if operator is None else operator
            nt = self.notes if notes is None else notes
            ack = self.client.prepare(
                session_id=session_id,
                episode_id=episode_id,
                task_id=task_id,
                instruction=instruction,
                operator=op,
                notes=nt,
                windows_host=socket.gethostname(),
            )
            mono, wall = now_ns()
            cal = self._current_calibration()
            session = {
                "schema_version": DISTRIBUTED_SCHEMA,
                "session_id": session_id,
                "episode_id": episode_id,
                "task_id": str(task_id),
                "instruction": str(instruction),
                "operator": op,
                "notes": nt,
                "state": "prepared",
                "created_mono_ns": mono,
                "created_wall_ns": wall,
                "windows_host": socket.gethostname(),
                "windows_platform": platform.platform(),
                "windows_client_id": self.client.client_id,
                "camera_configs": [c.to_dict() for c in self.camera_cfgs],
                "camera_roles": dict(self.camera_roles),
                "windows_started_mono_ns": None,
                "windows_started_wall_ns": None,
                "windows_stopped_mono_ns": None,
                "windows_stopped_wall_ns": None,
                "windows_finalized_mono_ns": None,
                "aborted": False,
                "stop_reason": None,
                "success_marked": None,
                "success_marked_note": "",
                "error": None,
                "writers": {},
                "jetson_prepare_ack": ack,
                "jetson_start_ack": None,
                "jetson_stop_ack": None,
                "timesync_calibration": cal.to_dict() if cal else None,
            }
            self._session = session
            self._save_session(session)
            return session

    def start(self) -> dict[str, Any]:
        with self._lock:
            s = self._session
            if not s or s.get("state") != "prepared":
                raise DistributedError("no prepared session")
            try:
                ack = self.client.start(s["session_id"], s["episode_id"])
            except Exception as exc:
                s["state"] = "error"
                s["error"] = f"jetson_start_failed:{type(exc).__name__}: {exc}"
                self._save_session(s)
                raise DistributedError(s["error"]) from exc
            raw_dir = self._raw_dir(s)
            raw_dir.mkdir(parents=True, exist_ok=True)
            writers: dict[str, Any] = {}
            try:
                from .cameras import CameraFrameWriter

                for cfg in self.camera_cfgs:
                    w = CameraFrameWriter(raw_dir / f"camera_{cfg.name}", cfg, queue_size=cfg.queue_size, flush_interval_s=0.5)
                    w.start()
                    writers[cfg.name] = w
            except Exception as exc:
                for w in writers.values():
                    try:
                        w.close()
                    except Exception:
                        pass
                try:
                    self.client.stop(s["session_id"], s["episode_id"], aborted=True, reason="windows_camera_start_failed")
                except Exception:
                    pass
                s["state"] = "error"
                s["error"] = f"windows_writer_start_failed:{type(exc).__name__}: {exc}"
                self._save_session(s)
                raise DistributedError(s["error"]) from exc
            self._writers = writers
            mono, wall = now_ns()
            s["state"] = "recording"
            s["windows_started_mono_ns"] = mono
            s["windows_started_wall_ns"] = wall
            self._active = True
            s["jetson_start_ack"] = ack
            cal = self._current_calibration()
            if cal is not None:
                s["timesync_calibration"] = cal.to_dict()
            self._save_session(s)
            try:
                conf = self.client.confirm_start(s["session_id"], s["episode_id"], mono, wall)
                s["jetson_confirm_start_ack"] = conf
                self._save_session(s)
            except Exception as exc:
                s["error"] = f"confirm_start_failed:{type(exc).__name__}: {exc}"
                # do not lose raw recording; mark abnormal but keep active until stop
                self._save_session(s)
            return s

    def submit_frame(self, frame: Any) -> bool:
        # Called from the camera capture thread: never wait on the recorder lock, which is
        # held across Jetson network handshakes (start/mark_success/stop). Blocking here stalls
        # cap.read() and creates a startup/interaction frame gap.
        if not self._active:
            return False
        w = self._writers.get(frame.camera_name)
        if w is None:
            return False
        s = self._session
        started = s.get("windows_started_mono_ns") if s else None
        t_capture = getattr(frame, "t_capture_mono_ns", None)
        if started is not None and isinstance(t_capture, int) and t_capture < started:
            return False
        return bool(w.submit(frame))

    def mark_success(self, value: Optional[bool], note: str = "") -> dict[str, Any]:
        with self._lock:
            s = self._session
            if not s or s.get("state") not in ("recording", "prepared"):
                raise DistributedError("no active/prepared session for mark_success")
            ack = self.client.mark_success(s["session_id"], s["episode_id"], value, note=note)
            s["success_marked"] = None if value is None else bool(value)
            s["success_marked_note"] = str(note)
            if self._active:
                self._save_session(s)
            return ack

    def stop(self, *, aborted: bool = False, reason: Optional[str] = None, merge: bool = True) -> dict[str, Any]:
        with self._lock:
            s = self._session
            if not s:
                raise DistributedError("no session")
            if s.get("state") not in ("recording",):
                raise DistributedError(f"session not recording: {s.get('state')}")
            stop_requested_mono, stop_requested_wall = now_ns()
            self._active = False
            remote_error = None
            stop_ack: Optional[dict[str, Any]] = None
            try:
                stop_ack = self.client.stop(s["session_id"], s["episode_id"], aborted=aborted, reason=reason)
            except Exception as exc:
                remote_error = f"{type(exc).__name__}: {exc}"
            # stop and drain local camera writers regardless of remote result
            writer_stats: dict[str, Any] = {}
            for name, w in self._writers.items():
                try:
                    writer_stats[name] = w.close()
                except Exception as exc:
                    writer_stats[name] = {"camera_name": name, "close_error": f"{type(exc).__name__}: {exc}"}
            self._writers = {}
            finalized_mono, finalized_wall = now_ns()
            s["windows_stopped_mono_ns"] = stop_requested_mono
            s["windows_stopped_wall_ns"] = stop_requested_wall
            s["windows_finalized_mono_ns"] = finalized_mono
            s["writers"] = writer_stats
            s["stop_reason"] = reason or ("manual_abort" if aborted else "operator_stop")
            s["aborted"] = bool(aborted or (stop_ack or {}).get("manual_abort"))
            s["jetson_stop_ack"] = stop_ack
            if remote_error:
                s["state"] = "abnormal"
                s["error"] = f"jetson_stop_failed:{remote_error}"
            elif aborted or s["aborted"]:
                s["state"] = "aborted"
            else:
                s["state"] = "stopped"
            cal = self._current_calibration()
            if cal is not None:
                s["timesync_calibration"] = cal.to_dict()
            self._save_session(s)
            if not remote_error:
                try:
                    conf = self.client.confirm_stop(
                        s["session_id"], s["episode_id"], stop_requested_mono, stop_requested_wall
                    )
                    s["jetson_confirm_stop_ack"] = conf
                    self._save_session(s)
                except Exception as exc:
                    s["error"] = f"confirm_stop_failed:{type(exc).__name__}: {exc}"
                    self._save_session(s)
            result: dict[str, Any] = {
                "session": s,
                "remote_error": remote_error,
                "stop_ack": stop_ack,
                "merge": None,
                "pulled": None,
                "validation": None,
            }
            if remote_error:
                return result
            if merge:
                try:
                    result.update(self._pull_and_merge_locked(s))
                except Exception as exc:
                    s["error"] = f"pull_merge_failed:{type(exc).__name__}: {exc}"
                    if s.get("state") == "stopped":
                        s["state"] = "abnormal"
                    self._save_session(s)
                    result["merge_error"] = s["error"]
            return result

    def _pull_and_merge_locked(self, s: dict[str, Any]) -> dict[str, Any]:
        raw_dir = self._raw_dir(s)
        pulled_dir = raw_dir / "jetson_raw"
        if pulled_dir.exists():
            shutil.rmtree(pulled_dir)
        pulled = self.client.pull_episode(s["session_id"], s["episode_id"], pulled_dir)
        s["pulled_files"] = len(pulled.get("files", []))
        s["pulled_bytes"] = pulled.get("total_bytes")
        self._save_session(s)
        cal = self._current_calibration()
        if cal is not None:
            s["timesync_calibration"] = cal.to_dict()
            cal_payload = cal.to_dict()
        else:
            cal_payload = s.get("timesync_calibration")
        merged_dir = self.episodes_dir / s["episode_id"]
        report = merge_distributed_episode(
            raw_dir,
            pulled_dir,
            merged_dir,
            calibration=cal_payload,
            validator_cfg=self.validator_cfg,
        )
        s["merge_report_path"] = str(merged_dir / "merge_report.json")
        s["merged_dir"] = str(merged_dir)
        s["merge_status"] = report.get("status")
        s["merge_valid_demonstration"] = report.get("valid_demonstration")
        self._save_session(s)
        return {"pulled": pulled, "merge": report, "validation": report.get("validation")}

    def retry_pull_and_merge(self) -> dict[str, Any]:
        """Re-attempt Jetson stop (if needed), pull and merge for the last session."""
        with self._lock:
            s = self._session
            if not s:
                raise DistributedError("no session")
            if self._active:
                raise DistributedError("recording active")
            if s.get("state") in ("prepared",):
                raise DistributedError("session was never started")
            raw_dir = self._raw_dir(s)
            if not (raw_dir / "session.json").is_file():
                raise DistributedError("raw windows session metadata not found")
            if s.get("state") == "abnormal" or str(s.get("error") or "").startswith("jetson_stop_failed"):
                # Best-effort recovery handshake: ask Jetson to stop/idempotently confirm.
                try:
                    ack = self.client.stop(s["session_id"], s["episode_id"], aborted=True, reason="recovered_stop")
                    s["jetson_stop_ack"] = ack
                    s["aborted"] = True
                    s["state"] = "aborted"
                    s["error"] = None
                    self._save_session(s)
                except Exception as exc:
                    s["error"] = f"retry_stop_failed:{type(exc).__name__}: {exc}"
                    self._save_session(s)
                    raise DistributedError(s["error"]) from exc
            if s.get("state") == "recording":
                raise DistributedError("session still recording; stop first")
            return self._pull_and_merge_locked(s)


def pull_and_merge_cli_helper(
    windows_raw_dir: str | Path,
    jetson_raw_dir: str | Path,
    merged_dir: str | Path,
    *,
    calibration_json: Optional[str | Path] = None,
    sync_log: Optional[str | Path] = None,
    validator_cfg: Optional[ValidatorConfig] = None,
) -> dict[str, Any]:
    cal: Optional[ClockCalibration] = None
    if calibration_json:
        cal = _load_calibration_from_source(None, {}, calibration_json)
    elif sync_log:
        cal = load_calibration_from_jsonl(sync_log)
    return merge_distributed_episode(
        windows_raw_dir,
        jetson_raw_dir,
        merged_dir,
        calibration=cal,
        calibration_json=calibration_json,
        validator_cfg=validator_cfg,
    )
