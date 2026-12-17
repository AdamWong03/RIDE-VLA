"""Windows-side unified host runtime and three-camera local web UI.

Responsibilities on Windows (see docs/real_robot/distributed_architecture.md):
* capture external_a (nominal scene) and external_b (perturbed scene) through
  CameraInterface/CameraStream (Windows OpenCV backend or synthetic in tests);
* proxy the Jetson wrist preview and status for display;
* run periodic TimeSync calibration and the DistributedSessionRecorder lifecycle;
* expose a local-only unified operation page for preview, camera identity/orientation,
  task/instruction selection, episode control, success/failure marking, log fetch and merge.

The Windows UI never sends motion commands.  There is no motion endpoint; robot safety and
control stay on the Jetson local layer.  Episode control does not require robot motion
enablement.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.parse
import uuid
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

from .cameras import CameraFrame, CameraSource, CameraStream
from .config import AppConfig, CameraConfig, ValidatorConfig
from .distributed import DistributedError, DistributedJetsonClient, DistributedSessionRecorder
from .netlink import JsonLineClient, LinkError
from .recorder import _atomic_write_json
from .timesync import ClockCalibration, TimeSyncClient
from .types import now_ns, wall_ns_to_iso
from .version import __version__, repo_git_commit


class WindowsHostRuntime:
    """Non-motion Windows camera host + distributed session manager."""

    def __init__(
        self,
        cfg: AppConfig,
        client: DistributedJetsonClient,
        *,
        windows_root: str | Path = "runs/real_robot/windows",
        camera_sources: Optional[dict[str, CameraSource]] = None,
        source_factory: Optional[Callable[[CameraConfig], Optional[CameraSource]]] = None,
        device_lister: Optional[Callable[[], dict[str, Any]]] = None,
        operator: str = "",
        notes: str = "",
        sync_interval_s: float = 5.0,
        sync_samples_per_round: int = 8,
        status_interval_s: float = 1.0,
        preview_interval_s: float = 0.12,
        validator_cfg: Optional[ValidatorConfig] = None,
        local_config_path: Optional[str | Path] = None,
    ) -> None:
        self.cfg = cfg
        self.client = client
        self.windows_root = Path(windows_root)
        self.windows_root.mkdir(parents=True, exist_ok=True)
        self.operator = operator
        self.notes = notes
        self.validator_cfg = validator_cfg or cfg.validator
        self.source_factory = source_factory
        self.device_lister = device_lister
        self.sync_interval_s = float(sync_interval_s)
        self.sync_samples_per_round = int(sync_samples_per_round)
        self.status_interval_s = float(status_interval_s)
        self.preview_interval_s = float(preview_interval_s)
        self.local_config_path = Path(local_config_path) if local_config_path else (self.windows_root / "camera_assignments.local.json")
        self._external_names = ["external_a", "external_b"]
        # ensure the two external camera configs exist
        names = [c.name for c in cfg.cameras]
        for role in self._external_names:
            if role not in names:
                raise ValueError(f"Windows host configuration must define camera {role!r}; got {names}")
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._streams: dict[str, CameraStream] = {}
        self._cam_error: dict[str, Optional[str]] = {}
        self._cam_latest_frame: dict[str, Optional[CameraFrame]] = {}
        self._cam_latest_seq: dict[str, int] = {}
        self._jetson_status: Optional[dict[str, Any]] = None
        self._jetson_error: Optional[str] = None
        self._jetson_connected = False
        self._wrist_jpeg: Optional[bytes] = None
        self._wrist_seq = 0
        self._wrist_meta: dict[str, Any] = {}
        self._wrist_error: Optional[str] = None
        self._sync_rounds = 0
        self._sync_anomalies: list[dict[str, Any]] = []
        self._sync_last_round: Optional[dict[str, Any]] = None
        self._sync_started_mono_ns = time.monotonic_ns()
        self._sync_log_path = self.windows_root / "timesync.jsonl"
        self.client.timesync.log_path = self._sync_log_path
        self._devices_cache: Optional[dict[str, Any]] = None
        self._events: list[dict[str, Any]] = []
        self._load_local_assignments()
        self.recorder = DistributedSessionRecorder(
            self.windows_root,
            client,
            [cfg.camera_by_name(n) for n in self._external_names],
            operator=operator,
            notes=notes,
            calibration_provider=self.current_calibration,
            validator_cfg=self.validator_cfg,
        )
        self._started = False

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> "WindowsHostRuntime":
        if self._started:
            return self
        self._stop.clear()
        for name in self._external_names:
            self._start_camera_stream(name)
        self._start_thread("unified-status", self._status_loop)
        self._start_thread("unified-wrist-preview", self._wrist_preview_loop)
        self._start_thread("unified-timesync", self._timesync_loop)
        self._started = True
        self._add_event("windows_host_started", cameras=self._external_names)
        return self

    def _start_thread(self, name: str, fn: Callable[[], None]) -> None:
        t = threading.Thread(target=fn, name=name, daemon=True)
        self._threads.append(t)
        t.start()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=3.0)
        self._threads.clear()
        if self.recorder.active:
            try:
                self.recorder.stop(aborted=True, reason="windows_host_shutdown", merge=False)
            except Exception:
                pass
        for name in list(self._streams.keys()):
            self._stop_camera_stream(name)
        try:
            self.client.timesync.close()
        except Exception:
            pass
        try:
            self.client.close()
        except Exception:
            pass
        self._started = False

    # ------------------------------------------------------------------ events/hub
    def _add_event(self, event_type: str, **detail: Any) -> None:
        t_mono, t_wall = now_ns()
        rec = {"t_mono_ns": t_mono, "t_wall_ns": t_wall, "type": event_type}
        rec.update(detail)
        with self._lock:
            self._events.append(rec)
            del self._events[:-100]

    # ------------------------------------------------------------------ cameras
    def _cameras_local_assignments(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in self._external_names:
            c = self.cfg.camera_by_name(name)
            out[name] = {
                "name": name,
                "position_label": c.position_label,
                "source": c.source,
                "device_by_path": c.device_by_path,
                "width": c.width,
                "height": c.height,
                "fps": c.fps,
                "pixel_format": c.pixel_format,
                "fourcc": c.fourcc,
                "windows_device_id": c.windows_device_id,
                "windows_guid": c.windows_guid,
                "windows_index": c.windows_index,
                "windows_backend": c.windows_backend,
                "windows_expected_name": c.windows_expected_name,
                "rotate_deg": c.rotate_deg,
                "flip_h": c.flip_h,
                "flip_v": c.flip_v,
            }
        return out

    def _load_local_assignments(self) -> None:
        if not self.local_config_path.is_file():
            return
        try:
            data = json.loads(self.local_config_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        for i, cam in enumerate(self.cfg.cameras):
            if cam.name in data and isinstance(data[cam.name], dict):
                fields = {
                    k: v
                    for k, v in data[cam.name].items()
                    if k in CameraConfig.__dataclass_fields__ and k not in ("name", "source")
                }
                if fields:
                    self.cfg.cameras[i] = replace(cam, **fields)

    def _save_local_assignments(self) -> None:
        data = self._cameras_local_assignments()
        self.local_config_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(self.local_config_path, data)

    def _make_camera_stream(self, cfg: CameraConfig) -> CameraStream:
        src = None
        if self.source_factory is not None:
            src = self.source_factory(cfg)
        stream = CameraStream(
            cfg,
            source=src,
            on_frame=lambda frame, n=cfg.name: self._on_external_frame(n, frame),
            on_error=lambda msg, n=cfg.name: self._on_camera_error(n, msg),
        )
        return stream

    def _start_camera_stream(self, name: str) -> None:
        cam_cfg = self.cfg.camera_by_name(name)
        stream = self._make_camera_stream(cam_cfg)
        try:
            stream.start()
            with self._lock:
                self._streams[name] = stream
                self._cam_error[name] = None
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self._cam_error[name] = msg
            self._add_event("camera_error", camera=name, error=msg)

    def _stop_camera_stream(self, name: str) -> None:
        stream = self._streams.pop(name, None)
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass

    def _on_external_frame(self, camera_name: str, frame: CameraFrame) -> None:
        with self._lock:
            self._cam_latest_frame[camera_name] = frame
            self._cam_latest_seq[camera_name] = self._cam_latest_seq.get(camera_name, 0) + 1
        try:
            self.recorder.submit_frame(frame)
        except Exception:
            pass

    def _on_camera_error(self, camera_name: str, msg: str) -> None:
        with self._lock:
            self._cam_error[camera_name] = msg
        self._add_event("camera_error", camera=camera_name, error=msg)

    def assign_camera(self, role: str, payload: dict[str, Any]) -> dict[str, Any]:
        if role not in self._external_names:
            raise ValueError(f"role must be one of {self._external_names}")
        if self.recorder.active:
            raise RuntimeError("cannot reassign cameras while recording")
        cam = self.cfg.camera_by_name(role)
        data = payload.get("device") if isinstance(payload.get("device"), dict) else payload
        orient = payload.get("orientation") if isinstance(payload.get("orientation"), dict) else {}
        updates: dict[str, Any] = {}
        for k in ("windows_device_id", "windows_guid", "windows_index", "windows_backend", "windows_expected_name", "device_by_path", "position_label"):
            if k in data:
                updates[k] = int(data[k]) if k == "windows_index" and data[k] is not None else data[k]
        for k in ("rotate_deg", "flip_h", "flip_v"):
            if k in orient:
                updates[k] = int(orient[k]) if k == "rotate_deg" else bool(orient[k])
            elif k in data:
                updates[k] = int(data[k]) if k == "rotate_deg" else bool(data[k])
        # If only an OpenCV index was chosen in the UI, enrich from the latest probe cache
        # with GUID / DirectShow name when available (stable identity preferred).
        if updates.get("windows_index") is not None:
            # Explicit index selection replaces stale auto-enriched identity fields.
            updates.setdefault("windows_guid", None)
            updates.setdefault("windows_expected_name", None)
            cache = self._devices_cache or {}
            devices = cache.get("devices", []) or []
            names = [str(dev.get("directshow_name") or "") for dev in devices]
            for dev in devices:
                if dev.get("opencv_index") == updates["windows_index"]:
                    if dev.get("guid") and not data.get("windows_guid"):
                        updates["windows_guid"] = dev["guid"]
                    name = dev.get("directshow_name")
                    if name and not data.get("windows_expected_name") and names.count(str(name)) == 1:
                        updates["windows_expected_name"] = name
                    break
        new_cam = replace(cam, **updates)
        self._stop_camera_stream(role)
        for i, c in enumerate(self.cfg.cameras):
            if c.name == role:
                self.cfg.cameras[i] = new_cam
        self._start_camera_stream(role)
        self._save_local_assignments()
        self._add_event("camera_assigned", role=role, config=new_cam.to_dict())
        return {"role": role, "config": new_cam.to_dict(), "error": self._cam_error.get(role)}

    def list_devices(self, refresh: bool = False) -> dict[str, Any]:
        with self._lock:
            if self._devices_cache is not None and not refresh:
                return self._devices_cache
        if refresh and self.recorder.active:
            raise RuntimeError("cannot probe devices while recording")
        paused: list[str] = []
        if refresh:
            with self._lock:
                names = list(self._streams.keys())
            for name in names:
                self._stop_camera_stream(name)
                paused.append(name)
        try:
            if self.device_lister is not None:
                data = self.device_lister()
            else:
                from .windows_camera import probe_windows_cameras

                data = probe_windows_cameras(max_indices=6, test_modes=False)
        finally:
            for name in paused:
                self._start_camera_stream(name)
        with self._lock:
            self._devices_cache = data
        return data

    # ------------------------------------------------------------------ background loops
    def _status_loop(self) -> None:
        while not self._stop.is_set():
            try:
                st = self.client.status()
                with self._lock:
                    self._jetson_status = st
                    self._jetson_connected = True
                    self._jetson_error = None
            except Exception as exc:
                with self._lock:
                    self._jetson_connected = False
                    self._jetson_error = f"{type(exc).__name__}: {exc}"
            self._stop.wait(max(0.05, self.status_interval_s))

    def _wrist_preview_loop(self) -> None:
        while not self._stop.is_set():
            try:
                resp = self.client.preview("wrist", quality=70)
                with self._lock:
                    if resp.get("jpeg_b64"):
                        import base64

                        self._wrist_jpeg = base64.b64decode(resp["jpeg_b64"])
                        self._wrist_seq += 1
                        self._wrist_meta = {
                            k: resp.get(k)
                            for k in (
                                "camera_name",
                                "frame_index",
                                "t_capture_mono_ns",
                                "t_capture_wall_ns",
                                "t_capture_host_mono_ns",
                                "t_receive_mono_ns",
                                "t_device_ns",
                                "t_driver_ns",
                                "timestamp_source",
                                "orientation_applied",
                                "width",
                                "height",
                                "pixel_format",
                                "server_mono_ns",
                            )
                        }
                        self._wrist_meta["t_remotely_received_mono_ns"] = time.monotonic_ns()
                    self._wrist_error = None
                    if not self._jetson_connected:
                        # preview succeeded -> Jetson reachable even before next status poll
                        pass
            except Exception as exc:
                with self._lock:
                    self._wrist_error = f"{type(exc).__name__}: {exc}"
            self._stop.wait(max(0.03, self.preview_interval_s))

    def _timesync_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.sync_now()
            except Exception as exc:
                with self._lock:
                    self._sync_anomalies.append(
                        {"type": "anomaly", "kind": "sync_round_failed", "error": f"{type(exc).__name__}: {exc}", "t_mono_ns": time.monotonic_ns()}
                    )
                    del self._sync_anomalies[:-50]
            # wait interval but allow stop promptly; avoid double-sync right after sync_now()
            deadline = time.monotonic() + max(0.1, self.sync_interval_s)
            while not self._stop.is_set() and time.monotonic() < deadline:
                self._stop.wait(min(0.1, max(0.0, deadline - time.monotonic())))

    def sync_now(self, samples: Optional[int] = None) -> dict[str, Any]:
        rr = self.client.timesync.run_round(
            samples_per_round=int(samples or self.sync_samples_per_round), sample_interval_s=0.005
        )
        with self._lock:
            self._sync_rounds += 1
            self._sync_last_round = rr
            for a in rr.get("anomalies", []):
                self._sync_anomalies.append(a)
            del self._sync_anomalies[:-50]
        return rr

    def current_calibration(self) -> Optional[ClockCalibration]:
        try:
            return self.client.timesync.latest_calibration
        except Exception:
            return None

    # ------------------------------------------------------------------ session control
    def _ensure_calibration(self) -> None:
        if self.current_calibration() is None:
            self.sync_now()

    def start_session(self, task_id: str, instruction: str, *, operator: Optional[str] = None, notes: Optional[str] = None) -> dict[str, Any]:
        if not str(task_id).strip() or not str(instruction).strip():
            raise ValueError("task_id and instruction are required")
        if self.recorder.active:
            raise RuntimeError("recording already active")
        self._ensure_calibration()
        self.recorder.prepare(task_id, instruction, operator=self.operator if operator is None else operator, notes=self.notes if notes is None else notes)
        s = self.recorder.start()
        self._add_event("session_started", session_id=s["session_id"], episode_id=s["episode_id"])
        out = self.recorder.session() or s
        out["ok"] = True
        return out

    def stop_session(self, *, aborted: bool = False, reason: Optional[str] = None) -> dict[str, Any]:
        res = self.recorder.stop(aborted=aborted, reason=reason, merge=True)
        s = self.recorder.session() or res.get("session") or {}
        self._add_event(
            "session_stopped",
            session_id=s.get("session_id"),
            episode_id=s.get("episode_id"),
            aborted=bool(aborted),
            merge_error=res.get("merge_error"),
        )
        return res

    def mark_success(self, value: Optional[bool], note: str = "") -> dict[str, Any]:
        ack = self.recorder.mark_success(value, note=note)
        self._add_event("success_marked", value=value, note=note)
        return ack

    def retry_pull_and_merge(self) -> dict[str, Any]:
        s = self.recorder.session()
        if not s:
            raise RuntimeError("no session")
        if self.recorder.active:
            raise RuntimeError("recording active")
        return self.recorder.retry_pull_and_merge()

    # ------------------------------------------------------------------ UI/state snapshots
    def _camera_hub(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        with self._lock:
            for name in self._external_names:
                stream = self._streams.get(name)
                frame = self._cam_latest_frame.get(name)
                if frame is None and stream is not None:
                    frame = stream.latest()
                stats = stream.camera.stats_snapshot() if stream is not None else {}
                info = stream.camera.info() if stream is not None else self.cfg.camera_by_name(name).to_dict()
                out[name] = {
                    "name": name,
                    "role": "nominal_scene" if name == "external_a" else "perturbed_scene",
                    "info": info,
                    "stats": stats,
                    "latest_frame_index": frame.frame_index if frame else None,
                    "latest_t_mono_ns": frame.t_capture_mono_ns if frame else None,
                    "latest_t_wall_ns": frame.t_capture_wall_ns if frame else None,
                    "latest_t_receive_mono_ns": frame.t_receive_mono_ns if frame else None,
                    "last_error": self._cam_error.get(name) or (stream.latest_error() if stream is not None else None),
                    "started": stream is not None,
                }
            wm = dict(self._wrist_meta)
            wrist_info: dict[str, Any] = {"name": "wrist", "role": "shared_wrist"}
            wrist_stats: dict[str, Any] = {}
            st = self._jetson_status
            if st and isinstance(st.get("runtime"), dict):
                rc = (st["runtime"].get("cameras") or {}).get("wrist")
                if isinstance(rc, dict):
                    wrist_info = rc.get("info", wrist_info)
                    wrist_stats = rc.get("stats", {})
            if not wrist_stats and wm:
                wrist_stats = {"frames_valid": wm.get("frame_index", 0) if isinstance(wm.get("frame_index"), int) else None, "source": "remote_preview"}
            out["wrist"] = {
                "name": "wrist",
                "role": "shared_wrist",
                "info": wrist_info,
                "stats": wrist_stats,
                "latest_frame_index": wm.get("frame_index"),
                "latest_t_mono_ns": wm.get("t_capture_mono_ns"),
                "latest_t_wall_ns": wm.get("t_capture_wall_ns"),
                "latest_t_receive_mono_ns": wm.get("t_receive_mono_ns"),
                "latest_remote_received_mono_ns": wm.get("t_remotely_received_mono_ns"),
                "timestamp_source": wm.get("timestamp_source"),
                "location": "jetson",
                "last_error": self._wrist_error,
                "started": self._wrist_jpeg is not None,
                "preview_seq": self._wrist_seq,
            }
        return out

    def state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            st = self._jetson_status
            cal = self.current_calibration()
            rec = self.recorder.session()
            jetson = {
                "connected": bool(self._jetson_connected),
                "error": self._jetson_error,
                "status": st,
                "last_status_mono_ns": time.monotonic_ns() if st else None,
            }
            sync = {
                "log_path": str(self._sync_log_path),
                "rounds": self._sync_rounds,
                "latest_calibration": cal.to_dict() if cal else None,
                "last_round": self._sync_last_round,
                "recent_anomalies": list(self._sync_anomalies[-20:]),
                "started_mono_ns": self._sync_started_mono_ns,
            }
            events = list(self._events[-30:])
            wrist_jpeg_present = self._wrist_jpeg is not None
        runtime = (st or {}).get("runtime", {}) if isinstance(st, dict) else {}
        robot = runtime.get("robot", {}) if isinstance(runtime, dict) else {}
        teleop = runtime.get("teleop", {}) if isinstance(runtime, dict) else {}
        joystick = runtime.get("joystick", {}) if isinstance(runtime, dict) else {}
        recording = rec or {}
        merge = None
        if rec and rec.get("merged_dir"):
            merge = {
                "merged_dir": rec.get("merged_dir"),
                "merge_status": rec.get("merge_status"),
                "valid_demonstration": rec.get("merge_valid_demonstration"),
                "pulled_files": rec.get("pulled_files"),
                "pulled_bytes": rec.get("pulled_bytes"),
                "merge_report_path": rec.get("merge_report_path"),
            }
        return {
            "schema_version": "nosd-unified-windows-ui/1",
            "software_version": __version__,
            "git_commit": repo_git_commit(),
            "started_iso": wall_ns_to_iso(time.time_ns()),
            "host": {
                "platform": "windows",
                "window_root": str(self.windows_root),
                "motion_control": "disabled_on_windows; jetson local safety layer only",
                "jetson_connected": bool(self._jetson_connected),
                "jetson_error": self._jetson_error,
                "dry_run": runtime.get("dry_run"),
                "write_enabled": runtime.get("write_enabled"),
                "robot_backend": runtime.get("robot_backend"),
                "safety_profile_id": runtime.get("safety_profile_id"),
                "safety_verified": runtime.get("safety_verified"),
                "wrist_preview_available": wrist_jpeg_present,
            },
            "robot": {
                "state": robot.get("state"),
                "last_error": robot.get("last_error"),
                "consecutive_errors": robot.get("consecutive_errors"),
            },
            "joystick": joystick,
            "teleop": teleop,
            "cameras": self._camera_hub(),
            "timesync": sync,
            "recording": recording,
            "merge": merge,
            "recent_events": events,
            "tasks": {"task_id": "pick_place_red_block", "instruction": "Pick up the red block and place it in the tray."},
            "camera_assignments": self._cameras_local_assignments(),
            "motion_endpoints": [],
            "recording_endpoints": [
                "POST /api/session/start",
                "POST /api/session/stop",
                "POST /api/session/abort",
                "POST /api/session/mark_success",
                "POST /api/session/retry_merge",
                "POST /api/cameras/assign",
                "POST /api/sync/now",
            ],
        }

    def camera_names(self) -> list[str]:
        return ["external_a", "external_b", "wrist"]

    def local_mjpeg_parts(self, name: str, jpeg_quality: int = 80, stream_fps: float = 15.0) -> Optional[tuple[bytes, int]]:
        """Return (jpeg_bytes, seq) once for local camera, or None if no frame yet."""
        import cv2

        with self._lock:
            stream = self._streams.get(name)
            frame, seq = stream.latest_with_seq() if stream is not None else (self._cam_latest_frame.get(name), self._cam_latest_seq.get(name, 0))
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame.image, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            return None
        return buf.tobytes(), int(seq)

    def wrist_mjpeg(self) -> Optional[tuple[bytes, int]]:
        with self._lock:
            if self._wrist_jpeg is None:
                return None
            return self._wrist_jpeg, self._wrist_seq


UNIFIED_INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>NOSD 真机三相机采集台 (Windows)</title>
<style>
:root{--bg:#0e1116;--panel:#161b22;--line:#2b3440;--text:#d7dee8;--muted:#8b98a8;--ok:#3fb950;--warn:#d29922;--bad:#f85149;--accent:#58a6ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 "Segoe UI",system-ui,sans-serif}
header{display:flex;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);background:#11151b;flex-wrap:wrap}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:12px;border:1px solid var(--line);background:#0d1117}
.badge.ok{color:var(--ok);border-color:#2ea04366}.badge.bad{color:var(--bad);border-color:#f8514966}.badge.warn{color:var(--warn);border-color:#d2992266}
h1{font-size:16px;margin:0;font-weight:600}.muted{color:var(--muted)}.small{font-size:12px}
main{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:12px;padding:12px;max-width:1600px;margin:0 auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-bottom:12px}
.card.wide{grid-column:1/-1;margin-bottom:0}
.card h2{font-size:13px;margin:0 0 8px;color:#afbdd0;text-transform:uppercase;letter-spacing:.04em}
.cam-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
.cam{border:1px solid var(--line);border-radius:8px;background:#0b0f14;overflow:hidden;min-width:0}
.cam img{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#000}
.cam .meta{padding:6px 8px;font-size:12px;overflow-wrap:anywhere}.cam .meta b{color:#fff}
table{width:100%;border-collapse:collapse;font-size:12.5px}td,th{padding:3px 5px;border-bottom:1px solid #212832;text-align:left;vertical-align:top;overflow-wrap:anywhere}th{color:var(--muted);font-weight:500}
#assign-current{overflow-wrap:anywhere;max-height:110px;overflow:auto}
button{background:#21262d;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:6px 10px;cursor:pointer;font-size:13px}
button:hover{border-color:var(--accent)}button.primary{background:#1f6feb;border-color:#1f6feb;color:#fff}button.ok{background:#238636;border-color:#238636;color:#fff}button.danger{background:#8b2323;border-color:#a02f2f;color:#fff}
button:disabled{opacity:.45;cursor:not-allowed}
input,select{background:#0d1117;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:5px 7px;font-size:13px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:6px 0}
ul#events{list-style:none;padding:0;margin:0;font-size:12px;max-height:140px;overflow:auto}
ul#events li{border-bottom:1px solid #1c222b;padding:2px 0}
.err{color:var(--bad)}.okc{color:var(--ok)}.warnc{color:var(--warn)}
@media(max-width:1100px){main{grid-template-columns:1fr}.cam-grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<header>
  <h1>NOSD 真机采集台</h1>
  <span class="badge warn" id="b-motion">WINDOWS: 无运动控制</span>
  <span class="badge" id="b-jetson">Jetson: ...</span>
  <span class="badge" id="b-rec">未录制</span>
  <span class="badge" id="b-sync">TimeSync: ...</span>
  <span class="badge" id="b-err">错误码: ...</span>
  <span class="muted small" id="ver"></span>
</header>
<main>
  <div class="card wide">
    <h2>三路相机预览（external_a Nominal / external_b Perturbed / wrist Shared）</h2>
    <div class="cam-grid" id="cam-grid">
      <div class="cam"><img id="img-external_a" alt="external_a"><div class="meta" id="meta-external_a"></div></div>
      <div class="cam"><img id="img-external_b" alt="external_b"><div class="meta" id="meta-external_b"></div></div>
      <div class="cam"><img id="img-wrist" alt="wrist"><div class="meta" id="meta-wrist"></div></div>
    </div>
    <p class="muted small">训练观测：Student/AugFM = external_b + wrist；NOSD Teacher = external_a + 同一条 wrist；Same-view Teacher = 完全复用 Student。</p>
  </div>
  <div>
    <div class="card">
      <h2>摄像头身份与画面方向设置</h2>
      <div class="row"><span class="muted">设备列表</span><button onclick="loadDevices(true)">刷新设备</button><span class="small" id="dev-status"></span></div>
      <div class="row">
        <label>external_a <select id="dev-external_a"></select></label>
        <label>方向 <select id="ori-external_a"><option value="0">0°</option><option value="90">90°CW</option><option value="180">180°</option><option value="270">270°CW</option></select></label>
        <button onclick="assignCam('external_a')">应用</button>
      </div>
      <div class="row">
        <label>external_b <select id="dev-external_b"></select></label>
        <label>方向 <select id="ori-external_b"><option value="0">0°</option><option value="90">90°CW</option><option value="180">180°</option><option value="270">270°CW</option></select></label>
        <button onclick="assignCam('external_b')">应用</button>
      </div>
      <div class="small muted" id="assign-current"></div>
    </div>
    <div class="card">
      <h2>任务与 Episode 控制</h2>
      <div class="row"><label>Task ID <select id="task-select"><option value="pick_place_red_block">pick_place_red_block</option></select></label>
        <label>操作员 <input id="operator" size="10" placeholder="operator"></label></div>
      <div class="row"><label>Instruction <input id="instruction" style="min-width:440px" value="Pick up the red block and place it in the tray."></label></div>
      <div class="row">
        <button class="primary" id="btn-start" onclick="startSession()">开始录制</button>
        <button id="btn-success" onclick="markSuccess(true)">标记成功</button>
        <button id="btn-fail" onclick="markSuccess(false)">标记失败</button>
        <button id="btn-stop" onclick="stopSession(false)">结束并合并</button>
        <button class="danger" id="btn-abort" onclick="stopSession(true)">中止录制</button>
        <button id="btn-retry" onclick="retryMerge()">重新拉取并合并</button>
      </div>
      <div class="row small muted">提示：结束录制后会自动拉取 Jetson 原始日志、校验 SHA-256、校准时间并合并到现有 episode 格式。录制与预览不依赖机械臂运动使能。</div>
      <table id="rec-table"></table>
    </div>
    <div class="card">
      <h2>合并与质量检查</h2>
      <div id="merge-box" class="small muted">尚未录制</div>
    </div>
  </div>
  <div>
    <div class="card">
      <h2>Jetson 连接与机器人反馈（只读）</h2>
      <table id="robot-table"></table>
    </div>
    <div class="card">
      <h2>手柄输入与候选动作（仅预览/校验）</h2>
      <table id="teleop-table"></table>
    </div>
    <div class="card">
      <h2>跨主机时钟同步质量</h2>
      <table id="sync-table"></table>
    </div>
    <div class="card">
      <h2>各相机 FPS / 掉帧</h2>
      <table id="cam-table"></table>
    </div>
    <div class="card">
      <h2>最近事件</h2>
      <ul id="events"></ul>
    </div>
  </div>
</main>
<script>
const $=id=>document.getElementById(id);
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(v,d=2)=>v===null||v===undefined?'—':(typeof v==='number'?v.toFixed(d):String(v));
let lastState=null, streamsStarted=new Set(), deviceCache=null;
function fmtAgeNs(ns){ if(!ns) return '—'; const age=(Date.now()*1e6-ns)/1e9; return age>=0?age.toFixed(2)+'s':'-'; }
function kvTable(rows){return rows.map(([k,v])=>`<tr><th>${esc(k)}</th><td>${v}</td></tr>`).join('');}
function render(s){
  lastState=s;
  $('ver').textContent='v'+(s.software_version||'')+' · '+String(s.git_commit||'').slice(0,8);
  const h=s.host||{}; const jb=$('b-jetson'); jb.textContent='Jetson: '+(h.jetson_connected?'已连接':'断开'+(h.jetson_error?' ('+h.jetson_error+')':'')); jb.className='badge '+(h.jetson_connected?'ok':'bad');
  $('b-motion').textContent='Windows: 仅采集/无运动端点';
  const rec=s.recording||{}; const rb=$('b-rec');
  rb.textContent=rec.session_id?('录制: '+(rec.state||'?')+' · '+rec.episode_id):'未录制';
  rb.className='badge '+(rec.state==='recording'?'warn':(rec.state==='stopped'?'ok':(rec.state?'bad':'')));
  const st=(s.timesync||{}).latest_calibration; const sb=$('b-sync');
  if(st){sb.textContent=`TimeSync: offset=${fmt(st.offset_ns/1e6,3)}ms rtt=${fmt(st.rtt_median_ns/1e6,2)}ms drift=${fmt(st.drift_ppm,2)}ppm`;sb.className='badge '+(Math.abs(st.offset_ns)<5e6&&st.rtt_median_ns<50e6?'ok':'warn');}
  else {sb.textContent='TimeSync: 未校准';sb.className='badge warn';}
  const robot=s.robot||{}; const rs=robot.state||{}; const eb=$('b-err');
  const ec=rs.error_code; eb.textContent='错误码: '+(ec===undefined||ec===null?'—':ec)+' · '+(h.robot_backend||''); eb.className='badge '+(ec===0?'ok':'bad');
  // cameras
  const cams=s.cameras||{};
  for(const name of ['external_a','external_b','wrist']){
    const c=cams[name]||{}; const img=$('img-'+name);
    if(!streamsStarted.has(name) && (name==='wrist'?c.started:(c.started!==false))){ img.src='/stream?camera='+name+'&t='+Date.now(); streamsStarted.add(name); }
    const cs=c.stats||{}; const ts=c.latest_t_mono_ns;
    $('meta-'+name).innerHTML=`<b>${name}</b> <span class="muted">${esc(c.role||'')}</span><br>`+
      `fps=${fmt(cs.actual_fps,1)} frames=${esc(cs.frames_valid??'—')} dropped=${esc(cs.dropped_frames??'—')} invalid=${esc(cs.frames_invalid??'—')}<br>`+
      `frame=${esc(c.latest_frame_index??'—')} ts=${esc(ts??'—')} src=${esc(c.timestamp_source||((c.info||{}).timestamp_source)||'user_space_receive')} `+
      (c.last_error?`<span class="err">${esc(c.last_error)}</span>`:'');
  }
  // robot table
  $('robot-table').innerHTML=kvTable([
    ['连接', h.jetson_connected?'<span class="okc">connected</span>':'<span class="err">disconnected</span>'],
    ['dry_run / write_enabled', `${esc(h.dry_run)} / ${esc(h.write_enabled)}`],
    ['backend / safety', `${esc(h.robot_backend||'—')} / ${esc(h.safety_profile_id||'—')} (verified=${esc(h.safety_verified)})`],
    ['joints deg', esc(JSON.stringify(rs.joints_deg??null))],
    ['gripper', esc(rs.gripper_value??'—')],
    ['eef mm/deg', esc(JSON.stringify(rs.eef_pose_mm_deg??null))],
    ['error_code', `<span class="${ec===0?'okc':'err'}">${esc(ec??'—')}</span>`],
    ['fresh_mode / moving / paused', `${esc(rs.fresh_mode)} / ${esc(rs.is_moving)} / ${esc(rs.is_paused)}`],
    ['state latency ms / age', `${esc(rs.read_latency_ms??'—')} / ${fmtAgeNs(rs.t_wall_ns)}`],
    ['last_error', esc(robot.last_error||'—')]
  ]);
  // teleop
  const joy=s.joystick||{}, tp=s.teleop||{}, snap=joy.snapshot||{};
  $('teleop-table').innerHTML=kvTable([
    ['connected', esc(snap.connected)],
    ['axes', esc(JSON.stringify(snap.axes||{}))],
    ['buttons (pressed)', esc(JSON.stringify(Object.fromEntries(Object.entries(snap.buttons||{}).filter(([k,v])=>v))) )],
    ['intent', esc(JSON.stringify(joy.intent||null))],
    ['candidate', esc(JSON.stringify(tp.candidate_action||null))],
    ['accepted / dry_run / dispatched', `${esc(tp.accepted)} / ${esc(tp.dry_run)} / ${esc(tp.dispatched)}`],
    ['violations', esc((tp.violations||[]).join('; ')||'—')],
    ['step_deg', esc(tp.step_deg)]
  ]);
  // sync
  const ts=s.timesync||{};
  $('sync-table').innerHTML=kvTable(st?[
    ['rounds / log', `${esc(ts.rounds)} · <span class="small">${esc(ts.log_path)}</span>`],
    ['offset (server-client)', `${fmt(st.offset_ns/1e6,3)} ms (bounds ${fmt(st.offset_bound_min_ns/1e6,3)} .. ${fmt(st.offset_bound_max_ns/1e6,3)} ms)`],
    ['RTT min/median/p95', `${fmt(st.rtt_min_ns/1e6,2)} / ${fmt(st.rtt_median_ns/1e6,2)} / ${fmt(st.rtt_p95_ns/1e6,2)} ms`],
    ['drift', `${fmt(st.drift_ppm,3)} ppm`],
    ['residual rms/max', `${fmt(st.residual_rms_ns/1e6,3)} / ${fmt(st.residual_max_ns/1e6,3)} ms`],
    ['samples used/total', `${esc(st.samples_used)} / ${esc(st.samples_total)} (rejected ${esc(st.samples_rejected)})`],
    ['anomalies', esc((ts.recent_anomalies||[]).map(a=>a.kind).join(', ')||'—')]
  ]:[['status','等待校准或 Jetson 断开'],['rounds',esc(ts.rounds)]])
  // camera table
  $('cam-table').innerHTML='<tr><th>camera</th><th>fps</th><th>frames</th><th>dropped</th><th>invalid</th><th>error</th></tr>'+['external_a','external_b','wrist'].map(n=>{const c=cams[n]||{}, cs=c.stats||{};return `<tr><td>${esc(n)}</td><td>${fmt(cs.actual_fps,1)}</td><td>${esc(cs.frames_valid??'—')}</td><td>${esc(cs.dropped_frames??'—')}</td><td>${esc(cs.frames_invalid??'—')}</td><td class="err">${esc(c.last_error||'')}</td></tr>`;}).join('');
  // recording table
  $('rec-table').innerHTML=kvTable([
    ['session_id', esc(rec.session_id||'—')], ['episode_id', esc(rec.episode_id||'—')],
    ['state', esc(rec.state||'—')], ['task / operator', `${esc(rec.task_id||'—')} / ${esc(rec.operator||'—')}`],
    ['instruction', esc(rec.instruction||'—')],
    ['windows start/stop mono ns', `${esc(rec.windows_started_mono_ns||'—')} / ${esc(rec.windows_stopped_mono_ns||'—')}`],
    ['success_marked', esc(rec.success_marked??'—')], ['error', esc(rec.error||'—')],
    ['jetson ack', esc(rec.jetson_stop_ack?JSON.stringify({status:rec.jetson_stop_ack.status,success:rec.jetson_stop_ack.success,ended_mono_ns:rec.jetson_stop_ack.ended_mono_ns}):'—')]
  ]);
  const m=s.merge;
  $('merge-box').innerHTML = m ? kvTable([
    ['merged_dir', esc(m.merged_dir)], ['status', esc(m.merge_status)],
    ['valid_demonstration', m.valid_demonstration===true?'<span class="okc">true</span>':`<span class="warnc">${esc(m.valid_demonstration)}</span>`],
    ['pulled files/bytes', `${esc(m.pulled_files)} / ${esc(m.pulled_bytes)}`],
    ['merge_report', esc(m.merge_report_path||'—')],
    ['note', '正式训练数据转换器仍会拒绝 mock/dry-run/未执行/对齐不合格轨迹']
  ]) : '<span class="muted">结束录制后将在此显示合并结果与质量检查。</span>';
  // events
  $('events').innerHTML=(s.recent_events||[]).slice().reverse().slice(0,25).map(e=>`<li><span class="muted">${esc(e.type)}</span> ${esc(Object.entries(e).filter(([k])=>!['t_mono_ns','t_wall_ns','type'].includes(k)).map(([k,v])=>k+'='+(typeof v==='object'?JSON.stringify(v):v)).join(' '))}</li>`).join('')||'<li class="muted">none</li>';
  // controls
  const active=rec.state==='recording';
  $('btn-start').disabled=active; $('btn-stop').disabled=!active; $('btn-abort').disabled=!active; $('btn-success').disabled=!rec.session_id||rec.state==='error'; $('btn-fail').disabled=!rec.session_id||rec.state==='error';
  $('btn-retry').disabled=!rec.session_id||active;
  $('assign-current').textContent=JSON.stringify(s.camera_assignments||{});
}
async function refresh(){ try{ const r=await fetch('/state',{cache:'no-store'}); if(r.ok) render(await r.json()); }catch(e){} }
async function post(url, body){ const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})}); let j={}; try{j=await r.json();}catch(e){} if(!r.ok||j.ok===false){ alert('操作失败: '+(j.error||r.status)); } await refresh(); return j; }
function currentTask(){return $('task-select').value;}
function currentInstruction(){return $('instruction').value;}
function startSession(){ post('/api/session/start',{task_id:currentTask(),instruction:currentInstruction(),operator:$('operator').value,notes:''}); }
function stopSession(aborted){ post('/api/session/stop',{aborted:!!aborted,reason:aborted?'manual_abort':'operator_stop'}); }
function markSuccess(v){ post('/api/session/mark_success',{value:v,note:v?'manual success':'manual failure'}); }
function retryMerge(){ post('/api/session/retry_merge',{}); }
async function loadDevices(refreshFlag){
  $('dev-status').textContent=refreshFlag?'检测中（外部相机预览会短暂暂停）...':'点击“刷新设备”检测';
  if(!refreshFlag) return;
  try{ const r=await fetch('/api/devices?refresh=1',{cache:'no-store'}); const d=await r.json(); deviceCache=d;
    if(!r.ok||d.ok===false){ $('dev-status').textContent='设备检测失败: '+(d.error||r.status); return; }
    $('dev-status').textContent=`windows=${d.is_windows?'yes':'no'} · 设备 ${((d.devices||[]).length)} · CIM ${((((d.cim||{}).devices)||[]).length)}`;
    for(const role of ['external_a','external_b']){
      const sel=$('dev-'+role); sel.innerHTML='<option value="">-- 选择设备 --</option>'+((d.devices||[]).map(dev=>`<option value="${esc(dev.opencv_index)}">idx ${esc(dev.opencv_index)} · ${esc(dev.directshow_name||('GUID '+(dev.guid||'N/A')))} · ${esc(dev.reported_width)}x${esc(dev.reported_height)}@${esc(dev.reported_fps)} ${esc(dev.reported_fourcc)}</option>`)).join('');
      for(const name of ['external_a','external_b']) streamsStarted.delete(name);
    }
  }catch(e){ $('dev-status').textContent='设备检测失败: '+e; }
}
async function assignCam(role){
  const idx=$('dev-'+role).value; if(idx===''){ alert('请先点击“刷新设备”并选择设备'); return; }
  const ori=parseInt($('ori-'+role).value||'0',10);
  const j=await post('/api/cameras/assign',{role:role,device:{windows_index:parseInt(idx,10)},orientation:{rotate_deg:ori,flip_h:false,flip_v:false}});
  if(j&&j.ok){ streamsStarted.delete(role); const img=$('img-'+role); img.src='/stream?camera='+role+'&t='+Date.now(); streamsStarted.add(role); }
}
$('dev-status').textContent='点击“刷新设备”检测（预览期间不会占用相机）';
setInterval(refresh,500); refresh();
</script>
</body>
</html>
"""


class UnifiedUIServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], runtime: WindowsHostRuntime) -> None:
        super().__init__(server_address, UnifiedUIHandler)
        self.runtime = runtime
        self.stopping = threading.Event()


class UnifiedUIHandler(BaseHTTPRequestHandler):
    server: UnifiedUIServer

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except Exception:
            length = 0
        if length <= 0:
            return {}
        if length > 2 * 1024 * 1024:
            raise ValueError("body too large")
        raw = self.rfile.read(length)
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            raise ValueError("invalid JSON body")
        if not isinstance(obj, dict):
            raise ValueError("JSON body must be an object")
        return obj

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        runtime = self.server.runtime
        if path == "/":
            body = UNIFIED_INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/healthz":
            self._send_json({"ok": True, "service": "unified-windows-ui", "motion_control": "disabled_on_windows"})
        elif path == "/state":
            self._send_json(runtime.state_snapshot())
        elif path == "/api/devices":
            refresh = bool(qs.get("refresh"))
            try:
                self._send_json(runtime.list_devices(refresh=refresh))
            except Exception as exc:
                self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)
        elif path == "/stream":
            cam = (qs.get("camera") or ["external_a"])[0]
            max_frames = int((qs.get("max_frames") or ["0"])[0])
            self._serve_stream(cam, max_frames)
        else:
            self._send_json({"error": "not_found"}, 404)

    def _serve_stream(self, cam: str, max_frames: int) -> None:
        runtime = self.server.runtime
        if cam not in runtime.camera_names():
            self._send_json({"error": f"unknown camera {cam!r}"}, 404)
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
        except Exception:
            return
        sent = 0
        last_seq = -1
        while not self.server.stopping.is_set():
            if cam == "wrist":
                part = runtime.wrist_mjpeg()
            else:
                part = runtime.local_mjpeg_parts(cam)
            if part is None:
                time.sleep(0.05)
                continue
            data, seq = part
            if seq == last_seq and max_frames <= 0:
                time.sleep(0.01)
                continue
            last_seq = seq
            try:
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(data)}\r\n\r\n".encode("ascii"))
                self.wfile.write(data)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                break
            sent += 1
            if max_frames > 0 and sent >= max_frames:
                break
            time.sleep(0.05)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        runtime = self.server.runtime
        # Explicitly refuse any motion-like endpoint: Windows never controls the robot.
        if path.startswith("/api/motion") or path.startswith("/api/robot") or "move" in path.lower():
            self._send_json(
                {
                    "ok": False,
                    "error": "motion_disabled_on_windows",
                    "detail": "robot motion is only possible through Jetson local safety layer; Windows UI has no motion endpoint",
                },
                403,
            )
            return
        if path not in (
            "/api/session/start",
            "/api/session/stop",
            "/api/session/abort",
            "/api/session/mark_success",
            "/api/session/retry_merge",
            "/api/cameras/assign",
            "/api/sync/now",
        ):
            self._send_json({"ok": False, "error": "not_found"}, 404)
            return
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, 400)
            return
        try:
            if path == "/api/session/start":
                out = runtime.start_session(
                    str(body.get("task_id") or ""),
                    str(body.get("instruction") or ""),
                    operator=body.get("operator", runtime.operator),
                    notes=body.get("notes", runtime.notes),
                )
                self._send_json({"ok": True, "session": out})
            elif path == "/api/session/stop":
                out = runtime.stop_session(aborted=bool(body.get("aborted", False)), reason=body.get("reason"))
                self._send_json({"ok": True, "result": out})
            elif path == "/api/session/abort":
                out = runtime.stop_session(aborted=True, reason=body.get("reason") or "manual_abort")
                self._send_json({"ok": True, "result": out})
            elif path == "/api/session/mark_success":
                v = body.get("value")
                v = None if v is None else bool(v)
                ack = runtime.mark_success(v, note=str(body.get("note") or ""))
                self._send_json({"ok": True, "ack": ack})
            elif path == "/api/session/retry_merge":
                out = runtime.retry_pull_and_merge()
                self._send_json({"ok": True, "result": out})
            elif path == "/api/cameras/assign":
                role = str(body.get("role") or "")
                out = runtime.assign_camera(role, body)
                self._send_json({"ok": True, "assigned": out})
            elif path == "/api/sync/now":
                rr = runtime.sync_now()
                self._send_json({"ok": True, "round": rr})
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, 400)
        except (RuntimeError, DistributedError, LinkError) as exc:
            self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 409)
        except Exception as exc:
            self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)


def make_unified_server(runtime: WindowsHostRuntime, host: str = "127.0.0.1", port: int = 8765) -> UnifiedUIServer:
    return UnifiedUIServer((host, int(port)), runtime)


def serve_unified_ui(runtime: WindowsHostRuntime, host: str = "127.0.0.1", port: int = 8765) -> None:
    server = make_unified_server(runtime, host, port)
    print(f"Unified Windows UI on http://{host}:{server.server_address[1]}/ (local only; no motion endpoints)", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.stopping.set()
        server.server_close()
