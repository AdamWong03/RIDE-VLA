"""Episode recorder: raw camera frames, robot states, requested/dispatched actions, events.

Episode directory layout (schema ``nosd-real-robot/1``)::

    <episode_id>/
      meta.json              immutable start metadata + final status/counts
      COMPLETE               written only after clean finalization
      events.jsonl           lifecycle, safety, camera/state error events
      robot_state.jsonl      each valid RobotState sample
      actions.jsonl          requested + actually dispatched actions and feedback
      camera_<name>/
        frames.jsonl         per-frame timestamps + file metadata
        frames/<idx>_<mono_ns>.png

Camera writing is asynchronous per camera; frames are never paired by index in downstream
alignment.  An abnormal exit leaves no COMPLETE marker and meta.status == "recording".
"""

from __future__ import annotations

import json
import os
import platform
import re
import socket
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .cameras import CameraFrame, CameraFrameWriter
from .config import AppConfig, CameraConfig
from .types import INTERFACE_VERSION, CommandResult, RobotState, now_ns, wall_ns_to_iso
from .version import __version__, repo_git_commit


class RecorderError(RuntimeError):
    pass


def _atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _sanitize_task_id(task_id: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "-", str(task_id)).strip("-")
    return s[:40] or "task"


def generate_episode_id(episodes_dir: str | Path, task_id: str) -> str:
    root = Path(episodes_dir)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"ep_{stamp}_{_sanitize_task_id(task_id)}_{uuid.uuid4().hex[:6]}"
    candidate = base
    suffix = 0
    while (root / candidate).exists():
        suffix += 1
        candidate = f"{base}_{suffix}"
    return candidate


class EpisodeWriter:
    """Thread-safe writer for one episode."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        task_id: str,
        instruction: str,
        cameras: Optional[list[CameraConfig]] = None,
        episodes_dir: Optional[str | Path] = None,
        episode_id: Optional[str] = None,
        operator: Optional[str] = None,
        notes: Optional[str] = None,
        dry_run: bool = True,
        write_enabled: bool = False,
        camera_infos: Optional[dict[str, dict[str, Any]]] = None,
        extra_meta: Optional[dict[str, Any]] = None,
    ) -> None:
        self.cfg = cfg
        self.episodes_root = Path(episodes_dir if episodes_dir is not None else cfg.recorder.episodes_dir)
        self.episodes_root.mkdir(parents=True, exist_ok=True)
        self.task_id = str(task_id)
        self.instruction = str(instruction)
        self.episode_id = episode_id or generate_episode_id(self.episodes_root, self.task_id)
        self.episode_dir = self.episodes_root / self.episode_id
        if self.episode_dir.exists():
            raise RecorderError(f"episode directory already exists: {self.episode_dir}")
        self.episode_dir.mkdir(parents=True)
        self.cameras = list(cameras if cameras is not None else cfg.cameras)
        self.operator = cfg.recorder.operator if operator is None else operator
        self.notes = cfg.recorder.notes if notes is None else notes
        self.dry_run = bool(dry_run)
        self.write_enabled = bool(write_enabled)
        self.lock = threading.RLock()
        self._accepting = True
        self._finalized = False
        self._success: Optional[bool] = None
        self._success_marked_mono_ns: Optional[int] = None
        self._state_seq = 0
        self._action_seq = 0
        self._event_count = 0
        self._safety_event_count = 0
        self._state_count = 0
        self._action_count = 0
        self._dispatched_count = 0
        self._rejected_count = 0
        self._last_state_seq: Optional[int] = None
        self._last_state_mono_ns: Optional[int] = None
        self._started_mono_ns, self._started_wall_ns = now_ns()

        self._state_path = self.episode_dir / "robot_state.jsonl"
        self._action_path = self.episode_dir / "actions.jsonl"
        self._events_path = self.episode_dir / "events.jsonl"
        self._meta_path = self.episode_dir / "meta.json"
        self._complete_path = self.episode_dir / "COMPLETE"

        self._state_file = self._state_path.open("a", encoding="utf-8", buffering=1)
        self._action_file = self._action_path.open("a", encoding="utf-8", buffering=1)
        self._events_file = self._events_path.open("a", encoding="utf-8", buffering=1)

        camera_runtime = camera_infos or {}
        cam_meta = []
        for cam in self.cameras:
            d = cam.to_dict()
            d["runtime"] = camera_runtime.get(cam.name, {})
            cam_meta.append(d)
        self.meta: dict[str, Any] = {
            "schema_version": INTERFACE_VERSION,
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "instruction": self.instruction,
            "operator": self.operator,
            "notes": self.notes,
            "created_mono_ns": self._started_mono_ns,
            "created_wall_ns": self._started_wall_ns,
            "created_iso": wall_ns_to_iso(self._started_wall_ns),
            "software_version": __version__,
            "git_commit": repo_git_commit(),
            "config_version": cfg.config_version(),
            "config_snapshot": cfg.to_dict(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "dry_run": self.dry_run,
            "write_enabled": self.write_enabled,
            "safety_profile": cfg.safety.to_dict(),
            "cameras": cam_meta,
            "recorder": cfg.recorder.__dict__.copy(),
            "teleop": cfg.teleop.to_dict(),
            "state_target_hz": float(cfg.teleop.loop_hz),
            "status": "recording",
            "ended_mono_ns": None,
            "ended_wall_ns": None,
            "ended_iso": None,
            "duration_s": None,
            "stop_reason": None,
            "manual_abort": False,
            "success": None,
            "success_marked_mono_ns": None,
            "counts": {},
            "extra": extra_meta or {},
        }
        _atomic_write_json(self._meta_path, self.meta)

        self._camera_writers: dict[str, CameraFrameWriter] = {}
        for cam in self.cameras:
            w = CameraFrameWriter(
                self.episode_dir / f"camera_{cam.name}",
                cam,
                queue_size=cam.queue_size,
                flush_interval_s=cfg.recorder.flush_interval_s,
            )
            w.start()
            self._camera_writers[cam.name] = w

        self.add_event("recording_started", task_id=self.task_id, instruction=self.instruction)
        self._started = True

    # ------------------------------------------------------------------ writers
    def add_event(self, event_type: str, **detail: Any) -> None:
        t_mono, t_wall = now_ns()
        rec = {"t_mono_ns": t_mono, "t_wall_ns": t_wall, "type": str(event_type)}
        rec.update(detail)
        with self.lock:
            if self._finalized:
                # allow appending outcome events after finalize using a short-lived handle
                with self._events_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                    f.flush()
                return
            self._events_file.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            self._event_count += 1
            if event_type in (
                "safety_violation",
                "safety_stop",
                "action_rejected",
                "aborted",
                "state_read_error",
                "camera_error",
            ):
                self._safety_event_count += 1

    def submit_camera_frame(self, frame: CameraFrame) -> bool:
        with self.lock:
            if not self._accepting:
                return False
            writer = self._camera_writers.get(frame.camera_name)
        if writer is None:
            return False
        return writer.submit(frame)

    def submit_robot_state(self, state: RobotState, *, read_latency_ms: Optional[float] = None) -> Optional[int]:
        problems = state.finite_violations()
        if problems:
            self.add_event("state_invalid", violations=problems)
            return None
        with self.lock:
            if not self._accepting:
                return None
            seq = self._state_seq
            self._state_seq += 1
            rec = state.to_dict()
            rec["seq"] = seq
            if read_latency_ms is not None:
                rec["read_latency_ms"] = read_latency_ms
            self._state_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._state_count += 1
            self._last_state_seq = seq
            self._last_state_mono_ns = state.t_mono_ns
            return seq

    def record_action(
        self,
        result: CommandResult,
        *,
        source: str = "teleop",
        raw_input: Optional[dict[str, Any]] = None,
    ) -> Optional[int]:
        with self.lock:
            if not self._accepting:
                return None
            seq = self._action_seq
            self._action_seq += 1
            rec = result.to_dict()
            rec["seq"] = seq
            rec["source"] = source
            rec["state_seq_at_request"] = self._last_state_seq
            rec["state_mono_ns_at_request"] = self._last_state_mono_ns
            if raw_input is not None:
                rec["raw_input"] = raw_input
            self._action_file.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            self._action_count += 1
            if result.dispatched:
                self._dispatched_count += 1
            if not result.accepted:
                self._rejected_count += 1
        if not result.accepted:
            self.add_event(
                "action_rejected",
                request_id=result.request_id,
                violations=list(result.violations),
                source=source,
            )
        return seq

    def mark_success(self, value: Optional[bool], *, note: str = "") -> bool:
        """Manual success label interface.  Never makes an incomplete/aborted episode successful."""
        val = None if value is None else bool(value)
        t_mono, t_wall = now_ns()
        with self.lock:
            if not self._finalized:
                self._success = val
                self._success_marked_mono_ns = t_mono if val is not None else None
                self.add_event("success_marked" if val is not None else "success_cleared", value=val, note=note)
                return True
            if self.meta.get("status") != "completed":
                return False
            if val is True and (self.meta.get("manual_abort") or self.meta.get("status") != "completed"):
                return False
            self.meta["success"] = val
            self.meta["success_marked_mono_ns"] = t_mono if val is not None else None
            self.meta["outcome_updated_wall_ns"] = t_wall
            _atomic_write_json(self._meta_path, self.meta)
            complete = {
                "schema_version": INTERFACE_VERSION,
                "episode_id": self.episode_id,
                "status": self.meta["status"],
                "success": self.meta["success"],
                "manual_abort": self.meta["manual_abort"],
                "ended_mono_ns": self.meta["ended_mono_ns"],
                "ended_wall_ns": self.meta["ended_wall_ns"],
            }
            _atomic_write_json(self._complete_path, complete)
            rec = {
                "t_mono_ns": t_mono,
                "t_wall_ns": t_wall,
                "type": "success_marked" if val is not None else "success_cleared",
                "value": val,
                "note": note,
                "after_finalize": True,
            }
            with self._events_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                f.flush()
            return True

    def current_counts(self) -> dict[str, Any]:
        with self.lock:
            cams = {name: w.stats() for name, w in self._camera_writers.items()}
            return {
                "episode_id": self.episode_id,
                "task_id": self.task_id,
                "instruction": self.instruction,
                "state_samples": self._state_count,
                "action_requests": self._action_count,
                "actions_dispatched": self._dispatched_count,
                "actions_rejected": self._rejected_count,
                "events": self._event_count,
                "safety_events": self._safety_event_count,
                "cameras": cams,
                "success": self._success if not self._finalized else self.meta.get("success"),
                "finalized": self._finalized,
                "status": self.meta.get("status"),
            }

    def finalize(
        self,
        *,
        status: str = "completed",
        stop_reason: str = "operator_stop",
        manual_abort: bool = False,
        error: Optional[str] = None,
    ) -> dict[str, Any]:
        if status not in ("completed", "aborted", "error"):
            raise ValueError(f"invalid status: {status!r}")
        with self.lock:
            if self._finalized:
                return dict(self.meta)
            self._accepting = False
        # Camera writers drain outside the main lock so camera threads cannot deadlock.
        cam_stats: dict[str, Any] = {}
        for name, writer in self._camera_writers.items():
            try:
                cam_stats[name] = writer.close()
            except Exception as exc:
                cam_stats[name] = {"camera_name": name, "close_error": f"{type(exc).__name__}: {exc}"}
        ended_mono, ended_wall = now_ns()
        with self.lock:
            if status != "completed":
                manual_abort = True if status == "aborted" else manual_abort
                final_success: Optional[bool] = None
            else:
                final_success = self._success
            if error:
                self.add_event("episode_error", error=error)
            self.add_event(
                "recording_finalized",
                status=status,
                stop_reason=stop_reason,
                manual_abort=bool(manual_abort),
                success=final_success,
            )
            for f, need_fsync in ((self._state_file, True), (self._action_file, True), (self._events_file, True)):
                try:
                    f.flush()
                    if need_fsync:
                        os.fsync(f.fileno())
                except Exception:
                    pass
                try:
                    f.close()
                except Exception:
                    pass
            counts = {
                "state_samples": self._state_count,
                "action_requests": self._action_count,
                "actions_dispatched": self._dispatched_count,
                "actions_rejected": self._rejected_count,
                "events": self._event_count,
                "safety_events": self._safety_event_count,
                "cameras": cam_stats,
            }
            self.meta.update(
                {
                    "status": status,
                    "ended_mono_ns": ended_mono,
                    "ended_wall_ns": ended_wall,
                    "ended_iso": wall_ns_to_iso(ended_wall),
                    "duration_s": (ended_mono - self._started_mono_ns) / 1e9,
                    "stop_reason": stop_reason,
                    "manual_abort": bool(manual_abort),
                    "success": final_success,
                    "success_marked_mono_ns": self._success_marked_mono_ns,
                    "counts": counts,
                    "error": error,
                }
            )
            _atomic_write_json(self._meta_path, self.meta)
            complete = {
                "schema_version": INTERFACE_VERSION,
                "episode_id": self.episode_id,
                "status": status,
                "success": final_success,
                "manual_abort": bool(manual_abort),
                "error": error,
                "ended_mono_ns": ended_mono,
                "ended_wall_ns": ended_wall,
            }
            _atomic_write_json(self._complete_path, complete)
            self._finalized = True
            return dict(self.meta)

    def abort(self, reason: str = "manual_abort", error: Optional[str] = None) -> dict[str, Any]:
        self.add_event("aborted", reason=reason, error=error)
        return self.finalize(status="aborted", stop_reason=reason, manual_abort=True, error=error)

    def close(self) -> None:
        if not self._finalized:
            self.finalize(status="completed", stop_reason="close_without_explicit_stop")
