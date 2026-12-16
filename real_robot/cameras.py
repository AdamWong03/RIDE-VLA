"""CameraInterface, V4L2/synthetic sources, async frame writer, and stream workers.

No image rotation/resize/crop is applied anywhere here.  Frames are stored as captured by
the source (OpenCV V4L2 yields BGR uint8); any model-specific transform belongs to the
dataset converter, not the acquisition layer.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .config import CameraConfig
from .types import now_ns, wall_ns_to_iso


class CameraError(RuntimeError):
    pass


@dataclass
class CameraFrame:
    camera_name: str
    frame_index: int
    t_capture_mono_ns: int
    t_capture_wall_ns: int
    image: np.ndarray
    width: int
    height: int
    channels: int
    pixel_format: str
    color_order: str
    dropped_since_prev: int = 0
    # Timestamp provenance (all optional; None means "not available").  t_capture_* is the
    # host monotonic/wall timestamp at which the frame became available in user space after
    # OpenCV read; it is NOT a hardware exposure timestamp.  t_receive_* explicitly records
    # the user-space receive timestamp; device/driver timestamps are only filled when a
    # backend actually exposes them.
    t_receive_mono_ns: Optional[int] = None
    t_receive_wall_ns: Optional[int] = None
    t_device_ns: Optional[int] = None
    t_driver_ns: Optional[int] = None
    timestamp_source: str = "user_space_receive"
    orientation_applied: str = "none"

    def shape_ok(self) -> bool:
        return (
            isinstance(self.image, np.ndarray)
            and self.image.ndim == 3
            and self.image.shape[2] == 3
            and self.image.shape[0] > 0
            and self.image.shape[1] > 0
        )


@dataclass
class CameraStats:
    camera_name: str
    frames_valid: int = 0
    frames_invalid: int = 0
    dropped_frames: int = 0
    read_failures: int = 0
    last_frame_index: int = -1
    first_mono_ns: Optional[int] = None
    last_mono_ns: Optional[int] = None
    started_mono_ns: int = field(default_factory=time.monotonic_ns)
    last_error: Optional[str] = None
    last_error_mono_ns: Optional[int] = None

    def snapshot(self) -> dict[str, Any]:
        actual_fps = 0.0
        if self.frames_valid > 1 and self.first_mono_ns is not None and self.last_mono_ns is not None:
            dur = (self.last_mono_ns - self.first_mono_ns) / 1e9
            actual_fps = (self.frames_valid - 1) / dur if dur > 0 else 0.0
        return {
            "camera_name": self.camera_name,
            "frames_valid": self.frames_valid,
            "frames_invalid": self.frames_invalid,
            "dropped_frames": self.dropped_frames,
            "read_failures": self.read_failures,
            "last_frame_index": self.last_frame_index,
            "first_mono_ns": self.first_mono_ns,
            "last_mono_ns": self.last_mono_ns,
            "actual_fps": actual_fps,
            "last_error": self.last_error,
            "last_error_mono_ns": self.last_error_mono_ns,
        }


def resolve_camera_device(cfg: CameraConfig) -> tuple[str, str]:
    """Resolve the configured stable path.  Returns ``(resolved_path, source_kind)``."""
    candidates: list[tuple[str, str]] = []
    if cfg.device_by_path:
        candidates.append((cfg.device_by_path, "by_path"))
    if cfg.device_fallback:
        candidates.append((cfg.device_fallback, "fallback"))
    for path, kind in candidates:
        if os.path.exists(path):
            return os.path.realpath(path), kind
    raise CameraError(
        f"camera {cfg.name!r}: none of the configured device paths exists: "
        + ", ".join(f"{p} ({k})" for p, k in candidates)
    )


class CameraSource:
    def open(self) -> None:
        raise NotImplementedError

    def read(self) -> Optional[np.ndarray]:
        raise NotImplementedError

    def close(self) -> None:
        return None

    def info(self) -> dict[str, Any]:
        return {}


class OpenCVCameraSource(CameraSource):
    """V4L2 UVC capture through OpenCV; no rotation/resize is performed."""

    def __init__(self, cfg: CameraConfig) -> None:
        self.cfg = cfg
        self.cap = None
        self.resolved_path: Optional[str] = None
        self.path_source: Optional[str] = None
        self._info: dict[str, Any] = {}

    def open(self) -> None:
        import cv2

        self.resolved_path, self.path_source = resolve_camera_device(self.cfg)
        cap = cv2.VideoCapture(self.resolved_path, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            raise CameraError(f"camera {self.cfg.name!r}: failed to open {self.resolved_path}")
        fourcc = (self.cfg.fourcc or self.cfg.pixel_format)[:4].ljust(4)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.cfg.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.cfg.height))
        cap.set(cv2.CAP_PROP_FPS, float(self.cfg.fps))
        # Warm-up read: the first UVC read can take ~1s while exposure/stream stabilise.
        ok, _ = cap.read()
        if not ok:
            cap.release()
            raise CameraError(f"camera {self.cfg.name!r}: opened {self.resolved_path} but first read failed")
        self.cap = cap
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        fourcc_val = int(cap.get(cv2.CAP_PROP_FOURCC))
        try:
            actual_fourcc = fourcc_val.to_bytes(4, "little").decode("ascii", errors="replace").strip("\x00")
        except Exception:
            actual_fourcc = ""
        self._info = {
            "device_by_path": self.cfg.device_by_path,
            "device_fallback": self.cfg.device_fallback,
            "resolved_path": self.resolved_path,
            "path_source": self.path_source,
            "requested_width": self.cfg.width,
            "requested_height": self.cfg.height,
            "requested_fps": self.cfg.fps,
            "requested_fourcc": self.cfg.fourcc,
            "width": width,
            "height": height,
            "actual_fps_reported": fps,
            "fourcc": actual_fourcc,
            "pixel_format": actual_fourcc or self.cfg.pixel_format,
            "backend": "opencv_v4l2",
        }

    def read(self) -> Optional[np.ndarray]:
        if self.cap is None:
            raise CameraError("camera source is not open")
        import cv2

        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        # OpenCV returns BGR; do not rotate/resize/crop.
        return frame

    def close(self) -> None:
        cap, self.cap = self.cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def info(self) -> dict[str, Any]:
        return dict(self._info)


class SyntheticCameraSource(CameraSource):
    """Deterministic synthetic camera for tests, dry-run UI, and multi-camera diagnostics."""

    def __init__(
        self,
        cfg: CameraConfig,
        *,
        seed: int = 0,
        drop_indices: Optional[set[int]] = None,
        invalid_indices: Optional[set[int]] = None,
        start_index: int = 0,
        max_frames: Optional[int] = None,
        speed: float = 1.0,
    ) -> None:
        self.cfg = cfg
        self.seed = int(seed)
        self.drop_indices = set(drop_indices or set())
        self.invalid_indices = set(invalid_indices or set())
        self.max_frames = max_frames
        self.speed = float(speed)
        self._next_index = int(start_index)
        self._next_mono_ns: Optional[int] = None
        self._closed = False
        self._info: dict[str, Any] = {}

    def open(self) -> None:
        self._info = {
            "source": "synthetic",
            "requested_width": self.cfg.width,
            "requested_height": self.cfg.height,
            "requested_fps": self.cfg.fps,
            "width": self.cfg.width,
            "height": self.cfg.height,
            "actual_fps_reported": self.cfg.fps,
            "pixel_format": "BGR_SYNTHETIC",
            "fourcc": "SYNT",
            "resolved_path": None,
            "path_source": "synthetic",
        }

    def _render(self, idx: int) -> np.ndarray:
        h, w = int(self.cfg.height), int(self.cfg.width)
        x = np.arange(w, dtype=np.int32)[None, :]
        y = np.arange(h, dtype=np.int32)[:, None]
        frame = np.empty((h, w, 3), dtype=np.uint8)
        frame[:, :, 0] = ((x + self.seed * 17 + idx * 7) % 256).astype(np.uint8)
        frame[:, :, 1] = ((y + self.seed * 31) % 256).astype(np.uint8)
        frame[:, :, 2] = (((x // 2 + y // 2) + idx * 5) % 256).astype(np.uint8)
        # moving marker block so consecutive frames are visibly different
        bx = (idx * 13 + self.seed * 29) % max(1, w - 20)
        by = (idx * 7 + self.seed * 11) % max(1, h - 20)
        frame[by : by + 20, bx : bx + 20] = (255, 255, 255)
        return frame

    def read(self) -> Optional[np.ndarray]:
        if self._closed:
            return None
        if self.max_frames is not None and self._next_index >= self.max_frames:
            return None
        fps = float(self.cfg.fps) if self.cfg.fps and self.cfg.fps > 0 else 10.0
        period_ns = int(1e9 / (fps * self.speed))
        now = time.monotonic_ns()
        if self._next_mono_ns is None:
            self._next_mono_ns = now
        # schedule at fixed cadence so synthetic timestamps have realistic spacing
        target = self._next_mono_ns
        sleep_s = (target - now) / 1e9
        if sleep_s > 0:
            time.sleep(sleep_s)
        self._next_mono_ns = target + period_ns
        idx = self._next_index
        self._next_index += 1
        if idx in self.drop_indices:
            # simulate a missing frame: advance time and return the next available frame
            return self.read()
        if idx in self.invalid_indices:
            return np.zeros((4, 4, 3), dtype=np.uint8)
        return self._render(idx)

    def close(self) -> None:
        self._closed = True

    def info(self) -> dict[str, Any]:
        return dict(self._info)


class CameraInterface:
    """Single-camera acquisition with frame index, timestamps, format info, and drop stats."""

    def __init__(self, cfg: CameraConfig, source: Optional[CameraSource] = None) -> None:
        self.cfg = cfg
        if source is not None:
            self.source = source
        elif cfg.source == "synthetic":
            self.source = SyntheticCameraSource(cfg)
        elif cfg.source == "v4l2":
            self.source = OpenCVCameraSource(cfg)
        elif cfg.source == "windows":
            from .windows_camera import WindowsCameraSource

            self.source = WindowsCameraSource(cfg)
        else:
            raise ValueError(f"unknown camera source: {cfg.source!r}")
        self._opened = False
        self._frame_index = 0
        self._last_valid_mono_ns: Optional[int] = None
        self._stats = CameraStats(camera_name=cfg.name)
        self._lock = threading.Lock()
        self._info: dict[str, Any] = {}

    def open(self) -> None:
        if self._opened:
            return
        self.source.open()
        self._info = self.source.info()
        self._opened = True

    def info(self) -> dict[str, Any]:
        out = {
            "name": self.cfg.name,
            "position_label": self.cfg.position_label,
            "save_format": self.cfg.save_format,
            "orientation": {
                "rotate_deg": int(self.cfg.rotate_deg),
                "flip_h": bool(self.cfg.flip_h),
                "flip_v": bool(self.cfg.flip_v),
            },
        }
        out.update(self._info)
        return out

    def stats_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._stats.snapshot()

    def read_frame(self) -> Optional[CameraFrame]:
        if not self._opened:
            raise CameraError("camera is not open")
        t_read_start = time.monotonic_ns()
        try:
            img = self.source.read()
        except Exception as exc:
            with self._lock:
                self._stats.read_failures += 1
                self._stats.last_error = f"{type(exc).__name__}: {exc}"
                self._stats.last_error_mono_ns = time.monotonic_ns()
            raise CameraError(f"camera {self.cfg.name!r} read failed: {exc}") from exc
        if img is None:
            with self._lock:
                self._stats.read_failures += 1
                self._stats.last_error = "source returned no frame"
                self._stats.last_error_mono_ns = time.monotonic_ns()
            return None
        orientation_applied = self._apply_orientation(img)
        t_mono, t_wall = now_ns()
        ts_meta = dict(getattr(self.source, "last_timestamps", None) or {})
        img = self._orient_image(img)
        expected_w = int(self._info.get("width") or self.cfg.width)
        expected_h = int(self._info.get("height") or self.cfg.height)
        if int(self.cfg.rotate_deg) % 180 == 90:
            expected_w, expected_h = expected_h, expected_w
        if (
            not isinstance(img, np.ndarray)
            or img.ndim != 3
            or img.shape[2] != 3
            or img.shape[0] != expected_h
            or img.shape[1] != expected_w
        ):
            with self._lock:
                self._stats.frames_invalid += 1
                self._stats.last_error = (
                    f"invalid frame shape: {getattr(img, 'shape', None)} expected=({expected_h},{expected_w},3)"
                )
                self._stats.last_error_mono_ns = t_mono
            return None
        h, w, c = img.shape
        expected_period_ns = int(1e9 / self.cfg.fps) if self.cfg.fps and self.cfg.fps > 0 else 0
        with self._lock:
            dropped = 0
            if self._last_valid_mono_ns is not None and expected_period_ns > 0:
                gap = t_mono - self._last_valid_mono_ns
                if gap > 1.5 * expected_period_ns:
                    missing = int(round(gap / expected_period_ns)) - 1
                    dropped = max(0, missing)
                    self._stats.dropped_frames += dropped
            idx = self._frame_index
            self._frame_index += 1
            self._last_valid_mono_ns = t_mono
            self._stats.frames_valid += 1
            self._stats.last_frame_index = idx
            if self._stats.first_mono_ns is None:
                self._stats.first_mono_ns = t_mono
            self._stats.last_mono_ns = t_mono
        return CameraFrame(
            camera_name=self.cfg.name,
            frame_index=idx,
            t_capture_mono_ns=t_mono,
            t_capture_wall_ns=t_wall,
            image=img,
            width=int(w),
            height=int(h),
            channels=int(c),
            pixel_format=self.cfg.pixel_format,
            color_order=self.cfg.color_order,
            dropped_since_prev=dropped,
            t_receive_mono_ns=t_mono,
            t_receive_wall_ns=t_wall,
            t_device_ns=ts_meta.get("t_device_ns"),
            t_driver_ns=ts_meta.get("t_driver_ns"),
            timestamp_source=str(ts_meta.get("timestamp_source", "user_space_receive")),
            orientation_applied=orientation_applied,
        )

    def _apply_orientation(self, img: np.ndarray) -> str:
        rot = int(self.cfg.rotate_deg) % 360
        parts = []
        if rot:
            parts.append(f"rotate_{rot}")
        if self.cfg.flip_h:
            parts.append("flip_h")
        if self.cfg.flip_v:
            parts.append("flip_v")
        return "+".join(parts) if parts else "none"

    def _orient_image(self, img: np.ndarray) -> np.ndarray:
        rot = int(self.cfg.rotate_deg) % 360
        out = img
        if not isinstance(out, np.ndarray) or out.ndim != 3:
            return out
        if rot == 90:
            out = np.ascontiguousarray(np.rot90(out, k=-1))
        elif rot == 180:
            out = np.ascontiguousarray(np.rot90(out, k=2))
        elif rot == 270:
            out = np.ascontiguousarray(np.rot90(out, k=1))
        elif rot != 0:
            raise CameraError(f"camera {self.cfg.name!r}: unsupported rotate_deg={self.cfg.rotate_deg}")
        if self.cfg.flip_h:
            out = np.ascontiguousarray(out[:, ::-1, :])
        if self.cfg.flip_v:
            out = np.ascontiguousarray(out[::-1, :, :])
        return out

    def close(self) -> None:
        if self._opened:
            self.source.close()
            self._opened = False

    def __enter__(self) -> "CameraInterface":
        self.open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class CameraStream:
    """Background thread continuously reading a CameraInterface, keeping the latest frame."""

    def __init__(
        self,
        cfg: CameraConfig,
        *,
        source: Optional[CameraSource] = None,
        on_frame: Optional[Callable[[CameraFrame], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.cfg = cfg
        self.camera = CameraInterface(cfg, source=source)
        self.on_frame = on_frame
        self.on_error = on_error
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._latest: Optional[CameraFrame] = None
        self._latest_seq = 0
        self._latest_error: Optional[str] = None
        self._consecutive_errors = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.camera.open()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"camera-{self.cfg.name}", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self.camera.read_frame()
                self._consecutive_errors = 0
                if frame is not None:
                    with self._lock:
                        self._latest = frame
                        self._latest_seq += 1
                        self._latest_error = None
                    if self.on_frame is not None:
                        self.on_frame(frame)
                else:
                    with self._lock:
                        self._latest_error = self.camera.stats_snapshot().get("last_error") or "no frame returned"
            except Exception as exc:
                self._consecutive_errors += 1
                msg = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    self._latest_error = msg
                if self.on_error is not None:
                    try:
                        self.on_error(msg)
                    except Exception:
                        pass
                time.sleep(min(1.0, 0.05 * self._consecutive_errors))

    def latest(self) -> Optional[CameraFrame]:
        with self._lock:
            return self._latest

    def latest_with_seq(self) -> tuple[Optional[CameraFrame], int]:
        with self._lock:
            return self._latest, self._latest_seq

    def latest_error(self) -> Optional[str]:
        with self._lock:
            return self._latest_error

    def info(self) -> dict[str, Any]:
        out = self.camera.info()
        out["stats"] = self.camera.stats_snapshot()
        out["last_error"] = self.latest_error()
        return out

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=3.0)
        self._thread = None
        self.camera.close()


class CameraFrameWriter:
    """Asynchronous frame writer producing raw image files and a frames.jsonl index."""

    def __init__(
        self,
        directory: str | Path,
        cfg: CameraConfig,
        *,
        queue_size: int | None = None,
        flush_interval_s: float = 0.5,
    ) -> None:
        self.directory = Path(directory)
        self.cfg = cfg
        self.queue_size = int(queue_size or cfg.queue_size)
        self.flush_interval_s = float(flush_interval_s)
        self._queue: "queue.Queue[Optional[CameraFrame]]" = queue.Queue(maxsize=self.queue_size)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self.frames_written = 0
        self.frames_queue_dropped = 0
        self.capture_dropped_sum = 0
        self.bytes_written = 0
        self.write_errors: list[str] = []
        self.closed = False
        self._index_file = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "frames").mkdir(parents=True, exist_ok=True)
        self._index_file = (self.directory / "frames.jsonl").open("a", encoding="utf-8")
        self._thread = threading.Thread(target=self._run, name=f"writer-{self.cfg.name}", daemon=True)
        self._thread.start()

    def submit(self, frame: CameraFrame) -> bool:
        if self.closed:
            return False
        try:
            self._queue.put_nowait(frame)
            return True
        except queue.Full:
            with self._lock:
                self.frames_queue_dropped += 1
            return False

    def _encode(self, frame: CameraFrame) -> tuple[str, bytes]:
        import cv2

        ext = "png" if self.cfg.save_format == "png" else "jpg"
        filename = f"frames/{frame.frame_index:06d}_{frame.t_capture_mono_ns}.{ext}"
        if ext == "png":
            ok, buf = cv2.imencode(".png", frame.image)
        else:
            ok, buf = cv2.imencode(".jpg", frame.image, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.cfg.jpeg_quality)])
        if not ok:
            raise CameraError(f"failed to encode frame {frame.frame_index}")
        return filename, buf.tobytes()

    def _run(self) -> None:
        last_flush = time.monotonic()
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if time.monotonic() - last_flush >= self.flush_interval_s:
                    if self._index_file is not None:
                        self._index_file.flush()
                    last_flush = time.monotonic()
                if self._stop.is_set():
                    # drain what is left
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                else:
                    continue
            if item is None:
                break
            try:
                t0 = time.monotonic_ns()
                filename, data = self._encode(item)
                path = self.directory / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "wb") as f:
                    f.write(data)
                t_write_mono, t_write_wall = now_ns()
                rec = {
                    "camera_name": item.camera_name,
                    "frame_index": item.frame_index,
                    "t_capture_mono_ns": item.t_capture_mono_ns,
                    "t_capture_wall_ns": item.t_capture_wall_ns,
                    "t_write_mono_ns": t_write_mono,
                    "t_write_wall_ns": t_write_wall,
                    "t_receive_mono_ns": item.t_receive_mono_ns,
                    "t_receive_wall_ns": item.t_receive_wall_ns,
                    "t_device_ns": item.t_device_ns,
                    "t_driver_ns": item.t_driver_ns,
                    "timestamp_source": item.timestamp_source,
                    "orientation_applied": item.orientation_applied,
                    "write_duration_ms": (t_write_mono - t0) / 1e6,
                    "filename": filename,
                    "width": item.width,
                    "height": item.height,
                    "channels": item.channels,
                    "pixel_format": item.pixel_format,
                    "color_order": item.color_order,
                    "dropped_since_prev": item.dropped_since_prev,
                    "queue_depth": self._queue.qsize(),
                }
                if self._index_file is not None:
                    self._index_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                with self._lock:
                    self.frames_written += 1
                    self.capture_dropped_sum += int(item.dropped_since_prev)
                    self.bytes_written += len(data)
                last_flush = time.monotonic()
            except Exception as exc:
                with self._lock:
                    self.write_errors.append(f"{type(exc).__name__}: {exc}")

    def close(self) -> dict[str, Any]:
        if self.closed:
            return self.stats()
        self.closed = True
        self._stop.set()
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        t = self._thread
        if t is not None:
            t.join(timeout=10.0)
        self._thread = None
        if self._index_file is not None:
            try:
                self._index_file.flush()
                os.fsync(self._index_file.fileno())
            except Exception:
                pass
            try:
                self._index_file.close()
            except Exception:
                pass
            self._index_file = None
        return self.stats()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "camera_name": self.cfg.name,
                "frames_written": self.frames_written,
                "frames_queue_dropped": self.frames_queue_dropped,
                "capture_dropped_sum": self.capture_dropped_sum,
                "bytes_written": self.bytes_written,
                "write_errors": list(self.write_errors),
            }


def collect_cameras(
    cameras: Sequence[CameraConfig],
    out_dir: str | Path,
    duration_s: float,
    *,
    sources: Optional[dict[str, CameraSource]] = None,
) -> dict[str, Any]:
    """Run parallel multi-camera capture to a directory for timestamp alignment diagnostics."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    streams: list[CameraStream] = []
    writers: dict[str, CameraFrameWriter] = {}
    started_mono, started_wall = now_ns()
    for cfg in cameras:
        writer = CameraFrameWriter(out / f"camera_{cfg.name}", cfg, queue_size=cfg.queue_size)
        writer.start()
        writers[cfg.name] = writer
        stream = CameraStream(cfg, source=(sources or {}).get(cfg.name), on_frame=writer.submit)
        stream.start()
        streams.append(stream)
    deadline = time.monotonic() + float(duration_s)
    try:
        while time.monotonic() < deadline:
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    finally:
        for stream in streams:
            stream.stop()
        writer_stats = {name: w.close() for name, w in writers.items()}
    ended_mono, ended_wall = now_ns()
    manifest = {
        "schema_version": "nosd-camera-collection/1",
        "started_mono_ns": started_mono,
        "started_wall_ns": started_wall,
        "started_iso": wall_ns_to_iso(started_wall),
        "ended_mono_ns": ended_mono,
        "ended_wall_ns": ended_wall,
        "duration_s": (ended_mono - started_mono) / 1e9,
        "cameras": [s.info() for s in streams],
        "writers": writer_stats,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
