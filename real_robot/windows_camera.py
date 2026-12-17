"""Windows camera support: device discovery/probing and a stable-identity OpenCV source.

Design notes
------------
* Windows OpenCV device indices can change when USB cameras are re-plugged.  The primary
  identity is therefore the DirectShow device GUID when the backend exposes it
  (``CAP_PROP_GUID``) or an explicit DirectShow friendly name resolved through the optional
  ``pygrabber`` package; the PnP ``DeviceID`` from Windows CIM is recorded for inventory and
  vendor diagnostics.  ``windows_index`` is only a last-resort fallback and is recorded as
  ``identity_verification = index_fallback_unverified``.
* Every frame timestamp produced here is the host monotonic/wall time sampled in user space
  immediately after ``VideoCapture.read()`` returns.  Neither OpenCV's DirectShow/MSMF
  backend nor the V4L2 backend exposes a portable hardware exposure timestamp, so
  ``t_device_ns`` / ``t_driver_ns`` remain ``None`` unless a future backend supplies them.
  ``timestamp_source`` is always ``"user_space_receive"`` for this source.
* Orientation (rotate/flip) is applied deterministically in :class:`CameraInterface` after
  capture and recorded in metadata; the raw sensor orientation is not separately stored.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from typing import Any, Callable, Optional

from .cameras import CameraError, CameraSource
from .config import CameraConfig

_WINDOWS_BACKEND_API = {"dshow": "CAP_DSHOW", "msmf": "CAP_MSMF"}


def is_windows() -> bool:
    return sys.platform.startswith("win")


def parse_cim_camera_json(text: str) -> list[dict[str, Any]]:
    """Parse ``Get-CimInstance Win32_PnPEntity | ConvertTo-Json`` output (guard None/empty)."""
    text = (text or "").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    if data is None:
        return []
    if isinstance(data, dict):
        data = [data]
    out: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        out.append(
            {
                "name": item.get("Name") or item.get("FriendlyName") or item.get("name"),
                "manufacturer": item.get("Manufacturer") or item.get("manufacturer"),
                "status": item.get("Status") or item.get("status"),
                "pnp_class": item.get("PNPClass") or item.get("pnp_class"),
                "device_id": item.get("DeviceID") or item.get("InstanceId") or item.get("device_id"),
                "service": item.get("Service") or item.get("service"),
                "present": item.get("Present", item.get("present")),
            }
        )
    return out


def enumerate_windows_cim_devices(timeout_s: float = 10.0) -> dict[str, Any]:
    """Read-only Windows imaging-device inventory through PowerShell CIM."""
    if not is_windows():
        return {"ok": False, "error": "not_running_on_windows", "devices": []}
    cmd = [
        "powershell",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "Get-CimInstance Win32_PnPEntity | Where-Object { $_.PNPClass -in @('Camera','Image') } | "
        "Select-Object Name,Manufacturer,Status,PNPClass,DeviceID,Service,Present | ConvertTo-Json -Depth 3",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "devices": []}
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout or "").strip()[:500], "devices": []}
    return {"ok": True, "devices": parse_cim_camera_json(proc.stdout)}


def _directshow_names() -> Optional[list[str]]:
    """Optional DirectShow friendly names in OpenCV DSHOW index order via pygrabber."""
    try:
        from pygrabber.dshow_graph import FilterGraph  # type: ignore

        return list(FilterGraph().get_input_devices())
    except Exception:
        return None


def _fourcc_to_str(value: Any) -> str:
    try:
        iv = int(value)
        if iv == 0:
            return ""
        return iv.to_bytes(4, "little").decode("ascii", errors="replace").strip("\x00")
    except Exception:
        return str(value) if value else ""


def _guid_to_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip().strip("{}").replace("\x00", "")
        if s.lower() in ("", "-1", "0", "00000000-0000-0000-0000-000000000000"):
            return None
        return s
    try:
        f = float(value)
        if f <= 0:
            return None
        return str(int(f))
    except Exception:
        s = str(value).strip()
        if s.lower() in ("", "-1", "0"):
            return None
        return s


def open_windows_capture(index: int, backend: str = "dshow"):
    """Open an OpenCV capture using the requested Windows backend (imported lazily)."""
    import cv2

    api_name = _WINDOWS_BACKEND_API.get(str(backend).lower())
    if api_name is None:
        raise CameraError(f"unsupported Windows camera backend {backend!r}")
    api = getattr(cv2, api_name)
    return cv2.VideoCapture(int(index), api)


def _probe_one_index(
    index: int,
    *,
    backend: str = "dshow",
    capture_factory: Optional[Callable[[int, str], Any]] = None,
    modes: Optional[list[tuple[int, int, float]]] = None,
    initial: Optional[tuple[int, int, float, str]] = None,
) -> Optional[dict[str, Any]]:
    import cv2

    factory = capture_factory or open_windows_capture
    try:
        cap = factory(index, backend)
    except Exception:
        return None
    if cap is None or not cap.isOpened():
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        return None
    info: dict[str, Any] = {
        "opencv_index": int(index),
        "backend": backend,
        "guid": None,
        "reported_width": None,
        "reported_height": None,
        "reported_fps": None,
        "reported_fourcc": None,
        "first_frame_ok": False,
        "tested_modes": [],
    }
    try:
        if initial is not None:
            w, h, fps, fourcc = initial
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(fourcc)[:4].ljust(4)))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(w))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(h))
            cap.set(cv2.CAP_PROP_FPS, float(fps))
        info["reported_width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        info["reported_height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        info["reported_fps"] = float(cap.get(cv2.CAP_PROP_FPS))
        info["reported_fourcc"] = _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
        try:
            if hasattr(cv2, "CAP_PROP_GUID"):
                info["guid"] = _guid_to_str(cap.get(cv2.CAP_PROP_GUID))
        except Exception:
            pass
        ok, frame = cap.read()
        info["first_frame_ok"] = bool(ok and frame is not None)
        if ok and frame is not None:
            info["first_frame_shape"] = list(frame.shape)
        for w, h, fps in modes or []:
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(w))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(h))
                cap.set(cv2.CAP_PROP_FPS, float(fps))
                ok2, frame2 = cap.read()
                info["tested_modes"].append(
                    {
                        "requested": [w, h, fps],
                        "actual": [
                            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                            float(cap.get(cv2.CAP_PROP_FPS)),
                        ],
                        "frame_ok": bool(ok2 and frame2 is not None),
                        "fourcc": _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)),
                    }
                )
            except Exception as exc:
                info["tested_modes"].append({"requested": [w, h, fps], "error": f"{type(exc).__name__}: {exc}"})
    finally:
        try:
            cap.release()
        except Exception:
            pass
    return info


def probe_windows_cameras(
    *,
    indices: Optional[list[int]] = None,
    backend: str = "dshow",
    max_indices: int = 8,
    capture_factory: Optional[Callable[[int, str], Any]] = None,
    run_cim: bool = True,
    test_modes: bool = True,
) -> dict[str, Any]:
    """Diagnostic entry point: CIM device inventory + OpenCV index probing.

    On Windows, run ``python -m real_robot camera-probe --windows``.  Supported modes are
    probed by requesting common combinations and reading back what the driver negotiated;
    this does not claim to be an exhaustive DirectShow format enumeration.
    """
    if indices is None:
        indices = list(range(int(max_indices)))
    cim = enumerate_windows_cim_devices() if (run_cim and (capture_factory is None)) else {"ok": None, "devices": []}
    names = _directshow_names() if (run_cim and (capture_factory is None)) else None
    modes = (
        [
            (640, 480, 30.0),
            (640, 480, 15.0),
            (640, 480, 10.0),
            (1280, 720, 30.0),
            (1920, 1080, 30.0),
            (320, 240, 30.0),
        ]
        if test_modes
        else []
    )
    devices = []
    for idx in indices:
        info = _probe_one_index(
            idx,
            backend=backend,
            capture_factory=capture_factory,
            modes=modes,
            initial=(640, 480, 30.0, "MJPG"),
        )
        if info is None:
            continue
        if names is not None and idx < len(names):
            info["directshow_name"] = names[idx]
            info["directshow_name_map"] = "pygrabber"
        else:
            info["directshow_name"] = None
            info["directshow_name_map"] = None
        devices.append(info)
    return {
        "schema_version": "nosd-windows-camera-probe/1",
        "platform": sys.platform,
        "is_windows": is_windows(),
        "backend": backend,
        "cim": cim,
        "directshow_names": names,
        "devices": devices,
        "notes": [
            "GUID matching uses OpenCV CAP_PROP_GUID where the driver exposes it.",
            "If no GUID/pygrabber name mapping is available, map a PnP DeviceID to the OpenCV "
            "index once physically (cover the lens) and store both in the ignored local config.",
            "Device timestamps are not exposed by OpenCV; frame timestamps are user-space receive times.",
        ],
    }


def _normalize_guid(value: Optional[str]) -> str:
    return str(value or "").strip().strip("{}").replace("\x00", "").lower()


class WindowsCameraSource(CameraSource):
    """OpenCV DirectShow/MSMF source with stable identity preference and orientation metadata."""

    def __init__(
        self,
        cfg: CameraConfig,
        *,
        capture_factory: Optional[Callable[[int, str], Any]] = None,
        device_enum_fn: Optional[Callable[[], dict[str, Any]]] = None,
        directshow_names_fn: Optional[Callable[[], Optional[list[str]]]] = None,
        require_windows: bool = True,
    ) -> None:
        self.cfg = cfg
        self._capture_factory = capture_factory or open_windows_capture
        self._device_enum_fn = device_enum_fn or enumerate_windows_cim_devices
        self._directshow_names_fn = directshow_names_fn or _directshow_names
        self._require_windows = bool(require_windows)
        self.cap = None
        self._info: dict[str, Any] = {}
        self._opened_index: Optional[int] = None
        self._read_fail_streak = 0
        self._reopen_attempts = 0
        self.last_timestamps: dict[str, Any] = {"timestamp_source": "user_space_receive", "t_device_ns": None, "t_driver_ns": None}

    def _candidate_indices(self) -> list[int]:
        return list(range(0, 10))

    def _probe_index_identity(self, index: int) -> Optional[dict[str, Any]]:
        import cv2

        try:
            cap = self._capture_factory(index, self.cfg.windows_backend)
        except Exception:
            return None
        if cap is None or not cap.isOpened():
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            return None
        try:
            guid = None
            try:
                if hasattr(cv2, "CAP_PROP_GUID"):
                    guid = _guid_to_str(cap.get(cv2.CAP_PROP_GUID))
            except Exception:
                guid = None
            return {"index": index, "guid": guid}
        finally:
            try:
                cap.release()
            except Exception:
                pass

    def _select_index(self) -> tuple[int, str, Optional[str]]:
        """Return (index, verification_kind, observed_guid)."""
        cfg = self.cfg
        # 1) GUID exposed by the driver
        if cfg.windows_guid:
            target = _normalize_guid(cfg.windows_guid)
            for idx in self._candidate_indices():
                ident = self._probe_index_identity(idx)
                if ident and _normalize_guid(ident.get("guid")) == target:
                    return int(idx), "guid_match", ident.get("guid")
            if cfg.windows_index is None:
                raise CameraError(
                    f"camera {cfg.name!r}: no OpenCV camera reports windows_guid={cfg.windows_guid!r}; "
                    "run camera-probe --windows and update local config"
                )
        # 2) DirectShow friendly name via optional pygrabber (same order as DSHOW indices)
        names = None
        try:
            names = self._directshow_names_fn()
        except Exception:
            names = None
        if cfg.windows_expected_name and names:
            wanted = cfg.windows_expected_name.lower()
            matches = [idx for idx, name in enumerate(names) if name and wanted in str(name).lower()]
            if len(matches) > 1 and cfg.windows_index is not None and int(cfg.windows_index) in matches:
                idx = int(cfg.windows_index)
                ident = self._probe_index_identity(idx)
                return idx, "directshow_name_match", ident.get("guid") if ident else None
            if len(matches) > 1 and cfg.windows_index is None:
                raise CameraError(
                    f"camera {cfg.name!r}: DirectShow name {cfg.windows_expected_name!r} matches multiple indices {matches!r}; "
                    "set explicit windows_index in local config"
                )
            if matches:
                idx = matches[0]
                observed_guid = None
                ident = self._probe_index_identity(idx)
                if ident:
                    observed_guid = ident.get("guid")
                return int(idx), "directshow_name_match", observed_guid
            if cfg.windows_index is None:
                raise CameraError(
                    f"camera {cfg.name!r}: no DirectShow device name contains {cfg.windows_expected_name!r}; "
                    f"available={names!r}"
                )
        # 3) explicit index fallback (identity unverified)
        if cfg.windows_index is not None:
            if cfg.windows_device_id:
                try:
                    enum = self._device_enum_fn()
                    devices = enum.get("devices", []) if isinstance(enum, dict) else []
                    if enum.get("ok") and devices:
                        ids = [str(d.get("device_id") or "") for d in devices]
                        if not any(cfg.windows_device_id == x for x in ids):
                            raise CameraError(
                                f"camera {cfg.name!r}: windows_device_id={cfg.windows_device_id!r} not present in "
                                f"current PnP inventory {ids!r}"
                            )
                except CameraError:
                    raise
                except Exception:
                    pass
            ident = self._probe_index_identity(int(cfg.windows_index))
            if ident is None:
                raise CameraError(f"camera {cfg.name!r}: cannot open Windows camera index {cfg.windows_index}")
            return int(cfg.windows_index), "index_fallback_unverified", ident.get("guid")
        raise CameraError(
            f"camera {cfg.name!r}: no usable Windows camera identity; set windows_guid (preferred), "
            "windows_expected_name or windows_index in local config"
        )

    def _open_capture_index(self, index: int):
        import cv2

        cap = self._capture_factory(index, self.cfg.windows_backend)
        if cap is None or not cap.isOpened():
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            return None
        fourcc = (self.cfg.fourcc or self.cfg.pixel_format or "MJPG")[:4].ljust(4)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.cfg.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.cfg.height))
        cap.set(cv2.CAP_PROP_FPS, float(self.cfg.fps))
        ok, _ = cap.read()
        if not ok:
            try:
                cap.release()
            except Exception:
                pass
            return None
        return cap

    def _reopen_after_failure(self) -> None:
        old, self.cap = self.cap, None
        if old is not None:
            try:
                old.release()
            except Exception:
                pass
        if self._opened_index is None:
            return
        self._reopen_attempts += 1
        cap = self._open_capture_index(self._opened_index)
        if cap is not None:
            self.cap = cap
            self._read_fail_streak = 0

    def open(self) -> None:
        if self._require_windows and not is_windows():
            raise CameraError(
                f"camera {self.cfg.name!r}: source='windows' requires Windows; use source='synthetic' for tests"
            )
        import cv2

        index, verification, observed_guid = self._select_index()
        cap = self._open_capture_index(index)
        if cap is None:
            raise CameraError(f"camera {self.cfg.name!r}: failed to open Windows camera index {index}")
        self.cap = cap
        self._opened_index = int(index)
        self._read_fail_streak = 0
        actual_fourcc = _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
        self._info = {
            "device_by_path": self.cfg.device_by_path,
            "device_fallback": self.cfg.device_fallback,
            "resolved_path": f"windows:{self.cfg.windows_backend}:{index}",
            "path_source": verification,
            "requested_width": self.cfg.width,
            "requested_height": self.cfg.height,
            "requested_fps": self.cfg.fps,
            "requested_fourcc": self.cfg.fourcc,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "actual_fps_reported": float(cap.get(cv2.CAP_PROP_FPS)),
            "fourcc": actual_fourcc,
            "pixel_format": actual_fourcc or self.cfg.pixel_format,
            "backend": f"opencv_{self.cfg.windows_backend}",
            "opened_index": int(index),
            "windows_identity_verification": verification,
            "windows_device_id": self.cfg.windows_device_id,
            "windows_expected_name": self.cfg.windows_expected_name,
            "windows_guid_observed": observed_guid,
            "timestamp_source": "user_space_receive",
            "supports_device_timestamps": False,
            "orientation": {
                "rotate_deg": int(self.cfg.rotate_deg),
                "flip_h": bool(self.cfg.flip_h),
                "flip_v": bool(self.cfg.flip_v),
            },
        }

    def read(self):
        if self.cap is None:
            self._read_fail_streak += 1
            if self._read_fail_streak >= 15:
                self._read_fail_streak = 0
                self._reopen_after_failure()
            time.sleep(0.02)
            return None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self._read_fail_streak += 1
            if self._read_fail_streak >= 5:
                self._read_fail_streak = 0
                self._reopen_after_failure()
            time.sleep(0.02)
            return None
        self._read_fail_streak = 0
        t_mono = time.monotonic_ns()
        self.last_timestamps = {
            "timestamp_source": "user_space_receive",
            "t_device_ns": None,
            "t_driver_ns": None,
            "read_return_mono_ns": t_mono,
        }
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
