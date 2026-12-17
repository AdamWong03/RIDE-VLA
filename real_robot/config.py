"""Configuration dataclasses and YAML loading for the real-robot pilot.

Safety defaults are intentionally conservative: real hardware writes are disabled and the
real-hardware safety profile is *unverified* until an on-site operator validates and fills
in limits.  The mock profile is for tests only and is never selected for a real backend.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from .types import GRIPPER_MAX, GRIPPER_MIN


@dataclass
class RobotConfig:
    backend: str = "pymycobot"  # "pymycobot" | "mock"
    port: str = "/dev/mycobot"
    baud: int = 1000000
    timeout_s: float = 0.35
    allow_hardware_writes: bool = False
    lock_path: str = "/tmp/nosd_real_robot/robot_serial.lock"
    status_cache_ttl_s: float = 1.0
    # pymycobot speed parameters (1..100).  These are command parameters, not verified safe
    # motion limits; set them explicitly in a local on-site config after review/measurement.
    speed: int = 30
    gripper_speed: int = 50


@dataclass
class SafetyProfile:
    profile_id: str = "unverified-jetcobot-on-site"
    verified: bool = False
    # On-site verification audit metadata, required before loading a verified real profile.
    verified_by: Optional[str] = None
    verified_at: Optional[str] = None
    joint_min_deg: Optional[tuple[float, ...]] = None
    joint_max_deg: Optional[tuple[float, ...]] = None
    workspace_min_mm: Optional[tuple[float, float, float]] = None
    workspace_max_mm: Optional[tuple[float, float, float]] = None
    max_joint_step_deg: Optional[float] = None
    max_gripper_step: Optional[float] = None
    gripper_min: float = GRIPPER_MIN
    gripper_max: float = GRIPPER_MAX
    allowed_error_codes: tuple[int, ...] = (0,)
    require_power_on: bool = True
    require_controller_connected: bool = True
    max_state_age_s: float = 0.5
    max_command_rate_hz: float = 10.0
    # Optional orientation envelope; left unset until verified on site.
    workspace_orientation_min_deg: Optional[tuple[float, float, float]] = None
    workspace_orientation_max_deg: Optional[tuple[float, float, float]] = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["allowed_error_codes"] = list(self.allowed_error_codes)
        return d

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> "SafetyProfile":
        data = dict(data or {})
        for key in ("joint_min_deg", "joint_max_deg", "workspace_orientation_min_deg", "workspace_orientation_max_deg"):
            if data.get(key) is not None:
                data[key] = tuple(float(v) for v in data[key])
        for key in ("workspace_min_mm", "workspace_max_mm"):
            if data.get(key) is not None:
                data[key] = tuple(float(v) for v in data[key])
        if "allowed_error_codes" in data and data["allowed_error_codes"] is not None:
            data["allowed_error_codes"] = tuple(int(v) for v in data["allowed_error_codes"])
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class CameraConfig:
    name: str
    position_label: str = "unlabeled"
    source: str = "v4l2"  # "v4l2" | "windows" | "synthetic"
    device_by_path: Optional[str] = None
    device_fallback: Optional[str] = None
    width: int = 640
    height: int = 480
    fps: float = 10.0
    pixel_format: str = "YUYV"
    fourcc: str = "YUYV"
    save_format: str = "jpg"  # default "jpg" (JPEG q95); set "png" to keep lossless PNG option
    jpeg_quality: int = 95
    queue_size: int = 64
    color_order: str = "BGR"
    # Windows CameraInterface backend fields.  ``windows_device_id`` is the stable PnP
    # DeviceID (e.g. USB\VID_...); ``windows_guid`` is the DirectShow device GUID when the
    # driver exposes it (OpenCV CAP_PROP_GUID); ``windows_index`` is only a last-resort
    # fallback and should not be the primary identity.
    windows_device_id: Optional[str] = None
    windows_guid: Optional[str] = None
    windows_index: Optional[int] = None
    windows_backend: str = "dshow"  # "dshow" | "msmf"
    windows_expected_name: Optional[str] = None
    # Display-canonical orientation applied deterministically at capture time and recorded
    # in metadata (raw sensor frame before this transform is not stored).
    rotate_deg: int = 0  # clockwise: 0, 90, 180, 270
    flip_h: bool = False
    flip_v: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraConfig":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class AxisBinding:
    joint: int
    sign: int = 1


@dataclass
class MomentaryJointBinding:
    joint: int
    delta: int


@dataclass
class JoystickConfig:
    device: str = "/dev/input/js0"
    deadzone: int = 8000
    dominant_axis: bool = True
    dominant_axis_pairs: tuple[tuple[int, int], ...] = ((0, 1), (2, 3), (6, 7))
    # Raw device mapping from the vendor manual / prior device log; confirm physically with
    # ``joystick-probe`` before using it as a safety decision.  direction = +1 if raw*sign > deadzone.
    axis_bindings: dict[int, AxisBinding] = field(default_factory=dict)
    button_joint_bindings: dict[int, MomentaryJointBinding] = field(default_factory=dict)
    gripper_inc_button: int = 0  # A
    gripper_dec_button: int = 4  # Y
    gripper_close_button: int = 7  # R1 -> gripper_close_value
    gripper_open_button: int = 9  # R2 -> gripper_open_value
    step_up_button: int = 6  # L1 -> larger joint step
    step_down_button: int = 13  # left stick click -> smaller joint step (avoids L2 deadman)
    select_button: int = 10  # SELECT -> reset preview target to measured pose (no motion)
    start_button: int = 11  # legacy alias; recording uses record_toggle_button
    record_toggle_button: Optional[int] = 11  # START -> toggle recording
    mark_success_button: Optional[int] = None
    mark_failure_button: Optional[int] = None
    abort_button: Optional[int] = None
    # Hold-to-enable ("deadman") control: motion/gripper requests require L2 to be held.
    # Both the vendor's L2 trigger axis (5) and L2 button (8) are accepted as pressed.
    enable_axis: Optional[int] = 5
    enable_button: Optional[int] = 8
    enable_axis_threshold: float = 0.99
    trigger_open_axis: Optional[int] = 4  # R2 trigger -> open preset
    trigger_step_down_axis: Optional[int] = None  # deprecated; L2 axis is the deadman now
    trigger_threshold: float = 0.99

    def __post_init__(self) -> None:
        if not self.axis_bindings:
            self.axis_bindings = {
                1: AxisBinding(0, -1),  # left stick up/down -> J1
                0: AxisBinding(1, -1),  # left stick left/right -> J2
                7: AxisBinding(2, -1),  # D-pad up/down -> J3
                3: AxisBinding(3, -1),  # right stick up/down -> J4
                2: AxisBinding(4, -1),  # right stick left/right -> J5
            }
        if not self.button_joint_bindings:
            self.button_joint_bindings = {
                1: MomentaryJointBinding(5, +1),  # B -> J6+
                3: MomentaryJointBinding(5, -1),  # X -> J6-
            }

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "deadzone": self.deadzone,
            "dominant_axis": self.dominant_axis,
            "dominant_axis_pairs": [list(p) for p in self.dominant_axis_pairs],
            "axis_bindings": {str(k): asdict(v) for k, v in self.axis_bindings.items()},
            "button_joint_bindings": {str(k): asdict(v) for k, v in self.button_joint_bindings.items()},
            "gripper_inc_button": self.gripper_inc_button,
            "gripper_dec_button": self.gripper_dec_button,
            "gripper_close_button": self.gripper_close_button,
            "gripper_open_button": self.gripper_open_button,
            "step_up_button": self.step_up_button,
            "step_down_button": self.step_down_button,
            "select_button": self.select_button,
            "start_button": self.start_button,
            "record_toggle_button": self.record_toggle_button,
            "mark_success_button": self.mark_success_button,
            "mark_failure_button": self.mark_failure_button,
            "abort_button": self.abort_button,
            "enable_axis": self.enable_axis,
            "enable_button": self.enable_button,
            "enable_axis_threshold": self.enable_axis_threshold,
            "trigger_open_axis": self.trigger_open_axis,
            "trigger_step_down_axis": self.trigger_step_down_axis,
            "trigger_threshold": self.trigger_threshold,
        }

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> "JoystickConfig":
        data = dict(data or {})
        axis_bindings = {}
        for k, v in (data.pop("axis_bindings", None) or {}).items():
            axis_bindings[int(k)] = AxisBinding(joint=int(v["joint"]), sign=int(v.get("sign", 1)))
        button_bindings = {}
        for k, v in (data.pop("button_joint_bindings", None) or {}).items():
            button_bindings[int(k)] = MomentaryJointBinding(joint=int(v["joint"]), delta=int(v["delta"]))
        pairs = data.pop("dominant_axis_pairs", None)
        cfg = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        if axis_bindings:
            cfg.axis_bindings = axis_bindings
        if button_bindings:
            cfg.button_joint_bindings = button_bindings
        if pairs is not None:
            cfg.dominant_axis_pairs = tuple((int(a), int(b)) for a, b in pairs)
        return cfg


@dataclass
class TeleopConfig:
    loop_hz: float = 10.0
    step_default_deg: float = 2.0
    step_min_deg: float = 1.0
    step_max_deg: float = 3.0
    gripper_step: float = 2.0
    gripper_min: float = GRIPPER_MIN
    gripper_max: float = GRIPPER_MAX
    gripper_open_value: float = 100.0
    gripper_close_value: float = 20.0
    # Preview clamp only; never used as a safety limit.  None means no preview clamp.
    preview_joint_min_deg: Optional[tuple[float, ...]] = None
    preview_joint_max_deg: Optional[tuple[float, ...]] = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["preview_joint_min_deg"] = list(self.preview_joint_min_deg) if self.preview_joint_min_deg else None
        d["preview_joint_max_deg"] = list(self.preview_joint_max_deg) if self.preview_joint_max_deg else None
        return d

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> "TeleopConfig":
        data = dict(data or {})
        for key in ("preview_joint_min_deg", "preview_joint_max_deg"):
            if data.get(key) is not None:
                data[key] = tuple(float(v) for v in data[key])
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class RecorderConfig:
    episodes_dir: str = "data/real_robot/episodes"
    queue_size: int = 64
    flush_interval_s: float = 0.5
    default_save_format: str = "jpg"  # default JPEG q95; "png" remains supported
    operator: str = ""
    notes: str = ""


@dataclass
class ValidatorConfig:
    state_hz_nominal: float = 10.0
    max_state_gap_ms: float = 500.0
    min_state_samples: int = 2
    min_action_requests: int = 1
    max_state_jump_deg: float = 90.0
    max_action_state_skew_ms: float = 150.0
    max_camera_skew_ms: float = 50.0
    max_camera_gap_ms: float = 500.0
    max_action_step_deg: Optional[float] = None
    max_action_gripper_step: Optional[float] = None
    require_success_marked: bool = True
    decode_images: bool = True
    allow_dry_run_demonstrations: bool = False
    max_dropped_frames_per_camera: int = 0
    min_camera_frames: int = 1
    max_action_rejections: Optional[int] = None

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> "ValidatorConfig":
        return cls(**{k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__})


@dataclass
class UIConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    jpeg_quality: int = 80
    stream_fps: float = 10.0


@dataclass
class AppConfig:
    schema_version: str = "nosd-real-robot-config/1"
    robot: RobotConfig = field(default_factory=RobotConfig)
    safety: SafetyProfile = field(default_factory=SafetyProfile)
    cameras: list[CameraConfig] = field(default_factory=list)
    joystick: JoystickConfig = field(default_factory=JoystickConfig)
    teleop: TeleopConfig = field(default_factory=TeleopConfig)
    recorder: RecorderConfig = field(default_factory=RecorderConfig)
    validator: ValidatorConfig = field(default_factory=ValidatorConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "robot": asdict(self.robot),
            "safety": self.safety.to_dict(),
            "cameras": [c.to_dict() for c in self.cameras],
            "joystick": self.joystick.to_dict(),
            "teleop": self.teleop.to_dict(),
            "recorder": asdict(self.recorder),
            "validator": asdict(self.validator),
            "ui": asdict(self.ui),
        }

    def config_version(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def camera_by_name(self, name: str) -> CameraConfig:
        for cam in self.cameras:
            if cam.name == name:
                return cam
        raise KeyError(f"unknown camera {name!r}; configured={[c.name for c in self.cameras]}")


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _validate_vec3_pair(name: str, lo: Any, hi: Any) -> None:
    if not isinstance(lo, (list, tuple)) or not isinstance(hi, (list, tuple)) or len(lo) != 3 or len(hi) != 3:
        raise ValueError(f"real safety profile requires 3-element {name} min/max vectors")
    if not all(_finite_number(v) for v in (*lo, *hi)):
        raise ValueError(f"real safety profile {name} min/max must be finite numbers")
    for i, (a, b) in enumerate(zip(lo, hi)):
        if float(a) > float(b) + 1e-9:
            raise ValueError(f"real safety profile {name} min[{i}] > max[{i}]")


def validate_real_safety_profile(profile: SafetyProfile) -> None:
    """Validate a fully specified on-site safety profile before enabling real writes.

    The profile must be explicitly verified with audit metadata, must not reuse the
    unverified/mock identifiers, and must contain complete bounds.  No nominal robot limits
    are filled in implicitly here; the real control backend additionally checks joint bounds
    against the firmware's read-only limit getters before enabling writes.
    """
    if profile.verified is not True:
        raise ValueError("real hardware safety profile is not marked verified=true")
    pid = str(profile.profile_id or "").strip()
    if not pid or pid.lower().startswith("unverified") or pid.lower().startswith("mock"):
        raise ValueError("real safety profile_id must be a non-default verified on-site profile identifier")
    if not isinstance(profile.verified_by, str) or not profile.verified_by.strip():
        raise ValueError("real safety profile requires non-empty verified_by")
    if not isinstance(profile.verified_at, str) or not profile.verified_at.strip():
        raise ValueError("real safety profile requires non-empty verified_at")
    if not isinstance(profile.joint_min_deg, (list, tuple)) or not isinstance(profile.joint_max_deg, (list, tuple)):
        raise ValueError("real safety profile requires joint_min_deg and joint_max_deg")
    if len(profile.joint_min_deg) != 6 or len(profile.joint_max_deg) != 6:
        raise ValueError("real safety profile joint limits must have 6 values")
    if not all(_finite_number(v) for v in (*profile.joint_min_deg, *profile.joint_max_deg)):
        raise ValueError("real safety profile joint limits must be finite numbers")
    for j, (lo, hi) in enumerate(zip(profile.joint_min_deg, profile.joint_max_deg)):
        if float(lo) > float(hi) + 1e-9:
            raise ValueError(f"real safety profile joint J{j + 1} min > max")
    _validate_vec3_pair("workspace_min_mm/workspace_max_mm", profile.workspace_min_mm, profile.workspace_max_mm)
    if (profile.workspace_orientation_min_deg is None) != (profile.workspace_orientation_max_deg is None):
        raise ValueError("real safety profile orientation bounds must be both set or both null")
    if profile.workspace_orientation_min_deg is not None:
        _validate_vec3_pair(
            "workspace_orientation_min_deg/workspace_orientation_max_deg",
            profile.workspace_orientation_min_deg,
            profile.workspace_orientation_max_deg,
        )
    if not _finite_number(profile.max_joint_step_deg) or float(profile.max_joint_step_deg) <= 0:
        raise ValueError("real safety profile requires finite max_joint_step_deg > 0")
    if not _finite_number(profile.max_gripper_step) or float(profile.max_gripper_step) <= 0:
        raise ValueError("real safety profile requires finite max_gripper_step > 0")
    if not _finite_number(profile.gripper_min) or not _finite_number(profile.gripper_max):
        raise ValueError("real safety profile gripper_min/gripper_max must be finite")
    if not (0.0 <= float(profile.gripper_min) < float(profile.gripper_max) <= GRIPPER_MAX):
        raise ValueError("real safety profile requires 0 <= gripper_min < gripper_max <= 100 from on-site calibration")
    if not isinstance(profile.allowed_error_codes, (list, tuple)) or tuple(
        int(v) for v in profile.allowed_error_codes
    ) != (0,):
        raise ValueError("real safety profile allowed_error_codes must be exactly [0]; do not whitelist error codes")
    if profile.require_power_on is not True or profile.require_controller_connected is not True:
        raise ValueError("real safety profile must require power_on and controller_connected checks")
    if not _finite_number(profile.max_state_age_s) or float(profile.max_state_age_s) <= 0:
        raise ValueError("real safety profile requires finite max_state_age_s > 0")
    if not _finite_number(profile.max_command_rate_hz) or float(profile.max_command_rate_hz) <= 0:
        raise ValueError("real safety profile requires finite max_command_rate_hz > 0")


def load_config(path: str | Path) -> AppConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"config root must be a mapping: {path}")
    robot = RobotConfig(**{k: v for k, v in (raw.get("robot") or {}).items() if k in RobotConfig.__dataclass_fields__})
    safety = SafetyProfile.from_dict(raw.get("safety"))
    cameras = [CameraConfig.from_dict(c) for c in (raw.get("cameras") or [])]
    joystick = JoystickConfig.from_dict(raw.get("joystick"))
    teleop = TeleopConfig.from_dict(raw.get("teleop"))
    recorder = RecorderConfig(**{k: v for k, v in (raw.get("recorder") or {}).items() if k in RecorderConfig.__dataclass_fields__})
    validator = ValidatorConfig.from_dict(raw.get("validator"))
    ui = UIConfig(**{k: v for k, v in (raw.get("ui") or {}).items() if k in UIConfig.__dataclass_fields__})
    cfg = AppConfig(
        schema_version=raw.get("schema_version", "nosd-real-robot-config/1"),
        robot=robot,
        safety=safety,
        cameras=cameras,
        joystick=joystick,
        teleop=teleop,
        recorder=recorder,
        validator=validator,
        ui=ui,
    )
    if not _finite_number(robot.speed) or not (1 <= int(robot.speed) <= 100) or isinstance(robot.speed, bool):
        raise ValueError("robot.speed must be an integer within 1..100")
    if not _finite_number(robot.gripper_speed) or not (1 <= int(robot.gripper_speed) <= 100):
        raise ValueError("robot.gripper_speed must be an integer within 1..100")
    if not _finite_number(robot.status_cache_ttl_s) or float(robot.status_cache_ttl_s) < 0:
        raise ValueError("robot.status_cache_ttl_s must be a finite value >= 0")
    if cfg.robot.backend not in ("mock", "pymycobot"):
        raise ValueError(f"unknown robot backend: {cfg.robot.backend!r}")
    # Real hardware: default config is unverified dry-run/read-only.  A verified local profile
    # must be complete and carry on-site audit metadata; writes also require an explicit
    # allow_hardware_writes=true flag in that verified local config (not stored in git).
    if cfg.robot.backend != "mock":
        if cfg.safety.verified:
            validate_real_safety_profile(cfg.safety)
        if cfg.robot.allow_hardware_writes:
            if not cfg.safety.verified:
                raise ValueError("allow_hardware_writes=true requires a verified on-site safety profile")
            validate_real_safety_profile(cfg.safety)
    return cfg


def mock_config(*, verified_safety: bool = True, num_cameras: int = 1, frame_size: tuple[int, int] = (320, 240)) -> AppConfig:
    """Configuration for mock/dry-run tests and the demo UI.

    The mock safety profile has synthetic limits solely for exercising validation logic; it is
    explicitly named ``mock-test-only`` and is never used with a real backend.
    """
    width, height = frame_size
    cams = [
        CameraConfig(
            name=f"cam{i}",
            position_label=f"mock_view_{i}",
            source="synthetic",
            width=width,
            height=height,
            fps=10.0,
        )
        for i in range(num_cameras)
    ]
    safety = SafetyProfile(
        profile_id="mock-test-only",
        verified=verified_safety,
        joint_min_deg=(-90.0, -90.0, -150.0, -145.0, -165.0, -180.0) if verified_safety else None,
        joint_max_deg=(90.0, 90.0, 150.0, 145.0, 165.0, 180.0) if verified_safety else None,
        workspace_min_mm=(-300.0, -300.0, 0.0) if verified_safety else None,
        workspace_max_mm=(300.0, 300.0, 400.0) if verified_safety else None,
        max_joint_step_deg=10.0 if verified_safety else None,
        max_gripper_step=25.0 if verified_safety else None,
        allowed_error_codes=(0,),
        max_state_age_s=2.0,
        max_command_rate_hz=20.0,
    )
    cfg = AppConfig(
        robot=RobotConfig(backend="mock", allow_hardware_writes=False, lock_path="/tmp/nosd_real_robot/mock.lock"),
        safety=safety,
        cameras=cams,
        joystick=JoystickConfig(device="mock"),
        teleop=TeleopConfig(loop_hz=10.0),
        recorder=RecorderConfig(episodes_dir="data/real_robot/mock_episodes"),
        # Synthetic camera threads share the Python GIL with test processes, so their
        # scheduling jitter must not be mistaken for data-loss errors.  Drop detection is
        # still computed/report and is tested explicitly with tighter thresholds.  The
        # real-robot config keeps the strict zero-drop policy.
        validator=ValidatorConfig(
            max_state_gap_ms=1500.0,
            max_camera_gap_ms=1500.0,
            max_action_state_skew_ms=250.0,
            max_dropped_frames_per_camera=None,
        ),
    )
    return cfg


def clone_config(cfg: AppConfig) -> AppConfig:
    return copy.deepcopy(cfg)
