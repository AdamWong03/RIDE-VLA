"""Configuration dataclasses and YAML loading for the real-robot pilot.

Safety defaults are intentionally conservative: real hardware writes are disabled and the
real-hardware safety profile is *unverified* until an on-site operator validates and fills
in limits.  The mock profile is for tests only and is never selected for a real backend.
"""

from __future__ import annotations

import copy
import hashlib
import json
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


@dataclass
class SafetyProfile:
    profile_id: str = "unverified-jetcobot-on-site"
    verified: bool = False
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
    step_up_button: int = 6  # L1
    step_down_button: int = 8  # L2
    select_button: int = 10
    start_button: int = 11
    trigger_open_axis: Optional[int] = 4
    trigger_step_down_axis: Optional[int] = 5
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
    # Hard guard: an unverified profile is the only thing a real backend may load by default.
    if cfg.robot.backend != "mock" and cfg.safety.verified:
        raise ValueError(
            "refusing to load a configuration marked safety.verified=true for real hardware in this phase; "
            "real motion is disabled and unverified on-site limits must not be asserted yet"
        )
    if cfg.robot.backend == "pymycobot" and cfg.robot.allow_hardware_writes:
        raise ValueError("allow_hardware_writes must remain false in the non-motion development phase")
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
