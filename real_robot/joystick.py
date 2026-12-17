"""Linux joystick (/dev/input/js*) reader and DragonRise pilot mapping.

The mapping follows the vendor ``yahboom_joy.py`` / manual-layout notes: left stick UD->J1,
left stick LR->J2, D-pad UD->J3, right stick UD->J4, right stick LR->J5, B/X->J6 +/-,
A/Y->gripper +/- (buttons), R1->closed preset, R2->open preset, L1/left-stick-click->step
size, **L2 trigger (hold) -> deadman enable**, SELECT->reset preview to current measured state
(no motion, never an auto-home), START->recording toggle handled by the runtime.  Signs and
every button should be confirmed on site with ``joystick-probe``; this tool only reads the
device.
"""

from __future__ import annotations

import os
import select
import struct
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from .config import JoystickConfig
from .types import JOINT_DIM


@dataclass
class JsEvent:
    time_ms: int
    value: int
    kind: str  # "axis" | "button"
    number: int
    init: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class JoystickSnapshot:
    connected: bool
    device: str
    axes: dict[int, int] = field(default_factory=dict)
    buttons: dict[int, int] = field(default_factory=dict)
    last_event_mono_ns: Optional[int] = None
    events_received: int = 0
    error: Optional[str] = None
    backend: str = "linux_js"

    def to_dict(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "device": self.device,
            "axes": {str(k): int(v) for k, v in sorted(self.axes.items())},
            "buttons": {str(k): int(v) for k, v in sorted(self.buttons.items())},
            "last_event_mono_ns": self.last_event_mono_ns,
            "events_received": self.events_received,
            "error": self.error,
            "backend": self.backend,
        }


class JoystickSource:
    def poll_events(self, max_events: int = 256) -> list[JsEvent]:
        raise NotImplementedError

    def snapshot(self) -> JoystickSnapshot:
        raise NotImplementedError

    def close(self) -> None:
        return None


class LinuxJoystick(JoystickSource):
    """Read-only Linux joystick API reader (8-byte struct js_event)."""

    def __init__(self, device: str = "/dev/input/js0") -> None:
        self.device = device
        self._fd: Optional[int] = None
        self._lock = threading.RLock()
        self._axes: dict[int, int] = {}
        self._buttons: dict[int, int] = {}
        self._last_event_mono_ns: Optional[int] = None
        self._events_received = 0
        self._error: Optional[str] = None
        self._connected = False
        self.device_name = self._read_device_name(device)
        self._open()

    @staticmethod
    def _read_device_name(device: str) -> str:
        try:
            base = os.path.basename(os.path.realpath(device))
            name_path = f"/sys/class/input/{base}/device/name"
            if os.path.exists(name_path):
                return open(name_path, "r", encoding="utf-8").read().strip()
        except Exception:
            pass
        return "unknown"

    def _open(self) -> None:
        try:
            self._fd = os.open(self.device, os.O_RDONLY | os.O_NONBLOCK)
            self._error = None
            self._connected = True
        except OSError as exc:
            self._fd = None
            self._connected = False
            self._error = f"{type(exc).__name__}: {exc}"

    def poll_events(self, max_events: int = 256) -> list[JsEvent]:
        if self._fd is None:
            return []
        events: list[JsEvent] = []
        try:
            for _ in range(max_events):
                try:
                    data = os.read(self._fd, 8)
                except BlockingIOError:
                    break
                except OSError as exc:
                    # Unplugged/removed input device: close the stale fd and mark the source
                    # disconnected so the runtime safety loop latches a stop fault.
                    with self._lock:
                        self._error = f"{type(exc).__name__}: {exc}"
                        self._connected = False
                        fd, self._fd = self._fd, None
                    if fd is not None:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    break
                if not data:
                    break
                if len(data) < 8:
                    continue
                t_ms, value, typ, number = struct.unpack("<IhBB", data)
                init = bool(typ & 0x80)
                base_type = typ & 0x7F
                if base_type == 0x01:
                    kind = "button"
                    with self._lock:
                        self._buttons[int(number)] = int(value)
                elif base_type == 0x02:
                    kind = "axis"
                    with self._lock:
                        self._axes[int(number)] = int(value)
                else:
                    continue
                ev = JsEvent(time_ms=int(t_ms), value=int(value), kind=kind, number=int(number), init=init)
                events.append(ev)
                with self._lock:
                    self._events_received += 1
                    self._last_event_mono_ns = time.monotonic_ns()
                    self._error = None
        finally:
            pass
        return events

    def snapshot(self) -> JoystickSnapshot:
        with self._lock:
            return JoystickSnapshot(
                connected=bool(self._connected and self._fd is not None),
                device=self.device,
                axes=dict(self._axes),
                buttons=dict(self._buttons),
                last_event_mono_ns=self._last_event_mono_ns,
                events_received=self._events_received,
                error=self._error,
                backend="linux_js",
            )

    def close(self) -> None:
        fd, self._fd = self._fd, None
        self._connected = False
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


class MockJoystickSource(JoystickSource):
    def __init__(
        self,
        axes: Optional[dict[int, int]] = None,
        buttons: Optional[dict[int, int]] = None,
        *,
        auto_cycle_axis: Optional[int] = None,
        auto_cycle_values: tuple[int, int] = (-30000, 30000),
    ) -> None:
        self._lock = threading.RLock()
        self._axes = dict(axes or {0: 0, 1: 0, 2: 0, 3: 0, 4: -32767, 5: -32767, 6: 0, 7: 0})
        self._buttons = dict(buttons or {i: 0 for i in range(15)})
        self._connected = True
        self.events_received = 0
        self._auto_cycle_axis = auto_cycle_axis
        self._auto_cycle_values = (int(auto_cycle_values[0]), int(auto_cycle_values[1]))
        self._cycle_count = 0

    def set_state(self, axes: Optional[dict[int, int]] = None, buttons: Optional[dict[int, int]] = None) -> None:
        """Test helper: replace axes and/or buttons snapshot when the argument is not None."""
        with self._lock:
            if axes is not None:
                self._axes = {int(k): int(v) for k, v in axes.items()}
            if buttons is not None:
                self._buttons = {int(k): int(v) for k, v in buttons.items()}
            self.events_received += 1

    def set_connected(self, connected: bool) -> None:
        with self._lock:
            self._connected = bool(connected)

    def poll_events(self, max_events: int = 256) -> list[JsEvent]:
        return []

    def snapshot(self) -> JoystickSnapshot:
        with self._lock:
            axes = dict(self._axes)
            if self._auto_cycle_axis is not None:
                axes[int(self._auto_cycle_axis)] = self._auto_cycle_values[self._cycle_count % 2]
                self._cycle_count += 1
            return JoystickSnapshot(
                connected=self._connected,
                device="mock",
                axes=axes,
                buttons=dict(self._buttons),
                last_event_mono_ns=time.monotonic_ns(),
                events_received=self.events_received,
                error=None if self._connected else "mock joystick disconnected",
                backend="mock",
            )


@dataclass
class JoystickIntent:
    joint_dirs: tuple[int, ...] = (0,) * JOINT_DIM
    gripper_delta: int = 0
    gripper_set: Optional[float] = None
    step_change: int = 0
    enable: bool = False
    reset_target: bool = False
    active: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "joint_dirs": list(self.joint_dirs),
            "gripper_delta": self.gripper_delta,
            "gripper_set": self.gripper_set,
            "step_change": self.step_change,
            "enable": self.enable,
            "reset_target": self.reset_target,
            "active": self.active,
        }


class JoystickMapper:
    """Maps raw axes/buttons to joint direction, gripper and step-size intents."""

    def __init__(self, cfg: JoystickConfig) -> None:
        self.cfg = cfg

    def describe(self) -> dict[str, Any]:
        return self.cfg.to_dict()

    def compute(
        self, snapshot: JoystickSnapshot, *, gripper_open_value: float = 100.0, gripper_close_value: float = 20.0
    ) -> JoystickIntent:
        cfg = self.cfg
        ax = {int(k): int(v) for k, v in snapshot.axes.items()}
        btn = {int(k): int(v) for k, v in snapshot.buttons.items()}
        if cfg.dominant_axis:
            for a, b in cfg.dominant_axis_pairs:
                va, vb = abs(ax.get(a, 0)), abs(ax.get(b, 0))
                if va >= vb:
                    ax[b] = 0
                else:
                    ax[a] = 0
        dirs = [0] * JOINT_DIM
        for axis, binding in cfg.axis_bindings.items():
            val = ax.get(int(axis), 0) * int(binding.sign)
            if val > cfg.deadzone:
                dirs[int(binding.joint)] += 1
            elif val < -cfg.deadzone:
                dirs[int(binding.joint)] -= 1
        for button, binding in cfg.button_joint_bindings.items():
            if btn.get(int(button), 0):
                dirs[int(binding.joint)] += int(binding.delta)
        dirs = [1 if d > 0 else -1 if d < 0 else 0 for d in dirs]

        gripper_delta = (1 if btn.get(cfg.gripper_inc_button, 0) else 0) - (
            1 if btn.get(cfg.gripper_dec_button, 0) else 0
        )
        gripper_set: Optional[float] = None
        if btn.get(cfg.gripper_close_button, 0):
            gripper_set = float(gripper_close_value)
        if btn.get(cfg.gripper_open_button, 0):
            gripper_set = float(gripper_open_value)

        def trigger_pressed(axis: Optional[int], threshold: float) -> bool:
            if axis is None:
                return False
            raw = ax.get(int(axis), -32767)
            normalized = max(0.0, min(1.0, (raw / 32767.0 + 1.0) / 2.0))
            return normalized >= threshold

        if trigger_pressed(cfg.trigger_open_axis, cfg.trigger_threshold):
            gripper_set = float(gripper_open_value)

        step_change = (1 if btn.get(cfg.step_up_button, 0) else 0) - (
            1
            if (
                btn.get(cfg.step_down_button, 0)
                or trigger_pressed(cfg.trigger_step_down_axis, cfg.trigger_threshold)
            )
            else 0
        )
        # Hold-to-enable deadman: fail closed if neither enable axis nor enable button is
        # configured.  L2 must be deliberately held; releasing it stops new dispatches and
        # resets the preview target to measured state in the controller.
        enable_pressed = bool(
            (cfg.enable_button is not None and btn.get(int(cfg.enable_button), 0))
            or trigger_pressed(cfg.enable_axis, cfg.enable_axis_threshold)
        )
        reset_target = bool(btn.get(cfg.select_button, 0))
        active = bool(any(dirs) or gripper_delta or gripper_set is not None or step_change or reset_target)
        return JoystickIntent(
            joint_dirs=tuple(dirs),
            gripper_delta=gripper_delta,
            gripper_set=gripper_set,
            step_change=step_change,
            enable=enable_pressed,
            reset_target=reset_target,
            active=active,
        )


def probe_joystick(device: str, duration_s: float, *, print_events: bool = True) -> dict[str, Any]:
    """Read-only probe: snapshot initial axes/buttons and list events during ``duration_s``."""
    js = LinuxJoystick(device)
    t0 = time.monotonic_ns()
    events: list[JsEvent] = []
    try:
        # drain initial-state events immediately
        events.extend(js.poll_events(max_events=1024))
        deadline = time.monotonic() + max(0.0, float(duration_s))
        while time.monotonic() < deadline:
            r, _, _ = select.select([js._fd] if js._fd is not None else [], [], [], 0.1)
            if js._fd is not None and r:
                new_events = js.poll_events(max_events=1024)
                events.extend(new_events)
                if print_events:
                    for ev in new_events:
                        print(
                            f"event kind={ev.kind} num={ev.number} value={ev.value} init={ev.init}",
                            flush=True,
                        )
            elif js._fd is None:
                time.sleep(0.1)
        snap = js.snapshot()
    finally:
        js.close()
    return {
        "device": device,
        "device_name": js.device_name,
        "duration_s": (time.monotonic_ns() - t0) / 1e9,
        "initial_events": len(events),
        "events": [e.to_dict() for e in events],
        "snapshot": snap.to_dict(),
    }
