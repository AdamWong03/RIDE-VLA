"""Offline tests for the real pymycobot control backend, transport and config gates.

All tests use FakePymycobotTransport or a fake MyCobot factory; nothing touches the real
serial device or sends robot motion.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from real_robot.config import RobotConfig, SafetyProfile, load_config, mock_config, validate_real_safety_profile
from real_robot.control_backend import (
    FakePymycobotTransport,
    PlannedPymycobotControlBackend,
    PymycobotControlBackend,
    PymycobotTransport,
)
from real_robot.recorder import EpisodeWriter
from real_robot.robot import (
    HardwareWriteDisabled,
    RobotError,
    RobotInterface,
    RobotReadError,
    SerialLockError,
    SingleInstanceLock,
    UnsafeActionError,
)
from real_robot.types import Action

REAL_PROFILE_JOINT_MIN = (-90.0, -90.0, -150.0, -145.0, -165.0, -180.0)
REAL_PROFILE_JOINT_MAX = (90.0, 90.0, 150.0, 145.0, 165.0, 180.0)


def _profile(**overrides):
    base = SafetyProfile(
        profile_id="control-offline-test",
        verified=True,
        verified_by="offline-test",
        verified_at="2026-12-17T00:00:00+08:00",
        joint_min_deg=REAL_PROFILE_JOINT_MIN,
        joint_max_deg=REAL_PROFILE_JOINT_MAX,
        workspace_min_mm=(-300.0, -300.0, 0.0),
        workspace_max_mm=(300.0, 300.0, 400.0),
        max_joint_step_deg=10.0,
        max_gripper_step=25.0,
        gripper_min=0.0,
        gripper_max=100.0,
        allowed_error_codes=(0,),
        max_state_age_s=2.0,
        max_command_rate_hz=50.0,
    )
    return replace(base, **overrides)


def test_control_backend_dispatches_and_records_requested_dispatched_feedback(tmp_path):
    transport = FakePymycobotTransport(latency_s=0.0005)
    backend = PymycobotControlBackend(transport, speed=30, gripper_speed=50)
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    state = robot.read_state()
    assert state.source == "pymycobot-control"
    action = Action((state.joints_deg[0] + 2.0, state.joints_deg[1], state.joints_deg[2], state.joints_deg[3], state.joints_deg[4], state.joints_deg[5]), 90.0)
    res = robot.request_action(action, source="teleop", state_hint=state)
    assert res.accepted and res.dispatched and not res.dry_run
    assert res.action == action
    assert res.dispatched_action == action
    assert res.t_request_mono_ns <= res.t_validate_mono_ns <= res.dispatch_started_mono_ns <= res.t_dispatch_mono_ns
    assert res.feedback_state is not None
    assert res.feedback_t_mono_ns == res.feedback_state.t_mono_ns
    assert res.feedback_state.joints_deg[0] == state.joints_deg[0] + 2.0
    assert res.feedback_state.gripper_value == 90.0
    trace = res.dispatch_trace
    assert trace is not None and not trace["partial_dispatch"]
    assert trace["transport"] == "fake_pymycobot_transport"
    assert trace["angles_command_completed"] and trace["gripper_command_completed"]
    assert trace["requested_action"] == action.as_dict() and trace["dispatched_action"] == action.as_dict()
    assert len(trace["calls"]) == 2
    c1, c2 = trace["calls"]
    assert c1["method"] == "send_angles" and c1["speed"] == 30 and c1["ok"]
    assert c2["method"] == "set_gripper_value" and c2["speed"] == 50 and c2["ok"]
    assert c1["started_mono_ns"] <= c1["completed_mono_ns"] <= c2["started_mono_ns"] <= c2["completed_mono_ns"]
    assert trace["send_started_mono_ns"] == c1["started_mono_ns"] or trace["send_started_mono_ns"] <= c1["started_mono_ns"]
    assert trace["send_completed_mono_ns"] == c2["completed_mono_ns"]
    assert [c["method"] for c in transport.calls] == ["send_angles", "set_gripper_value"]
    assert transport.stop_calls == []

    # execution record (existing Recorder format) contains requested, dispatched, feedback + timestamps
    cfg = mock_config(verified_safety=True, num_cameras=0)
    writer = EpisodeWriter(cfg, task_id="t", instruction="i", cameras=[], episodes_dir=tmp_path, episode_id="ep_ctrl", dry_run=False, write_enabled=True)
    writer.submit_robot_state(state)
    writer.record_action(res, source="teleop", raw_input={"test": True})
    writer.mark_success(True)
    meta = writer.finalize(status="completed")
    assert meta["counts"]["actions_dispatched"] == 1
    rec = json.loads((tmp_path / "ep_ctrl" / "actions.jsonl").read_text().splitlines()[0])
    assert rec["requested"] == action.as_dict()
    assert rec["dispatched_action"] == action.as_dict()
    assert rec["dispatched"] is True and rec["accepted"] is True and rec["dry_run"] is False
    assert rec["feedback_state"]["joints_deg"][0] == state.joints_deg[0] + 2.0
    assert isinstance(rec["t_request_mono_ns"], int) and isinstance(rec["t_dispatch_mono_ns"], int)
    assert isinstance(rec["dispatch_started_mono_ns"], int) and isinstance(rec["dispatch_completed_mono_ns"], int)
    assert rec["dispatch_trace"]["calls"][0]["method"] == "send_angles"


def test_backend_alias_is_compatible():
    assert PlannedPymycobotControlBackend is PymycobotControlBackend
    backend = PlannedPymycobotControlBackend(FakePymycobotTransport())
    assert backend.name == "pymycobot-control" and backend.supports_writes


def test_gripper_target_is_normalized_to_device_integer_resolution():
    transport = FakePymycobotTransport()
    backend = PymycobotControlBackend(transport)
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    state = robot.read_state()
    res = robot.request_action(Action(state.joints_deg, 72.6), state_hint=state)
    assert res.accepted and res.dispatched
    # 72.6 rounds to 73.0 at the interface so requested == dispatched in records.
    assert res.action.gripper_target == 73.0
    assert res.dispatched_action.gripper_target == 73.0
    assert transport.calls[-1]["gripper_value"] == 73.0
    # Direct backend call also normalizes and records quantization in trace.
    sent = backend.apply_action(Action(state.joints_deg, 72.6))
    assert sent.gripper_target == 73.0
    assert backend.last_dispatch_trace["gripper_quantized"] is True
    assert backend.last_dispatch_trace["requested_gripper_value"] == 72.6


def test_partial_dispatch_gripper_failure_is_recorded_not_hidden():
    transport = FakePymycobotTransport()
    backend = PymycobotControlBackend(transport)
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    state = robot.read_state()
    transport.fail_gripper_next = True
    action = Action(state.joints_deg, 80.0)
    res = robot.request_action(action, state_hint=state)
    assert res.accepted is False and res.dispatched is True
    assert res.dispatched_action == action
    assert any(v.startswith("dispatch_failed") for v in res.violations)
    assert res.note.startswith("partial_dispatch")
    assert robot.stopped is True  # failed/partial dispatch latches the interface
    trace = res.dispatch_trace
    assert trace["partial_dispatch"] is True
    assert trace["angles_command_completed"] is True
    assert trace["gripper_command_completed"] is False
    assert trace["calls"][0]["ok"] is True and trace["calls"][1]["ok"] is False
    # joint command was actually sent before gripper failure
    assert transport.joints_deg[0] == state.joints_deg[0]
    assert transport.calls[0]["method"] == "send_angles"


def test_angle_command_failure_is_not_dispatched():
    transport = FakePymycobotTransport()
    backend = PymycobotControlBackend(transport)
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    state = robot.read_state()
    transport.fail_angles_next = True
    res = robot.request_action(Action(state.joints_deg, 80.0), state_hint=state)
    assert res.accepted is False and res.dispatched is False and res.dispatched_action is None
    assert res.dispatch_trace["partial_dispatch"] is False
    assert res.dispatch_trace["angles_command_completed"] is False
    assert len(transport.calls) == 1 and transport.calls[0]["ok"] is False
    assert robot.stopped is True


def test_feedback_read_failure_after_dispatch_latches_stop():
    class FeedbackFailTransport(FakePymycobotTransport):
        def set_gripper_value(self, gripper_value, speed):
            out = super().set_gripper_value(gripper_value, speed)
            self.disconnected = True
            return out

    transport = FeedbackFailTransport()
    backend = PymycobotControlBackend(transport)
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    state = robot.read_state()
    res = robot.request_action(Action(state.joints_deg, 80.0), state_hint=state)
    assert res.accepted and res.dispatched
    assert "feedback_read_failed" in res.note and "robot_stop_latched" in res.note
    assert robot.stopped is True
    res2 = robot.request_action(Action(state.joints_deg, 80.0), state_hint=state)
    assert not res2.accepted and "robot_stopped_latched" in res2.violations


def test_unverified_profile_cannot_enable_write_even_with_control_backend():
    transport = FakePymycobotTransport()
    backend = PymycobotControlBackend(transport)
    with pytest.raises(UnsafeActionError):
        RobotInterface(backend, SafetyProfile(verified=False), allow_write=True)
    # default dry-run still rejects every action at safety layer
    robot = RobotInterface(backend, SafetyProfile(verified=False))
    state = robot.read_state()
    res = robot.request_action(Action(state.joints_deg, state.gripper_value), state_hint=state)
    assert not res.accepted and any(v.startswith("safety_profile_unverified") for v in res.violations)
    assert transport.calls == []


def test_safe_stop_latches_and_calls_official_stop_with_trace():
    transport = FakePymycobotTransport()
    backend = PymycobotControlBackend(transport)
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    state = robot.read_state()
    out = robot.safe_stop("operator_requested")
    assert out["latched"] is True and out["backend_stop_called"] is True
    assert out["error"] is None
    assert transport.stop_calls and transport.stop_calls[0]["method"] == "stop" and transport.stop_calls[0]["ok"]
    trace = out["backend_trace"]
    assert trace is not None and trace["stop_called"] is True and trace["method"] == "stop"
    assert trace["stop_requested_reason"] == "operator_requested"
    assert trace["completed_mono_ns"] >= trace["started_mono_ns"]
    res = robot.request_action(Action(state.joints_deg, state.gripper_value), state_hint=state)
    assert not res.accepted and "robot_stopped_latched" in res.violations
    robot.reset_stop()
    res2 = robot.request_action(Action(state.joints_deg, 82.0), state_hint=state)
    assert res2.accepted and res2.dispatched


def test_safe_stop_transport_failure_is_reported_and_latched():
    transport = FakePymycobotTransport()
    backend = PymycobotControlBackend(transport)
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    robot.read_state()
    transport.fail_stop_next = True
    out = robot.safe_stop("stop_failure_test")
    assert out["latched"] is True and out["backend_stop_called"] is False
    assert "injected stop failure" in (out["error"] or "")
    assert out["backend_trace"]["stop_called"] is False and out["backend_trace"]["error"]


def test_transport_disconnect_and_invalid_state_are_rejected():
    transport = FakePymycobotTransport()
    backend = PymycobotControlBackend(transport)
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    transport.disconnected = True
    with pytest.raises(RobotReadError):
        robot.read_state()
    res = robot.request_action(Action((0, 0, 0, 0, 0, 0), 50.0))
    assert not res.accepted and any(v.startswith("state_unavailable") for v in res.violations)
    transport.disconnected = False
    # invalid cyclic kinematics configuration returns bad coords -> invalid state
    transport.joints_deg = (float("nan"), 0, 0, 0, 0, 0)
    with pytest.raises(RobotReadError):
        robot.read_state()


def test_backend_rejects_profile_joint_bounds_outside_firmware_limits_and_checks_limits_present():
    transport = FakePymycobotTransport()
    over = _profile(joint_max_deg=(90.0, 140.0, 150.0, 145.0, 165.0, 180.0))
    with pytest.raises(UnsafeActionError) as ei:
        PymycobotControlBackend(transport, safety_profile=over)
    assert "exceed firmware limits" in str(ei.value)
    assert transport.limit_calls == 1

    class NoLimits(FakePymycobotTransport):
        def get_joint_limits(self):
            raise OSError("no firmware limit reply")

    with pytest.raises(RobotError) as ei2:
        PymycobotControlBackend(NoLimits(), safety_profile=_profile())
    assert "failed to read firmware joint limits" in str(ei2.value)


def test_real_transport_forwards_only_expected_calls_closes_and_releases_lock(tmp_path):
    port = tmp_path / "ttyUSB1"
    port.write_text("fake-port", encoding="utf-8")
    lock_path = tmp_path / "locks" / "robot.lock"
    cfg = RobotConfig(port=str(port), lock_path=str(lock_path), baud=1000000, timeout_s=0.35)
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class FakeMc:
        def __init__(self, port_arg, baud, timeout=0.1):
            calls.append(("__init__", (port_arg, baud), {"timeout": timeout}))
            # transport must hold the single-instance lock before constructing MyCobot
            probe = SingleInstanceLock(str(lock_path))
            with pytest.raises(SerialLockError):
                probe.acquire()
            self.closed = False
            self.joint_limits = {1: (-168.0, 168.0), 2: (-135.0, 135.0), 3: (-150.0, 150.0), 4: (-145.0, 145.0), 5: (-165.0, 165.0), 6: (-180.0, 180.0)}

        def __getattr__(self, name):
            def method(*args, **kwargs):
                calls.append((name, args, kwargs))
                if name == "get_joint_min_angle":
                    return self.joint_limits[int(args[0])][0]
                if name == "get_joint_max_angle":
                    return self.joint_limits[int(args[0])][1]
                if name == "get_error_information":
                    return 0
                if name in ("get_angles_coords",):
                    return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0, 100.0, 0.0, 0.0, 0.0]
                if name == "get_fresh_mode":
                    return 1
                if name in ("is_moving", "is_paused"):
                    return 0
                if name in ("is_power_on", "is_controller_connected"):
                    return 1
                if name == "get_gripper_value":
                    return 90
                return None

            return method

        def close(self):
            calls.append(("close", (), {}))
            self.closed = True

    tr = PymycobotTransport(cfg, mc_factory=FakeMc)
    assert calls[0] == ("__init__", (str(port), 1000000), {"timeout": 0.35})
    # getters forward
    assert tr.get_error_information() == 0
    assert tr.is_moving() == 0
    assert tr.get_joint_limits() == [(-168.0, 168.0), (-135.0, 135.0), (-150.0, 150.0), (-145.0, 145.0), (-165.0, 165.0), (-180.0, 180.0)]
    # write forwarding: absolute angles + integer-quantized gripper; stop -> official stop
    tr.send_angles([1.5, 2.5, -3.5, 4.5, 5.5, 6.5], 30)
    tr.set_gripper_value(42.6, 50)
    tr.stop()
    assert ("send_angles", ([1.5, 2.5, -3.5, 4.5, 5.5, 6.5], 30), {}) in calls
    assert ("set_gripper_value", (43, 50), {}) in calls
    assert ("stop", (), {}) in calls
    # forbidden APIs are not exposed as methods on the transport
    for forbidden in ("clear_error_information", "set_fresh_mode", "send_radians", "power_on", "set_gripper_calibration", "release_all_servos"):
        assert not hasattr(tr, forbidden)
    # lock held while transport is open
    probe = SingleInstanceLock(str(lock_path))
    with pytest.raises(SerialLockError):
        probe.acquire()
    tr.close()
    assert ("close", (), {}) in calls
    with pytest.raises(RobotReadError):
        tr.get_error_information()
    # lock released after close
    probe.acquire()
    probe.release()
    with pytest.raises(RobotReadError):
        tr.get_error_information()


def test_real_transport_missing_port_and_lock_contention_do_not_construct_mc(tmp_path):
    calls: list[str] = []

    def factory(*args, **kwargs):
        calls.append("constructed")
        raise AssertionError("factory must not be called")

    missing_cfg = RobotConfig(port=str(tmp_path / "missing"), lock_path=str(tmp_path / "missing.lock"))
    with pytest.raises(RobotReadError):
        PymycobotTransport(missing_cfg, mc_factory=factory)
    assert calls == []
    # missing-port failure must release the lock
    probe = SingleInstanceLock(str(missing_cfg.lock_path))
    probe.acquire()
    probe.release()

    port = tmp_path / "tty"
    port.write_text("x", encoding="utf-8")
    lock_path = tmp_path / "held.lock"
    holder = SingleInstanceLock(str(lock_path))
    holder.acquire()
    cfg = RobotConfig(port=str(port), lock_path=str(lock_path))
    try:
        with pytest.raises(SerialLockError):
            PymycobotTransport(cfg, mc_factory=factory)
        assert calls == []
    finally:
        holder.release()


def _verified_raw_config() -> dict[str, Any]:
    raw = yaml.safe_load(Path("configs/real_robot/jetcobot.yaml").read_text(encoding="utf-8"))
    raw["robot"]["allow_hardware_writes"] = True
    raw["safety"].update(
        {
            "profile_id": "jetcobot-onsite-test",
            "verified": True,
            "verified_by": "onsite-operator",
            "verified_at": "2026-12-17T12:00:00+08:00",
            "joint_min_deg": list(REAL_PROFILE_JOINT_MIN),
            "joint_max_deg": list(REAL_PROFILE_JOINT_MAX),
            "workspace_min_mm": [-300.0, -300.0, 0.0],
            "workspace_max_mm": [300.0, 300.0, 400.0],
            "max_joint_step_deg": 10.0,
            "max_gripper_step": 25.0,
            "gripper_min": 0.0,
            "gripper_max": 100.0,
            "allowed_error_codes": [0],
            "require_power_on": True,
            "require_controller_connected": True,
            "max_state_age_s": 2.0,
            "max_command_rate_hz": 50.0,
        }
    )
    return raw


def test_real_config_default_blocks_writes_and_verified_config_wires_control_backend(tmp_path, monkeypatch):
    real_cfg = load_config("configs/real_robot/jetcobot.yaml")
    assert real_cfg.robot.allow_hardware_writes is False
    assert real_cfg.safety.verified is False
    with pytest.raises(HardwareWriteDisabled):
        RobotInterface.from_config(real_cfg, allow_write=True)
    # config loading still forbids enabling writes without a complete verified profile
    raw = (tmp_path / "bad.yaml")
    base = Path("configs/real_robot/jetcobot.yaml").read_text(encoding="utf-8")
    raw.write_text(base.replace("allow_hardware_writes: false", "allow_hardware_writes: true"), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(raw)
    raw.write_text(base.replace("verified: false", "verified: true"), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(raw)

    good = _verified_raw_config()
    good_path = tmp_path / "jetcobot.local.yaml"
    good_path.write_text(yaml.safe_dump(good), encoding="utf-8")
    cfg = load_config(good_path)
    assert cfg.robot.allow_hardware_writes is True and cfg.safety.verified is True
    validate_real_safety_profile(cfg.safety)

    import real_robot.control_backend as cb

    fake = FakePymycobotTransport()
    monkeypatch.setattr(cb, "PymycobotTransport", lambda _cfg: fake)
    robot = RobotInterface.from_config(cfg)
    try:
        assert robot.allow_write is True and robot.dry_run is False
        assert robot.backend_label == "pymycobot-control"
        assert robot.backend.name == "pymycobot-control"
        state = robot.read_state()
        action = Action(
            (state.joints_deg[0] + 2.0, *state.joints_deg[1:]),
            90.0,
        )
        res = robot.request_action(action, source="teleop", state_hint=state)
        assert res.accepted and res.dispatched and not res.dry_run
        assert [c["method"] for c in fake.calls] == ["send_angles", "set_gripper_value"]
    finally:
        robot.close()
    assert fake.closed is True

    # Profile bounds outside firmware limits fail during control backend construction and
    # close/release the transport.
    over = _verified_raw_config()
    over["safety"]["joint_max_deg"] = [90.0, 140.0, 150.0, 145.0, 165.0, 180.0]
    over_path = tmp_path / "over.local.yaml"
    over_path.write_text(yaml.safe_dump(over), encoding="utf-8")
    cfg_over = load_config(over_path)
    fake2 = FakePymycobotTransport()
    monkeypatch.setattr(cb, "PymycobotTransport", lambda _cfg: fake2)
    with pytest.raises(UnsafeActionError):
        RobotInterface.from_config(cfg_over)
    assert fake2.closed is True


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.update(profile_id="unverified-jetcobot-on-site"),
        lambda s: s.update(profile_id="mock-test-only"),
        lambda s: s.update(verified_by=None),
        lambda s: s.update(verified_at=""),
        lambda s: s.update(joint_min_deg=None),
        lambda s: s.update(max_joint_step_deg=0),
        lambda s: s.update(max_gripper_step=None),
        lambda s: s.update(workspace_min_mm=None),
        lambda s: s.update(gripper_min=100.0, gripper_max=20.0),
        lambda s: s.update(allowed_error_codes=[0, 2]),
        lambda s: s.update(require_power_on=False),
        lambda s: s.update(max_command_rate_hz=0),
    ],
)
def test_verified_real_profile_validation_rejects_incomplete_or_dangerous_profiles(tmp_path, mutate):
    raw = _verified_raw_config()
    mutate(raw["safety"])
    path = tmp_path / "bad.local.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_mock_config_verified_profile_still_rejected_if_used_with_real_backend(tmp_path):
    cfg = mock_config(verified_safety=True)
    raw = cfg.to_dict()
    raw["robot"]["backend"] = "pymycobot"
    path = tmp_path / "mock_as_real.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)
