"""Offline tests for the planned real control backend design and mock transport."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from real_robot.config import SafetyProfile, load_config, mock_config
from real_robot.control_backend import FakePymycobotTransport, PlannedPymycobotControlBackend
from real_robot.recorder import EpisodeWriter
from real_robot.robot import HardwareWriteDisabled, RobotInterface, RobotReadError, UnsafeActionError
from real_robot.types import Action


def _profile(**overrides):
    base = SafetyProfile(
        profile_id="control-offline-test",
        verified=True,
        joint_min_deg=(-90.0, -90.0, -150.0, -145.0, -165.0, -180.0),
        joint_max_deg=(90.0, 90.0, 150.0, 145.0, 165.0, 180.0),
        workspace_min_mm=(-300.0, -300.0, 0.0),
        workspace_max_mm=(300.0, 300.0, 400.0),
        max_joint_step_deg=10.0,
        max_gripper_step=25.0,
        allowed_error_codes=(0,),
        max_state_age_s=2.0,
        max_command_rate_hz=50.0,
    )
    return replace(base, **overrides)


def test_planned_backend_dispatches_and_records_requested_dispatched_feedback(tmp_path):
    transport = FakePymycobotTransport(latency_s=0.0005)
    backend = PlannedPymycobotControlBackend(transport, speed=30, gripper_speed=50)
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    state = robot.read_state()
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
    assert trace["angles_command_completed"] and trace["gripper_command_completed"]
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


def test_partial_dispatch_gripper_failure_is_recorded_not_hidden():
    transport = FakePymycobotTransport()
    backend = PlannedPymycobotControlBackend(transport)
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    state = robot.read_state()
    transport.fail_gripper_next = True
    action = Action(state.joints_deg, 80.0)
    res = robot.request_action(action, state_hint=state)
    assert res.accepted is False and res.dispatched is True
    assert res.dispatched_action == action
    assert any(v.startswith("dispatch_failed") for v in res.violations)
    assert res.note.startswith("partial_dispatch")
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
    backend = PlannedPymycobotControlBackend(transport)
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    state = robot.read_state()
    transport.fail_angles_next = True
    res = robot.request_action(Action(state.joints_deg, 80.0), state_hint=state)
    assert res.accepted is False and res.dispatched is False and res.dispatched_action is None
    assert res.dispatch_trace["partial_dispatch"] is False
    assert res.dispatch_trace["angles_command_completed"] is False
    assert len(transport.calls) == 1 and transport.calls[0]["ok"] is False


def test_unverified_profile_cannot_enable_write_even_with_planned_backend():
    transport = FakePymycobotTransport()
    backend = PlannedPymycobotControlBackend(transport)
    with pytest.raises(UnsafeActionError):
        RobotInterface(backend, SafetyProfile(verified=False), allow_write=True)
    # default dry-run still rejects every action at safety layer
    robot = RobotInterface(backend, SafetyProfile(verified=False))
    state = robot.read_state()
    res = robot.request_action(Action(state.joints_deg, state.gripper_value), state_hint=state)
    assert not res.accepted and any(v.startswith("safety_profile_unverified") for v in res.violations)
    assert transport.calls == []


def test_safe_stop_latches_and_does_not_guess_software_stop_api():
    transport = FakePymycobotTransport()
    backend = PlannedPymycobotControlBackend(transport)
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    state = robot.read_state()
    out = robot.safe_stop("operator_requested")
    assert out["latched"] is True and out["backend_stop_called"] is False
    assert "disabled" in (out["error"] or "")
    assert transport.stop_calls == []
    res = robot.request_action(Action(state.joints_deg, state.gripper_value), state_hint=state)
    assert not res.accepted and "robot_stopped_latched" in res.violations
    robot.reset_stop()
    res2 = robot.request_action(Action(state.joints_deg, 82.0), state_hint=state)
    assert res2.accepted and res2.dispatched


def test_transport_disconnect_and_invalid_state_are_rejected():
    transport = FakePymycobotTransport()
    backend = PlannedPymycobotControlBackend(transport)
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


def test_real_config_still_disables_writes_and_planned_backend_not_wired(tmp_path):
    real_cfg = load_config("configs/real_robot/jetcobot.yaml")
    assert real_cfg.robot.allow_hardware_writes is False
    assert real_cfg.safety.verified is False
    with pytest.raises(HardwareWriteDisabled):
        RobotInterface.from_config(real_cfg, allow_write=True)
    # config loading still forbids enabling writes / verified safety for real backend
    raw = (tmp_path / "bad.yaml")
    base = Path("configs/real_robot/jetcobot.yaml").read_text(encoding="utf-8")
    raw.write_text(base.replace("allow_hardware_writes: false", "allow_hardware_writes: true"), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(raw)
    raw.write_text(base.replace("verified: false", "verified: true"), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(raw)
    # config backend pymycobot never selects the planned offline backend (writes still disabled)
    from real_robot.robot import PymycobotReadOnlyBackend

    source = Path("real_robot/robot.py").read_text(encoding="utf-8")
    assert "PlannedPymycobotControlBackend" not in source
