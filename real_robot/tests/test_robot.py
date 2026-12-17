"""Tests for RobotInterface, SafetyValidator, serial lock, and mock backend."""

from __future__ import annotations

import time
from dataclasses import replace

import pytest

from real_robot.config import SafetyProfile, mock_config
from real_robot.robot import (
    HardwareWriteDisabled,
    MockRobotBackend,
    RobotBackend,
    RobotInterface,
    RobotReadError,
    SafetyValidator,
    SerialLockError,
    SingleInstanceLock,
    UnsafeActionError,
)
from real_robot.types import Action, RobotState, now_ns


def _verified_profile(**overrides) -> SafetyProfile:
    base = SafetyProfile(
        profile_id="test-verified",
        verified=True,
        joint_min_deg=(-100.0, -100.0, -150.0, -145.0, -165.0, -180.0),
        joint_max_deg=(100.0, 100.0, 150.0, 145.0, 165.0, 180.0),
        workspace_min_mm=(-300.0, -300.0, 0.0),
        workspace_max_mm=(300.0, 300.0, 400.0),
        max_joint_step_deg=10.0,
        max_gripper_step=25.0,
        allowed_error_codes=(0,),
        max_state_age_s=0.5,
        max_command_rate_hz=100.0,
    )
    return replace(base, **overrides)


def _valid_state(**overrides) -> RobotState:
    tm, tw = now_ns()
    data = dict(
        t_mono_ns=tm,
        t_wall_ns=tw,
        joints_deg=(0.0, 10.0, -30.0, 20.0, 0.0, -20.0),
        gripper_value=80.0,
        eef_pose_mm_deg=(150.0, -40.0, 180.0, 150.0, 0.0, -130.0),
        error_code=0,
        is_moving=False,
        is_paused=False,
        fresh_mode=1,
        power_on=1,
        controller_connected=1,
        source="test",
    )
    data.update(overrides)
    return RobotState(**data)


def test_action_and_state_finite_checks():
    a = Action((0, 10, -30, 20, 0, -20), 80)
    assert a.as_vector() == (0.0, 10.0, -30.0, 20.0, 0.0, -20.0, 80.0)
    assert Action.from_vector(a.as_vector()) == a
    assert a.finite_violations() == []
    bad = Action((float("nan"), 0, 0, 0, 0, 0), 50)
    assert bad.finite_violations()
    assert _valid_state().finite_violations() == []
    assert _valid_state(joints_deg=(float("inf"), 0, 0, 0, 0, 0)).finite_violations()


def test_unverified_profile_rejects_everything():
    state = _valid_state()
    v = SafetyValidator(SafetyProfile(verified=False, profile_id="unverified"))
    res = v.validate(Action((0, 10, -30, 20, 0, -20), 80), state, now_mono_ns=time.monotonic_ns())
    assert not res.ok
    assert any(x.startswith("safety_profile_unverified") for x in res.violations)


def test_safety_validator_rejections():
    state = _valid_state()
    now = time.monotonic_ns()
    base_action = Action(state.joints_deg, 80.0)
    v = SafetyValidator(_verified_profile())

    assert v.validate(base_action, state, now_mono_ns=now).ok

    # joint limit
    res = v.validate(Action((150.0, 10, -30, 20, 0, -20), 80), state, now_mono_ns=now)
    assert not res.ok and any("joint_limit" in x for x in res.violations)

    # joint step
    res = v.validate(Action((50.0, 10, -30, 20, 0, -20), 80), state, now_mono_ns=now)
    assert not res.ok and any("joint_step_exceeds" in x for x in res.violations)

    # gripper limit + step
    res = v.validate(Action(state.joints_deg, 150.0), state, now_mono_ns=now)
    assert not res.ok and any("gripper_limit" in x for x in res.violations)
    res = v.validate(Action(state.joints_deg, 10.0), state, now_mono_ns=now)
    assert not res.ok and any("gripper_step_exceeds" in x for x in res.violations)

    # workspace
    bad_ws_state = _valid_state(eef_pose_mm_deg=(500.0, 0.0, 180.0, 150.0, 0.0, -130.0))
    res = v.validate(base_action, bad_ws_state, now_mono_ns=now)
    assert not res.ok and any("workspace_limit:x" in x for x in res.violations)

    # nonzero error code
    bad_err = _valid_state(error_code=2)
    res = v.validate(base_action, bad_err, now_mono_ns=now)
    assert not res.ok and "robot_error_code_nonzero:2" in res.violations

    # stale state
    old = _valid_state(t_mono_ns=now - 2_000_000_000)
    res = v.validate(base_action, old, now_mono_ns=now)
    assert not res.ok and any(x.startswith("state_stale") for x in res.violations)

    # NaN state/action
    nan_state = _valid_state(joints_deg=(float("nan"), 10, -30, 20, 0, -20))
    res = v.validate(base_action, nan_state, now_mono_ns=now)
    assert not res.ok and any("state_invalid" in x for x in res.violations)
    res = v.validate(Action((float("nan"), 10, -30, 20, 0, -20), 80), state, now_mono_ns=now)
    assert not res.ok and any("action_invalid" in x for x in res.violations)

    # paused
    res = v.validate(base_action, _valid_state(is_paused=True), now_mono_ns=now)
    assert not res.ok and "robot_is_paused" in res.violations

    # rate limit (10 Hz profile, previous request only 50 ms earlier)
    res = SafetyValidator(_verified_profile(max_command_rate_hz=10.0)).validate(
        base_action, state, now_mono_ns=now, last_request_mono_ns=now - 50_000_000
    )
    assert not res.ok and any(x.startswith("command_rate_exceeded") for x in res.violations)

    # verified profile missing bounds is rejected as incomplete profile
    incomplete = SafetyProfile(profile_id="incomplete", verified=True)
    res = SafetyValidator(incomplete).validate(base_action, state, now_mono_ns=now)
    assert not res.ok and "missing_safety_joint_limits" in res.violations


def test_robot_interface_dry_run_accepts_validates_without_dispatch():
    backend = MockRobotBackend()
    robot = RobotInterface(backend, _verified_profile())  # dry-run by default
    assert robot.dry_run is True and robot.allow_write is False
    state = robot.read_state()
    action = Action(state.joints_deg, state.gripper_value)
    res = robot.request_action(action, source="test", state_hint=state)
    assert res.accepted and res.dry_run and not res.dispatched
    assert backend.write_calls == []
    bad = Action((state.joints_deg[0] + 50, *state.joints_deg[1:]), state.gripper_value)
    res2 = robot.request_action(bad, source="test", state_hint=state)
    assert not res2.accepted and any("joint_step_exceeds" in x for x in res2.violations)
    assert backend.write_calls == []


def test_mock_write_dispatch_and_feedback():
    backend = MockRobotBackend()
    robot = RobotInterface(backend, _verified_profile(), allow_write=True, dry_run=False)
    state = robot.read_state()
    action = Action((5.0, 10.0, -30.0, 20.0, 0.0, -20.0), 70.0)
    res = robot.request_action(action, source="mock", state_hint=state)
    assert res.accepted and res.dispatched and not res.dry_run
    assert res.dispatched_action == action
    assert res.feedback_state is not None and res.feedback_state.joints_deg[0] == 5.0
    assert len(backend.write_calls) == 1


def test_mock_write_failure_and_disconnect():
    backend = MockRobotBackend()
    robot = RobotInterface(backend, _verified_profile(), allow_write=True, dry_run=False)
    state = robot.read_state()
    backend.fail_next_write = True
    res = robot.request_action(Action(state.joints_deg, 80), state_hint=state)
    assert not res.accepted and any("dispatch_failed" in x for x in res.violations)
    assert not res.dispatched
    # Failed dispatch latches the interface; no automatic retry/recovery.
    assert robot.stopped and res.note.endswith("robot_stop_latched")
    robot.reset_stop()

    backend.disconnected = True
    with pytest.raises(RobotReadError):
        robot.read_state()
    res = robot.request_action(Action(state.joints_deg, 80))
    assert not res.accepted and any(x.startswith("state_unavailable") for x in res.violations)
    assert backend.write_calls == []


def test_invalid_state_from_backend_is_rejected():
    backend = MockRobotBackend(inject_nan_state=True)
    robot = RobotInterface(backend, _verified_profile())
    with pytest.raises(RobotReadError):
        robot.read_state()
    res = robot.request_action(Action((0, 0, 0, 0, 0, 0), 50))
    assert not res.accepted and any(x.startswith("state_unavailable") for x in res.violations)


def test_safe_stop_latch_and_reset():
    backend = MockRobotBackend()
    robot = RobotInterface(backend, _verified_profile(), allow_write=True, dry_run=False)
    state = robot.read_state()
    stop = robot.safe_stop("test_reason")
    assert stop["latched"] and stop["backend_stop_called"]
    assert backend.stop_calls == ["test_reason"]
    res = robot.request_action(Action(state.joints_deg, 80), state_hint=state)
    assert not res.accepted and "robot_stopped_latched" in res.violations
    robot.reset_stop()
    res = robot.request_action(Action(state.joints_deg, 80), state_hint=state)
    assert res.accepted


def test_readonly_backend_cannot_enable_writes():
    class ReadOnly(RobotBackend):
        name = "readonly-test"
        supports_writes = False

        def read_state(self):
            return _valid_state()

    with pytest.raises(HardwareWriteDisabled):
        RobotInterface(ReadOnly(), _verified_profile(), allow_write=True, dry_run=False)
    with pytest.raises(UnsafeActionError):
        RobotInterface(MockRobotBackend(), SafetyProfile(verified=False), allow_write=True, dry_run=False)
    backend = ReadOnly()
    robot = RobotInterface(backend, _verified_profile())
    res = robot.request_action(Action(_valid_state().joints_deg, 80))
    assert res.accepted and res.dry_run and not res.dispatched


def test_single_instance_lock(tmp_path):
    path = tmp_path / "robot.lock"
    lock1 = SingleInstanceLock(str(path))
    lock1.acquire()
    lock2 = SingleInstanceLock(str(path))
    with pytest.raises(SerialLockError):
        lock2.acquire()
    lock1.release()
    lock2.acquire()
    lock2.release()


def test_mock_config_requires_unverified_safety_for_real_backend():
    cfg = mock_config(verified_safety=True)
    assert cfg.safety.verified and cfg.robot.backend == "mock"
    # load_config guard is tested in test_config_guard below
    from real_robot.config import AppConfig, RobotConfig, SafetyProfile as SP, load_config

    with pytest.raises(ValueError):
        # simulate a real backend with verified profile by constructing YAML via monkey-free path
        import tempfile, yaml

        raw = cfg.to_dict()
        raw["robot"]["backend"] = "pymycobot"
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(raw, f)
            name = f.name
        try:
            load_config(name)
        finally:
            import os

            os.unlink(name)
