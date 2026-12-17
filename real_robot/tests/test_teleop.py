"""Tests for joystick parsing/mapping and teleoperation controller safety/UX rules."""

from __future__ import annotations

import struct
import time

from real_robot.config import JoystickConfig, SafetyProfile, TeleopConfig, mock_config
from real_robot.joystick import (
    JoystickMapper,
    JoystickSnapshot,
    LinuxJoystick,
    MockJoystickSource,
)
from real_robot.robot import MockRobotBackend, RobotInterface
from real_robot.runtime import DryRunRuntime
from real_robot.teleop import TeleopController
from real_robot.types import Action


def _profile(**overrides):
    base = SafetyProfile(
        profile_id="teleop-test",
        verified=True,
        joint_min_deg=(-90.0, -90.0, -150.0, -145.0, -165.0, -180.0),
        joint_max_deg=(90.0, 90.0, 150.0, 145.0, 165.0, 180.0),
        workspace_min_mm=(-300.0, -300.0, 0.0),
        workspace_max_mm=(300.0, 300.0, 400.0),
        max_joint_step_deg=10.0,
        max_gripper_step=25.0,
        allowed_error_codes=(0,),
        max_state_age_s=2.0,
        max_command_rate_hz=100.0,
    )
    return base if not overrides else SafetyProfile(**{**base.__dict__, **overrides})


def _snap(axes=None, buttons=None, *, deadman=True, connected=True):
    ax = {int(k): int(v) for k, v in (axes or {}).items()}
    if deadman:
        ax[5] = 32767
    btn = {int(k): int(v) for k, v in (buttons or {}).items()}
    return JoystickSnapshot(connected=connected, device="mock", axes=ax, buttons=btn, backend="mock")


def test_linux_joystick_parses_js_events_from_file(tmp_path):
    path = tmp_path / "js0"
    events = [
        (1, -32767, 0x82, 1),  # init axis 1
        (2, 32767, 0x82, 0),   # init axis 0
        (3, 1, 0x81, 0),       # init button A
        (4, 1, 0x81, 6),       # init button L1
        (5, -30000, 0x02, 3),  # axis change
        (6, 0, 0x01, 0),       # button release
    ]
    with path.open("wb") as f:
        for t, val, typ, num in events:
            f.write(struct.pack("<IhBB", t, val, typ, num))
    js = LinuxJoystick(str(path))
    try:
        evs = js.poll_events()
        assert len(evs) == 6
        assert evs[0].init and evs[0].kind == "axis" and evs[0].number == 1 and evs[0].value == -32767
        snap = js.snapshot()
        assert snap.connected
        assert snap.axes[1] == -32767 and snap.axes[0] == 32767 and snap.axes[3] == -30000
        assert snap.buttons[0] == 0 and snap.buttons[6] == 1
    finally:
        js.close()


def test_joystick_mapper_mapping_dominant_axis_deadman_and_presets():
    cfg = JoystickConfig()
    mapper = JoystickMapper(cfg)
    # L2 deadman: axis 5 full positive OR button 8 enables; released fails closed.
    assert mapper.compute(_snap(deadman=False)).enable is False
    assert mapper.compute(_snap(deadman=True)).enable is True
    assert mapper.compute(_snap(deadman=False, buttons={8: 1})).enable is True

    snap = JoystickSnapshot(connected=True, device="mock", axes={1: -30000, 0: -2000}, buttons={})
    intent = mapper.compute(snap)
    assert intent.joint_dirs == (1, 0, 0, 0, 0, 0)
    # stronger axis suppresses the cross-axis of the same stick
    snap = JoystickSnapshot(connected=True, device="mock", axes={1: -30000, 0: -15000}, buttons={})
    intent = mapper.compute(snap)
    assert intent.joint_dirs == (1, 0, 0, 0, 0, 0)
    snap = JoystickSnapshot(connected=True, device="mock", axes={0: -30000, 1: -15000}, buttons={})
    intent = mapper.compute(snap)
    assert intent.joint_dirs == (0, 1, 0, 0, 0, 0)
    # all mapped axes / buttons (dominant-axis suppression applies to the right stick: 2 vs 3)
    snap = JoystickSnapshot(
        connected=True,
        device="mock",
        axes={7: -30000, 3: -30000, 2: -30000, 5: 32767},
        buttons={1: 1, 3: 1, 0: 1, 7: 1, 6: 1},
    )
    intent = mapper.compute(snap)
    assert intent.enable is True
    assert intent.joint_dirs == (0, 0, 1, 0, 1, 0)  # tie keeps axis 2 (J5); B(+1) and X(-1) cancel on J6
    assert intent.gripper_delta == 1
    assert intent.gripper_set == 20.0
    assert intent.step_change == 1
    # opposite right-stick dominance selects J5 instead of J4; B alone drives J6+
    intent = mapper.compute(
        JoystickSnapshot(connected=True, device="mock", axes={2: -30000, 3: -5000}, buttons={1: 1})
    )
    assert intent.joint_dirs == (0, 0, 0, 0, 1, 1)
    # R2 open, SELECT reset, step-down button 13 (no L2 axis conflict)
    snap = JoystickSnapshot(connected=True, device="mock", axes={}, buttons={9: 1, 10: 1, 4: 1, 13: 1})
    intent = mapper.compute(snap, gripper_open_value=100.0, gripper_close_value=20.0)
    assert intent.gripper_set == 100.0 and intent.gripper_delta == -1 and intent.reset_target
    assert intent.step_change == -1


def test_linux_joystick_read_error_marks_disconnected(tmp_path, monkeypatch):
    path = tmp_path / "js0"
    path.write_bytes(b"")
    js = LinuxJoystick(str(path))
    try:
        assert js.snapshot().connected is True
        def _raise_read(fd, n):
            raise OSError("ENODEV simulated unplug")
        monkeypatch.setattr("real_robot.joystick.os.read", _raise_read)
        assert js.poll_events() == []
        snap = js.snapshot()
        assert snap.connected is False and snap.error and "ENODEV" in snap.error
        assert js._fd is None
    finally:
        js.close()


def test_mock_joystick_auto_cycle_axis_alternates_for_runtime_tests():
    src = MockJoystickSource(axes={1: -30000, 5: 32767}, auto_cycle_axis=1)
    s1 = src.snapshot()
    s2 = src.snapshot()
    assert s1.axes[1] == -30000 and s2.axes[1] == 30000
    assert s1.axes[5] == 32767 and s1.connected


def test_teleop_controller_deadman_no_idle_dispatch_step_and_reset():
    backend = MockRobotBackend()
    robot = RobotInterface(backend, _profile())
    cfg = TeleopConfig(loop_hz=10.0, step_default_deg=2.0, step_min_deg=1.0, step_max_deg=3.0, gripper_step=2.0)
    ctl = TeleopController(robot, cfg, joystick_cfg=JoystickConfig())
    state = robot.read_state()

    # no deadman: preview snaps to state, rejected for deadman_released, never dispatched
    tick = ctl.tick(_snap(deadman=False), state)
    assert tick.candidate == Action(state.joints_deg, state.gripper_value)
    assert tick.action_requested is False and tick.enable_held is False
    assert not tick.result.accepted and "deadman_released" in tick.result.violations
    assert not tick.result.dispatched and backend.write_calls == []

    # deadman held, idle: preview validated only, no request/dispatch/auto motion
    tick = ctl.tick(_snap(deadman=True), state)
    assert tick.candidate == Action(state.joints_deg, state.gripper_value)
    assert tick.enable_held and tick.action_requested is False
    assert not tick.result.dispatched and backend.write_calls == []

    # move J1 positive (left stick up = axis 1 negative, sign -1) with deadman held
    tick = ctl.tick(_snap(axes={1: -30000}, deadman=True), state)
    assert tick.candidate.joint_targets_deg[0] == state.joints_deg[0] + 2.0
    assert tick.action_requested and tick.result.accepted and tick.result.dry_run
    assert not tick.result.dispatched and backend.write_calls == []

    # releasing deadman resets preview to measured state (no lingering target, no dispatch)
    tick = ctl.tick(_snap(axes={1: -30000}, deadman=False), state)
    assert tick.candidate == Action(state.joints_deg, state.gripper_value)
    assert not tick.action_requested and "deadman_released" in tick.result.violations

    # hold L1: step changes once (edge), not every tick
    t1 = ctl.tick(_snap(buttons={6: 1}, deadman=False), state)
    t2 = ctl.tick(_snap(buttons={6: 1}, deadman=False), state)
    assert t1.step_deg == 3.0 and t2.step_deg == 3.0
    t_rel = ctl.tick(_snap(buttons={6: 0}, deadman=False), state)
    assert t_rel.step_deg == 3.0
    # step down button 13 changes to 2 (and holding does not repeat)
    t3 = ctl.tick(_snap(buttons={13: 1}, deadman=False), state)
    t4 = ctl.tick(_snap(buttons={13: 1}, deadman=False), state)
    assert t3.step_deg == 2.0 and t4.step_deg == 2.0
    ctl.tick(_snap(buttons={13: 0}, deadman=False), state)

    # gripper open button R2 button9 with deadman -> target 100 once; repeated hold is suppressed
    tick = ctl.tick(_snap(buttons={9: 1}, deadman=True), state)
    assert tick.candidate.gripper_target == 100.0
    assert tick.action_requested and tick.result.accepted
    tick_dup = ctl.tick(_snap(buttons={9: 1}, deadman=True), state)
    assert tick_dup.action_requested is False
    assert "duplicate_target_suppressed" in tick_dup.note
    assert backend.write_calls == []

    # SELECT resets preview to measured state (no motion); deadman not required for preview reset
    tick = ctl.tick(_snap(buttons={10: 1}, deadman=True), state)
    assert tick.candidate.joint_targets_deg == state.joints_deg
    assert tick.action_requested is False
    assert tick.result.accepted and backend.write_calls == []
    assert "reset_target_preview_only" in tick.note


def test_teleop_unverified_profile_preview_only_and_rejected():
    backend = MockRobotBackend()
    robot = RobotInterface(backend, SafetyProfile(profile_id="unverified", verified=False))
    ctl = TeleopController(robot, TeleopConfig())
    state = robot.read_state()
    ctl.tick(_snap(deadman=False), state)
    tick = ctl.tick(_snap(axes={1: -30000}, deadman=True), state)
    assert tick.candidate.joint_targets_deg[0] == state.joints_deg[0] + 2.0
    assert tick.action_requested is True
    assert not tick.result.accepted
    assert any(x.startswith("safety_profile_unverified") for x in tick.result.violations)
    assert not tick.result.dispatched and backend.write_calls == []


def test_teleop_rejects_latched_stop_with_active_request():
    backend = MockRobotBackend()
    robot = RobotInterface(backend, _profile())
    robot.safe_stop("test")
    state = robot.read_state()
    ctl = TeleopController(robot, TeleopConfig())
    tick = ctl.tick(_snap(axes={1: -30000}, deadman=True), state)
    assert tick.action_requested is True
    assert not tick.result.accepted and "robot_stopped_latched" in tick.result.violations
    assert backend.write_calls == []


def _wait(predicate, timeout_s=3.0, interval_s=0.02):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return bool(predicate())


def test_runtime_deadman_release_no_dispatch_and_active_input_dispatches():
    cfg = mock_config(verified_safety=True, num_cameras=0)
    backend = MockRobotBackend()
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    # runtime with verified profile, mock writes, deadman released initially
    src = MockJoystickSource(axes={1: -30000, 5: -32767})
    runtime = DryRunRuntime(cfg, robot=robot, joystick_source=src, mock_allow_write=False, enable_cameras=False)
    runtime.start()
    try:
        assert _wait(lambda: runtime.hub.snapshot()["robot"]["state"] is not None, 3.0)
        time.sleep(0.25)
        snap = runtime.hub.snapshot()
        assert snap["teleop"]["enable_held"] is False
        assert snap["teleop"]["action_requested"] is False
        assert backend.write_calls == []
        # press deadman + move -> actual request/dispatch occurs (mock backend)
        src.set_state(axes={1: -30000, 5: 32767})
        assert _wait(lambda: len(backend.write_calls) >= 1, 3.0)
        assert runtime.hub.snapshot()["teleop"]["dispatched"] is True
        # release deadman: no further dispatches; preview snaps back
        src.set_state(axes={1: -30000, 5: -32767})
        time.sleep(0.3)
        count_after_release = len(backend.write_calls)
        time.sleep(0.3)
        assert len(backend.write_calls) == count_after_release
        snap = runtime.hub.snapshot()
        assert snap["teleop"]["enable_held"] is False and snap["teleop"]["action_requested"] is False
    finally:
        runtime.stop()


def test_runtime_faults_latch_stop_abort_recording_and_never_auto_recover(tmp_path):
    # joystick disconnect during recording: latch, call safe_stop, abort recording, no recovery
    cfg = mock_config(verified_safety=True, num_cameras=0)
    cfg.recorder.episodes_dir = str(tmp_path)
    backend = MockRobotBackend()
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    src = MockJoystickSource(axes={1: -30000, 5: 32767}, auto_cycle_axis=1)
    runtime = DryRunRuntime(cfg, robot=robot, joystick_source=src, enable_cameras=False)
    runtime.start()
    try:
        assert _wait(lambda: runtime.hub.snapshot()["robot"]["state"] is not None, 3.0)
        runtime.start_recording("pick_place_red_block", "Pick up the red block and place it in the tray.", episode_id="ep_fault")
        time.sleep(0.25)
        src.set_connected(False)
        assert _wait(
            lambda: runtime.fault_latched
            and backend.stop_calls
            and runtime.hub.snapshot()["teleop"].get("fault_latched")
            and not runtime.hub.snapshot()["recording"]["active"],
            3.0,
        )
        assert robot.stopped is True
        assert backend.stop_calls and backend.stop_calls[0].startswith("fault:joystick_disconnected")
        hub = runtime.hub.snapshot()
        assert hub["teleop"]["fault_latched"] is True
        assert hub["teleop"]["fault_reason"] == "joystick_disconnected"
        assert hub["recording"]["active"] is False
        # reconnecting joystick must not auto-recover
        src.set_connected(True)
        writes = len(backend.write_calls)
        time.sleep(0.3)
        assert len(backend.write_calls) == writes
        assert runtime.fault_latched is True and robot.stopped is True
        # starting another recording is refused while latched
        try:
            runtime.start_recording("x", "y")
            raise AssertionError("start_recording should fail while fault latched")
        except RuntimeError:
            pass
        # a live recorder was aborted, not completed
        meta = __import__("json").loads((tmp_path / "ep_fault" / "meta.json").read_text())
        assert meta["status"] == "aborted"
        events = [__import__("json").loads(x) for x in (tmp_path / "ep_fault" / "events.jsonl").read_text().splitlines() if x.strip()]
        assert any(e.get("type") == "safety_stop" and e.get("reason") == "joystick_disconnected" for e in events)
    finally:
        runtime.stop()


def test_runtime_robot_error_state_and_state_read_error_latch_stop():
    cfg = mock_config(verified_safety=True, num_cameras=0)
    backend = MockRobotBackend(error_code=2)
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    runtime = DryRunRuntime(cfg, robot=robot, joystick_source=MockJoystickSource(), enable_cameras=False)
    runtime.start()
    try:
        assert _wait(
            lambda: runtime.fault_latched
            and backend.stop_calls
            and runtime.hub.snapshot()["teleop"].get("fault_latched"),
            3.0,
        )
        assert runtime.hub.snapshot()["teleop"]["fault_reason"] == "robot_error_code_2"
        assert robot.stopped is True
        assert backend.stop_calls and backend.stop_calls[0].startswith("fault:robot_error_code_2")
        assert backend.write_calls == []
    finally:
        runtime.stop()

    cfg2 = mock_config(verified_safety=True, num_cameras=0)
    backend2 = MockRobotBackend(disconnected=True)
    robot2 = RobotInterface(backend2, _profile(), allow_write=True, dry_run=False)
    runtime2 = DryRunRuntime(cfg2, robot=robot2, joystick_source=MockJoystickSource(), enable_cameras=False)
    runtime2.start()
    try:
        assert _wait(
            lambda: runtime2.fault_latched
            and backend2.stop_calls
            and runtime2.hub.snapshot()["teleop"].get("fault_latched"),
            3.0,
        )
        assert runtime2.hub.snapshot()["teleop"]["fault_reason"] == "state_read_error"
        assert robot2.stopped is True and backend2.stop_calls
    finally:
        runtime2.stop()


def test_runtime_dispatch_failure_latches_fault_after_action_record():
    cfg = mock_config(verified_safety=True, num_cameras=0)
    backend = MockRobotBackend()
    robot = RobotInterface(backend, _profile(), allow_write=True, dry_run=False)
    src = MockJoystickSource(axes={1: -30000, 5: 32767}, auto_cycle_axis=1)
    runtime = DryRunRuntime(cfg, robot=robot, joystick_source=src, enable_cameras=False)
    backend.fail_next_write = True
    runtime.start()
    try:
        assert _wait(
            lambda: runtime.fault_latched
            and backend.stop_calls
            and runtime.hub.snapshot()["teleop"].get("fault_latched"),
            3.0,
        )
        hub = runtime.hub.snapshot()
        assert "teleop_dispatch_or_state_failure" in str(hub["teleop"]["fault_reason"])
        assert robot.stopped is True and backend.stop_calls
    finally:
        runtime.stop()


def test_runtime_gamepad_start_toggles_recording_without_using_auto_home(tmp_path):
    cfg = mock_config(verified_safety=True, num_cameras=0)
    cfg.recorder.episodes_dir = str(tmp_path)
    runtime = DryRunRuntime(
        cfg,
        joystick_source=MockJoystickSource(),
        enable_robot=False,
        enable_cameras=False,
        enable_teleop=False,
    )
    runtime.set_teleop_task("pick_place_red_block", "Pick up the red block and place it in the tray.")
    snap0 = _snap(buttons={}, deadman=False)
    runtime._handle_teleop_buttons(snap0)
    runtime._handle_teleop_buttons(_snap(buttons={11: 1}, deadman=False))
    assert runtime.hub.snapshot()["recording"]["active"] is True
    assert runtime.hub.snapshot()["recording"]["task_id"] == "pick_place_red_block"
    runtime._handle_teleop_buttons(_snap(buttons={11: 1}, deadman=False))  # held: no toggle
    assert runtime.hub.snapshot()["recording"]["active"] is True
    runtime._handle_teleop_buttons(_snap(buttons={11: 0}, deadman=False))
    runtime._handle_teleop_buttons(_snap(buttons={11: 1}, deadman=False))
    assert runtime.hub.snapshot()["recording"]["active"] is False
    runtime.stop()


def test_runtime_gamepad_session_buttons_ignored_when_service_controls_recording(tmp_path):
    cfg = mock_config(verified_safety=True, num_cameras=0)
    cfg.recorder.episodes_dir = str(tmp_path)
    cfg.joystick.abort_button = 5
    runtime = DryRunRuntime(
        cfg,
        joystick_source=MockJoystickSource(),
        enable_robot=False,
        enable_cameras=False,
        enable_teleop=False,
    )
    runtime.gamepad_recording_control = False
    runtime.set_teleop_task("pick_place_red_block", "Pick up the red block and place it in the tray.")
    runtime._handle_teleop_buttons(_snap(buttons={}, deadman=False))
    runtime._handle_teleop_buttons(_snap(buttons={11: 1}, deadman=False))
    assert runtime.hub.snapshot()["recording"]["active"] is False
    runtime._handle_teleop_buttons(_snap(buttons={11: 0, 5: 1}, deadman=False))
    assert runtime.fault_latched is False and runtime.hub.snapshot()["teleop"]["fault_latched"] is False
    runtime.stop()
