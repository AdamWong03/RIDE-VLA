"""Tests for joystick parsing/mapping and dry-run teleoperation controller."""

from __future__ import annotations

import struct
from dataclasses import replace

from real_robot.config import JoystickConfig, TeleopConfig
from real_robot.joystick import JoystickMapper, JoystickSnapshot, LinuxJoystick, MockJoystickSource
from real_robot.robot import MockRobotBackend, RobotInterface
from real_robot.config import SafetyProfile
from real_robot.teleop import TeleopController
from real_robot.types import Action, now_ns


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
    return replace(base, **overrides)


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


def test_joystick_mapper_mapping_and_dominant_axis():
    cfg = JoystickConfig()
    mapper = JoystickMapper(cfg)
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
        axes={7: -30000, 3: -30000, 2: -30000},
        buttons={1: 1, 3: 1, 0: 1, 7: 1, 6: 1},
    )
    intent = mapper.compute(snap)
    assert intent.joint_dirs == (0, 0, 1, 0, 1, 0)  # tie keeps axis 2 (J5); B(+1) and X(-1) cancel on J6
    assert intent.gripper_delta == 1
    assert intent.gripper_set == 20.0
    assert intent.step_change == 1
    # opposite right-stick dominance selects J5 instead of J4; B alone drives J6+
    intent = mapper.compute(
        JoystickSnapshot(connected=True, device="mock", axes={2: -30000, 3: -5000}, buttons={1: 1})
    )
    assert intent.joint_dirs == (0, 0, 0, 0, 1, 1)
    # R2 open, SELECT reset
    snap = JoystickSnapshot(connected=True, device="mock", axes={}, buttons={9: 1, 10: 1, 4: 1})
    intent = mapper.compute(snap, gripper_open_value=100.0, gripper_close_value=20.0)
    assert intent.gripper_set == 100.0 and intent.gripper_delta == -1 and intent.reset_target


def test_teleop_controller_dry_run_no_writes_and_step_edge():
    backend = MockRobotBackend()
    robot = RobotInterface(backend, _profile())
    snap_src = MockJoystickSource()
    cfg = TeleopConfig(loop_hz=10.0, step_default_deg=2.0, step_min_deg=1.0, step_max_deg=3.0, gripper_step=2.0)
    ctl = TeleopController(robot, cfg, joystick_cfg=JoystickConfig())
    state = robot.read_state()
    # idle tick initializes preview from measured state, no automatic motion/write
    snap = snap_src.snapshot()
    tick = ctl.tick(snap, state)
    assert tick.candidate == Action(state.joints_deg, state.gripper_value)
    assert tick.result.accepted and tick.result.dry_run and not tick.result.dispatched
    assert backend.write_calls == []

    # move J1 positive (left stick up = axis 1 negative, sign -1)
    snap_src.set_state(axes={1: -30000})
    tick = ctl.tick(snap_src.snapshot(), state)
    assert tick.candidate.joint_targets_deg[0] == state.joints_deg[0] + 2.0
    assert tick.result.accepted and not tick.result.dispatched
    assert backend.write_calls == []

    # hold L1: step changes once (edge), not every tick
    snap_src.set_state(axes={}, buttons={6: 1})
    t1 = ctl.tick(snap_src.snapshot(), state)
    t2 = ctl.tick(snap_src.snapshot(), state)
    assert t1.step_deg == 3.0 and t2.step_deg == 3.0
    snap_src.set_state(buttons={6: 0})
    ctl.tick(snap_src.snapshot(), state)
    snap_src.set_state(buttons={6: 1})
    t3 = ctl.tick(snap_src.snapshot(), state)
    assert t3.step_deg == 3.0  # already at max

    # gripper open button R2 -> target 100, accepted because initial 80 and max gripper step 25
    snap_src.set_state(buttons={9: 1})
    tick = ctl.tick(snap_src.snapshot(), state)
    assert tick.candidate.gripper_target == 100.0
    assert tick.result.accepted

    # SELECT resets candidate to measured state (no motion)
    snap_src.set_state(buttons={10: 1})
    tick = ctl.tick(snap_src.snapshot(), state)
    assert tick.candidate.joint_targets_deg == state.joints_deg
    assert tick.result.accepted and backend.write_calls == []


def test_teleop_unverified_profile_preview_only_and_rejected():
    backend = MockRobotBackend()
    robot = RobotInterface(backend, SafetyProfile(profile_id="unverified", verified=False))
    ctl = TeleopController(robot, TeleopConfig())
    src = MockJoystickSource()
    state = robot.read_state()
    ctl.tick(src.snapshot(), state)
    src.set_state(axes={1: -30000})
    tick = ctl.tick(src.snapshot(), state)
    assert tick.candidate.joint_targets_deg[0] == state.joints_deg[0] + 2.0
    assert not tick.result.accepted
    assert any(x.startswith("safety_profile_unverified") for x in tick.result.violations)
    assert not tick.result.dispatched and backend.write_calls == []


def test_teleop_rejects_out_of_bounds_and_latched_stop():
    backend = MockRobotBackend()
    robot = RobotInterface(backend, _profile())
    robot.safe_stop("test")
    state = robot.read_state()
    ctl = TeleopController(robot, TeleopConfig())
    tick = ctl.tick(MockJoystickSource().snapshot(), state)
    assert not tick.result.accepted and "robot_stopped_latched" in tick.result.violations
