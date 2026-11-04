"""CPU tests for the Level-1 data path (state perturbation + pool bookkeeping).

The MuJoCo half is not tested here -- it needs EGL and a LIBERO install, and it is covered
by the measured success rates in docs/PAIRED_FLOW_SD.md. What is testable without a
simulator is the part that decides *what* gets executed: the perturbed states must change
exactly the slots they claim to, and the pool must never report a failure as a sample.
"""

from __future__ import annotations

import numpy as np
import pytest

from ride_vla.data.trajectory_retargeter import (
    JointSlot,
    ReferenceTrajectory,
    _quat2axisangle,
    object_layout_variants,
    object_position,
    reference_trajectory,
    robot_init_variants,
)

NQ = 41
ROBOT = [JointSlot(f"robot0_joint{i}", i, "hinge", -2.9, 2.9, 1, NQ + i) for i in range(7)]
GRIPPER = [JointSlot("gripper0_finger_joint1", 7, "slide", 0.0, 0.04, 1, NQ + 7)]
OBJECT = JointSlot("cream_cheese_1_joint0", 16, "free", dof=7, qveladr=NQ + 9)
SLOTS = ROBOT + GRIPPER + [OBJECT]


def state(value: float = 0.0) -> np.ndarray:
    out = np.zeros(79)
    out[:7] = value
    out[16:19] = [0.5, 0.0, 0.9]
    return out


def test_robot_init_touches_only_arm_joints_and_respects_limits():
    base = state(0.0)
    variants = robot_init_variants(base, SLOTS, np.random.default_rng(0), 8, scale=0.2)
    assert variants.shape == (8, 79)
    for row in variants:
        delta = row[:7] - base[:7]
        assert np.abs(delta).max() <= 0.2 + 1e-9
        assert np.abs(delta).max() > 0, "a perturbation that moves nothing is not a variant"
        # everything that is not an arm joint is untouched
        np.testing.assert_array_equal(row[7:], base[7:])
        # and the robot starts from rest
        np.testing.assert_array_equal(row[NQ:NQ + 7], 0.0)


def test_robot_init_clips_to_joint_limits():
    slot = JointSlot("robot0_joint1", 0, "hinge", -0.01, 0.01, 1, NQ)
    variants = robot_init_variants(state(0.0), [slot], np.random.default_rng(1), 32, scale=5.0)
    assert variants[:, 0].min() >= -0.01 and variants[:, 0].max() <= 0.01


def test_object_layout_moves_a_free_joint_and_reports_the_offset():
    base = state(0.0)
    variants = object_layout_variants(base, SLOTS, np.random.default_rng(2), 8, radius=0.05)
    for variant, moved, delta in variants:
        assert moved == ["cream_cheese_1_joint0"]
        offset = variant[16:19] - base[16:19]
        np.testing.assert_allclose(offset, delta, atol=1e-12)
        assert np.linalg.norm(offset) <= 0.05 + 1e-9
        # the robot and everything else stay put
        np.testing.assert_array_equal(variant[:16], base[:16])
        np.testing.assert_array_equal(variant[19:], base[19:])


def test_object_position_lookup():
    np.testing.assert_allclose(object_position(state(), SLOTS, "cream_cheese_1_joint0"), [0.5, 0.0, 0.9])
    with pytest.raises(KeyError):
        object_position(state(), SLOTS, "plate_1_joint0")


def test_reference_trajectory_uses_measured_pose_not_the_delta_command():
    """``action`` is the OSC delta; using it as a position target commands ~5 cm."""
    observation = np.tile(np.array([0.1, 0.2, 1.0, 3.0, 0.0, 0.0, 0.03, -0.03]), (4, 1))
    action = np.tile(np.array([0.05, 0.0, 0.0, 0.01, 0.02, 0.0, 1.0]), (4, 1))
    ref = reference_trajectory(observation, action)
    np.testing.assert_allclose(ref.position[0], [0.1, 0.2, 1.0])
    np.testing.assert_allclose(ref.axisangle[0], [3.0, 0.0, 0.0])
    # the dataset stores 1 = open; the controller wants -1 = open (see
    # ride_vla/data/dataset_space.py for the measured convention check)
    np.testing.assert_allclose(ref.gripper, -1.0)
    translated = ref.translated(np.array([0.02, 0.0, 0.0]))
    np.testing.assert_allclose(translated.position[0], [0.12, 0.2, 1.0])
    np.testing.assert_allclose(translated.axisangle, ref.axisangle)


def test_reference_trajectory_rejects_length_mismatch():
    with pytest.raises(ValueError, match="length mismatch"):
        reference_trajectory(np.zeros((4, 8)), np.zeros((3, 7)))


def test_quat2axisangle_identity_and_quarter_turn():
    np.testing.assert_allclose(_quat2axisangle(np.array([0.0, 0.0, 0.0, 1.0])), 0.0, atol=1e-12)
    half = np.sin(np.pi / 4)
    np.testing.assert_allclose(
        _quat2axisangle(np.array([0.0, 0.0, half, np.cos(np.pi / 4)])), [0.0, 0.0, np.pi / 2], atol=1e-9)


# ------------------------------------------------------------------- the pool
def test_pool_counts_failures_and_never_returns_them():
    from ride_vla.data.online_demo_generator import GeneratedDemo, OnlineDemoPool

    good = GeneratedDemo(suite="s", task="t", source="robot_init",
                         states=np.zeros((4, 79)), actions=np.zeros((4, 7)),
                         proprio=np.zeros((4, 8)), images={}, success=True, seed=0)
    attempts = {"n": 0}

    def spec(_rng):
        attempts["n"] += 1
        return np.zeros(79), ReferenceTrajectory(np.zeros((1, 3)), np.zeros((1, 3)), np.zeros(1)), "robot_init", ()

    class FakeWorker:
        def rollout(self, *a, **k):
            # every other attempt fails; only successes may reach the consumer
            return good if attempts["n"] % 2 else GeneratedDemo(
                suite="s", task="t", source="robot_init", states=np.zeros((4, 79)),
                actions=np.zeros((4, 7)), proprio=np.zeros((4, 8)), images={},
                success=False, seed=0)

        def close(self):
            pass

    pool = OnlineDemoPool(spec, lambda: FakeWorker(), suite="s", task="t", capacity=8, seed=0)
    pool.start()
    try:
        import time
        deadline = time.time() + 10
        while pool.stats.produced < 6 and time.time() < deadline:
            time.sleep(0.02)
        stats = pool.stats_dict()
        assert stats["produced"] >= 4
        assert stats["failed"] >= 1, "a failing rollout must be counted, not hidden"
        assert stats["success"] == stats["available"] + 0 or stats["available"] <= stats["success"]
        demo = pool.sample()
        assert demo is None or demo.success is True
    finally:
        pool.stop()
