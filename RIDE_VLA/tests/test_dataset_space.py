"""Tests for the simulator -> dataset-space mapping and the Level-1 pairing.

The mapping has to be bit-for-bit the loader's own transform, because a mismatch is
invisible in the loss: both spaces are roughly +-1 and both are "an action chunk". The
tests below therefore compare against the upstream implementation directly where it can
be imported, and against the documented formula where it cannot.
"""
from __future__ import annotations

import numpy as np
import pytest

from ride_vla.data.dataset_space import (
    ACTION_LAYOUT,
    Q99_CLIP,
    STATE_LAYOUT,
    DatasetSpace,
    dataset_gripper_to_sim,
    example_from_demo,
    sim_gripper_to_dataset,
)
from ride_vla.data.online_demo_generator import pair_init_states_with_references
from ride_vla.data.trajectory_retargeter import ReferenceTrajectory, reference_trajectory

STATS = {
    "franka": {
        "state": {
            "q01": [-0.88, -0.87, -0.94, -0.15, -0.20, -0.27, 0.0, -0.04],
            "q99": [0.94, 0.91, 0.94, 0.20, 0.26, 0.37, 0.04, -0.039],
            "mean": [0.0] * 8, "std": [1.0] * 8, "min": [-1.0] * 8, "max": [1.0] * 8,
        },
        "action": {
            "q01": [-0.88, -0.88, -0.94, -0.15, -0.21, -0.27, 0.0],
            "q99": [0.94, 0.91, 0.94, 0.20, 0.26, 0.37, 1.0],
            "mean": [0.0] * 7, "std": [1.0] * 7, "min": [-1.0] * 7, "max": [1.0] * 7,
        },
    }
}


def space() -> DatasetSpace:
    return DatasetSpace.from_statistics(STATS)


def raw_state() -> np.ndarray:
    return np.array([0.0, 0.0, 1.0, 3.14, 0.0, 0.0, 0.039, -0.039])


def sim_action() -> np.ndarray:
    return np.array([0.5, -0.5, 0.25, 0.0, 0.0, 0.0, -1.0])


# ------------------------------------------------------------- conventions
def test_gripper_conventions_are_inverse_of_each_other():
    """Dataset {0 closed, 1 open} <-> simulator {-1 open, +1 close}."""
    np.testing.assert_allclose(dataset_gripper_to_sim([0.0, 1.0]), [1.0, -1.0])
    np.testing.assert_allclose(sim_gripper_to_dataset([1.0, -1.0]), [0.0, 1.0])
    np.testing.assert_allclose(sim_gripper_to_dataset(dataset_gripper_to_sim([0.0, 1.0])), [0.0, 1.0])


def test_reference_trajectory_converts_the_gripper_into_simulator_space():
    observation = np.tile(raw_state(), (4, 1))
    action = np.tile(np.array([0.05, 0.0, 0.0, 0.01, 0.02, 0.0, 1.0]), (4, 1))
    ref = reference_trajectory(observation, action)
    # dataset 1.0 means "open", which the controller spells -1.0
    np.testing.assert_allclose(ref.gripper, -1.0)


def test_dataset_action_round_trips_through_simulation_space():
    sp = space()
    dataset = sp.action(sim_action())
    back = sp.action_to_sim(dataset)
    np.testing.assert_allclose(back[:6], sim_action()[:6], atol=1e-9)
    np.testing.assert_allclose(back[6], sim_action()[6], atol=1e-9)


# ------------------------------------------------------------- normalization
def test_action_matches_the_loader_q99_formula():
    sp = space()
    out = sp.action(sim_action())
    q01, q99 = np.asarray(STATS["franka"]["action"]["q01"]), np.asarray(STATS["franka"]["action"]["q99"])
    expected = 2 * (sim_action()[:6] - q01[:6]) / (q99[:6] - q01[:6]) - 1
    np.testing.assert_allclose(out[:6], expected, atol=1e-12)
    # gripper: -1 (open) -> dataset 1.0, and `binary` leaves {0,1} untouched
    np.testing.assert_allclose(out[6], 1.0)


def test_action_q99_is_clipped_like_the_loader():
    sp = space()
    out = sp.action(np.array([50.0, 0, 0, 0, 0, 0, 1.0]))
    assert out[0] == pytest.approx(Q99_CLIP)


def test_state_uses_the_same_transforms_including_the_binary_finger_channel():
    sp = space()
    out = sp.state(raw_state())
    q01, q99 = np.asarray(STATS["franka"]["state"]["q01"]), np.asarray(STATS["franka"]["state"]["q99"])
    expected = 2 * (raw_state()[:7] - q01[:7]) / (q99[:7] - q01[:7]) - 1
    np.testing.assert_allclose(out[:7], np.clip(expected, -Q99_CLIP, Q99_CLIP), atol=1e-12)
    # the negative finger is <= 0 everywhere, so (x > 0.5) makes it a constant 0.0 --
    # reproducing the loader, not "fixing" it
    assert out[7] == 0.0


def test_statistics_with_the_wrong_width_are_refused():
    bad = {"franka": {"state": {"q01": [0.0] * 7, "q99": [1.0] * 7},
                      "action": dict(STATS["franka"]["action"])}}
    with pytest.raises(ValueError, match="shape"):
        DatasetSpace.from_statistics(bad).validate()


def test_missing_embodiment_block_is_refused():
    with pytest.raises(ValueError, match="state/action block"):
        DatasetSpace.from_statistics({"go1": {}}, embodiment="franka")


# ------------------------------------------------------------- sample building
def test_example_is_in_the_loader_schema_and_keeps_frame_state_action_aligned():
    horizon = 8
    states = np.stack([raw_state() + i for i in range(horizon + 4)])
    actions = np.stack([sim_action() for _ in range(horizon + 4)])
    sample = example_from_demo(
        images=[object()], state=states[3], actions=actions[3:3 + horizon],
        instruction="put the cream cheese in the bowl", space=space(), source="robot_init",
    )
    assert sample["lang"] == "put the cream cheese in the bowl"
    assert sample["action"].shape == (horizon, len(ACTION_LAYOUT))
    assert sample["state"].shape == (len(STATE_LAYOUT),)
    assert sample["_source"] == "robot_init"
    # the state row is the one that was asked for, not the episode's first
    np.testing.assert_allclose(sample["state"], space().state(states[3]).astype(np.float32))


# ------------------------------------------------------------- pairing
def _refs(positions):
    out = []
    for p in positions:
        array = np.asarray([p], dtype=np.float64)
        out.append(ReferenceTrajectory(position=array,
                                       axisangle=np.zeros((1, 3)),
                                       gripper=np.full(1, -1.0)))
    return out


def test_pairs_pick_the_init_state_that_matches_the_reference_start():
    eef = np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.0], [0.0, 0.5, 1.0]])
    pairs = pair_init_states_with_references(eef, _refs([[0.51, 0.0, 1.0], [0.0, 0.02, 1.0]]))
    assert pairs == [(1, 0), (0, 1)]


def test_pairs_drop_a_reference_no_init_state_started_from():
    eef = np.array([[0.0, 0.0, 1.0]])
    assert pair_init_states_with_references(eef, _refs([[0.5, 0.5, 1.0]])) == []


def test_each_init_state_is_used_at_most_once():
    eef = np.array([[0.0, 0.0, 1.0], [0.01, 0.0, 1.0]])
    pairs = pair_init_states_with_references(eef, _refs([[0.0, 0.0, 1.0], [0.005, 0.0, 1.0]]))
    assert len(pairs) == 2
    assert len({init for init, _ in pairs}) == 2
