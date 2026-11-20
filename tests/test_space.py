"""Tests for the simulator -> dataset-space mapping.

The mapping has to be bit-for-bit the loader's own transform, because a mismatch is
invisible in the loss: both spaces are roughly +-1 and both are "an action chunk". The
tests below therefore pin the documented formula channel by channel, and the gripper
convention as a round trip.
"""
from __future__ import annotations

import numpy as np
import pytest

from ecsd.data.space import (
    ACTION_LAYOUT,
    STATE_LAYOUT,
    DatasetSpace,
    example_from_demo,
)

STATS = {
    "franka": {
        "state": {
            "q01": [-0.88, -0.87, -0.94, -0.15, -0.20, -0.27, 0.0, -0.04],
            "q99": [0.94, 0.91, 0.94, 0.20, 0.26, 0.37, 0.04, -0.039],
            "mean": [0.0] * 8, "std": [1.0] * 8, "min": [-1.0] * 8, "max": [1.0] * 8,
        },
        "action": {
            "q01": [-0.88, -0.88, -0.94, -0.15, -0.21, -0.27, -1.0],
            "q99": [0.94, 0.91, 0.94, 0.20, 0.26, 0.37, 0.919],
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
def test_the_gripper_is_quantile_mapped_like_every_other_channel():
    """The dataset stores the controller's OSC_POSE range, so nothing is remapped.

    The shipped quantiles say so: the gripper's q01/q99 are -1.0/0.919. A {0=closed, 1=open}
    dataset would have 0/1 there, and the flip that convention needs maps a legal closed command
    to +3 -- which the controller clamps, hiding the error while destroying every magnitude.
    """
    sp = space()
    closed = sp.action(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))
    opened = sp.action(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.919]))
    assert closed[6] == pytest.approx(-1.0)
    # q99 itself maps to 1 - 2e-6/(q99-q01); openpi's denominator carries that +1e-6
    assert opened[6] == pytest.approx(1.0, abs=1e-5)


def test_dataset_action_round_trips_through_simulation_space():
    sp = space()
    dataset = sp.action(sim_action())
    back = sp.action_to_sim(dataset)
    np.testing.assert_allclose(back, sim_action(), atol=1e-9)


# ------------------------------------------------------------- normalization
def test_action_matches_the_loader_q99_formula():
    sp = space()
    out = sp.action(sim_action())
    q01, q99 = np.asarray(STATS["franka"]["action"]["q01"]), np.asarray(STATS["franka"]["action"]["q99"])
    expected = 2 * (sim_action() - q01) / (q99 - q01 + 1e-6) - 1
    np.testing.assert_allclose(out, expected, atol=1e-12)
    np.testing.assert_allclose(out[6], 2 * (sim_action()[6] - q01[6]) / (q99[6] - q01[6] + 1e-6) - 1)


def test_action_q99_has_no_clip_like_the_loader():
    """openpi's quantile map is affine: an outlier stays an outlier, it is not squashed to a bound.

    This test used to assert the opposite (a +-2.2 clip). That clip is not in the reference, and in
    this dataset 0.18% of the action values exceed it, so the labels a policy imitated were
    systematically flattened in the tails.
    """
    sp = space()
    out = sp.action(np.array([50.0, 0, 0, 0, 0, 0, 1.0]))
    q01, q99 = np.asarray(STATS["franka"]["action"]["q01"]), np.asarray(STATS["franka"]["action"]["q99"])
    assert out[0] == pytest.approx(2 * (50.0 - q01[0]) / (q99[0] - q01[0] + 1e-6) - 1)
    assert out[0] > 2.2


def test_state_is_quantile_mapped_on_all_eight_channels():
    """Including the second finger: openpi's ``observation.state`` is eight continuous values.

    The loader this was first written against binarised the last one, which would hand the model a
    0/1 where it was trained on a quantile -- and the model is the thing being audited.
    """
    sp = space()
    out = sp.state(raw_state())
    q01, q99 = np.asarray(STATS["franka"]["state"]["q01"]), np.asarray(STATS["franka"]["state"]["q99"])
    expected = 2 * (raw_state() - q01) / (q99 - q01 + 1e-6) - 1
    np.testing.assert_allclose(out, expected, atol=1e-12)
    assert out[7] != 0.0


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
    assert sample["source"] == "robot_init"
    # the state row is the one that was asked for, not the episode's first
    np.testing.assert_allclose(sample["state"], space().state(states[3]).astype(np.float32))
