import xml.etree.ElementTree as ET

import numpy as np
import pytest

from aefd.data.index import Task, match_demos
from aefd.data.scene import check_pixels, fixture_poses


def demo(actions):
    return {"actions": actions.astype(np.float64), "states": np.zeros((len(actions), 10))}


def test_full_trajectory_disambiguates_equal_lengths_and_signed_gripper():
    a = np.ones((4, 7), dtype=np.float32)
    b = a.copy()
    b[-1, 6] = -1
    c = a.copy()
    c[1, 3] = 1.01
    state = np.ones((4, 8), dtype=np.float32)
    episodes = {4: (2 * state, b), 7: (state, a)}
    group = {"demo_7": demo(b), "demo_3": demo(a), "demo_8": demo(c)}
    matches, missing = match_demos(group, episodes)
    assert [(x.name, x.episode) for x in matches] == [("demo_3", 7), ("demo_7", 4)]
    np.testing.assert_array_equal(matches[1].proprio, 2 * state)
    assert missing == {"unmatched_demos": ["demo_8"], "unmatched_episodes": []}


def test_duplicate_action_sequences_are_rejected_on_both_sides():
    a = np.zeros((2, 7), dtype=np.float32)
    episode = np.zeros((2, 8)), a
    with pytest.raises(ValueError, match="ambiguous"):
        match_demos({"demo_0": demo(a)}, {0: episode, 1: episode})
    with pytest.raises(ValueError, match="ambiguous"):
        match_demos({"demo_0": demo(a), "demo_2": demo(a)}, {0: episode})


def test_only_fixed_roots_are_restored():
    root = ET.fromstring("""
        <mujoco><worldbody>
        <body name="counter_main" pos="0.2 0.4 1" quat="2 0 0 0"><body name="box_main"/></body>
        <body name="bowl_main"><joint type="free"/></body><body name="robot0"/>
        </worldbody></mujoco>""")
    fixtures = fixture_poses(root)
    assert list(fixtures) == ["counter_main"]
    pos, quat = fixtures["counter_main"]
    np.testing.assert_array_equal(pos, [0.2, 0.4, 1])
    np.testing.assert_array_equal(quat, [1, 0, 0, 0])
    assert Task("libero_10", "KITCHEN_SCENE3_turn_on_the_stove").prompt == "turn on the stove"


def test_isolated_egl_rounding_is_bounded_in_area_and_magnitude():
    reference = np.zeros((224, 224, 3), dtype=np.uint8)
    other = reference.copy()
    other.flat[:9] = 1
    check_pixels(reference, other, "wrist")
    other.flat[0] = 255
    with pytest.raises(ValueError, match="wrist"):
        check_pixels(reference, other, "wrist")
    other.flat[:16] = 1
    with pytest.raises(ValueError, match="wrist"):
        check_pixels(reference, other, "wrist")
