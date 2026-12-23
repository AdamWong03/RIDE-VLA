"""Check the observation clock and preserve the random draws of sensor transforms."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from aefd.eval import libero_env, libero_plus
from tests.test_actors import FakeEnv, policy_recording


class CameraEnv(FakeEnv):
    def __init__(self, noise=0):
        super().__init__()
        self.noise = noise
        self.renders = []
        self.severities = []
        self.sensors = {
            name: SimpleNamespace(_sensor=self.render, _current_observed_value=None)
            for name in ("agentview_image", "robot0_eye_in_hand_image")
        }
        self.env = SimpleNamespace(_observables=self.sensors)

    def render(self, _cache):
        self.renders.append(self.steps)
        return self.steps

    def step(self, action):
        reply = super().step(action)
        self.severities.append(self.noise)
        for sensor in self.sensors.values():
            sensor._current_observed_value = sensor._sensor({})
        return reply

    def close(self):
        pass


@pytest.mark.parametrize(
    ("track", "noise", "enabled", "held"),
    [
        ("Camera Viewpoints", 0, True, True),
        ("Camera Viewpoints", 0, False, False),
        ("Light Conditions", 0, True, True),
        ("Sensor Noise", 11, True, True),
        ("Sensor Noise", 30, True, True),
        ("Sensor Noise", 31, True, True),
        ("Sensor Noise", 49, True, True),
        ("Sensor Noise", 51, True, False),
        ("Sensor Noise", 1, True, True),
        ("Sensor Noise", 10, True, True),
    ],
)
def test_settle_and_replan_clock_are_preserved(track, noise, enabled, held):
    env = CameraEnv(noise)
    task = libero_plus.Task("libero_spatial", 1, track, "task.bddl", "do", init_state=np.zeros(1))
    batches = []
    rows = libero_plus.run_unit(
        [task],
        policy_recording(batches),
        suite=task.suite,
        make_env=lambda *a, **kw: env,
        replan_steps=5,
        max_steps=12,
        fast_sim=enabled,
    )
    settle = libero_env.NUM_STEPS_WAIT
    assert env.steps == settle + 12
    assert batches == [1, 1, 1]
    assert rows[track]["timeout_count"] == 1
    expected = [settle, settle + 5, settle + 10] if held else list(range(1, env.steps + 1))
    assert env.renders == [step for step in expected for _ in range(2)]
    assert env.noise == noise
    assert env.severities == [noise if i in expected else 0 for i in range(1, env.steps + 1)]


def test_rgb_callbacks_are_restored_after_a_step_error():
    env = CameraEnv(noise=25)
    before = [s._sensor for s in env.sensors.values()]
    with pytest.raises(RuntimeError, match="step failed"), libero_env.hold_rgb(env):
        raise RuntimeError("step failed")
    assert [s._sensor for s in env.sensors.values()] == before
    assert env.noise == 25


@pytest.mark.parametrize("noise", [1, 10, 11, 30, 31, 40, 41, 46, 50])
def test_discarded_blur_keeps_post_physics_draw_order(noise):
    env = CameraEnv(noise)
    state = np.random.get_state()
    try:
        np.random.seed(17)
        with libero_env.hold_rgb(env):
            assert env.noise == 0
            physics = np.random.normal(size=5)
        following = np.random.random(20)
    finally:
        np.random.set_state(state)
    rng = np.random.RandomState(17)
    np.testing.assert_array_equal(physics, rng.normal(size=5))
    if noise <= 10:
        rng.uniform(-45, 45)
    elif 31 <= noise <= 40:
        for width in (1, 2, 4, 8, 16, 32, 64, 128):
            for _ in range(3):
                rng.uniform(-1.0, 1.0, (width, width))
    elif noise > 40:
        border, passes = {41: (1, 3), 46: (3, 2), 50: (5, 1)}[noise]
        rng.randint(-border, border, size=(passes, 256 - 2 * border, 256 - 2 * border, 2))
    np.testing.assert_array_equal(following, rng.random(20))
    assert env.noise == noise


def test_scene_cache_keeps_one_pristine_model_and_restores_factories(monkeypatch):
    builds = []

    class Sim:
        def __init__(self, model):
            self.model = model

    def build(xml):
        builds.append(xml)
        return {"position": 0}

    base = SimpleNamespace(MjSim=Sim)
    original = object()
    wrapper = SimpleNamespace(glass_blur=original)
    monkeypatch.setitem(sys.modules, "libero.libero.envs", SimpleNamespace(env_wrapper=wrapper))
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(MjModel=SimpleNamespace(from_xml_string=build)))
    monkeypatch.setitem(sys.modules, "robosuite.environments", SimpleNamespace(base=base))

    def replay():
        first = base.MjSim.from_xml_string("A")
        first.model["position"] = 1
        assert base.MjSim.from_xml_string("A").model["position"] == 0
        base.MjSim.from_xml_string("B")
        base.MjSim.from_xml_string("A")
        assert wrapper.glass_blur is not original
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"), libero_env.fast_simulation():
        replay()
    assert builds == ["A", "B", "A"]
    assert base.MjSim is Sim
    assert wrapper.glass_blur is original


@pytest.mark.parametrize("severity", range(1, 11))
def test_glass_pixels_and_following_rng_match_sequential_draws(severity):
    pytest.importorskip("numba")
    gaussian = pytest.importorskip("skimage.filters").gaussian
    from PIL import Image

    from aefd.eval.sensors import glass_blur

    rgb = np.random.default_rng(42).integers(256, size=(21, 25, 3), dtype=np.uint8)
    state = np.random.get_state()
    try:
        np.random.seed(17)
        actual = glass_blur(Image.fromarray(rgb), severity)
        following = np.random.random(20)
    finally:
        np.random.set_state(state)

    # Slow, literal LIBERO-plus loop. Its assignments deliberately alias the two RGB slices.
    rng = np.random.RandomState(17)
    sigma, d, repeats = [
        (0.5, 1, 3),
        (0.7, 1, 3),
        (0.9, 2, 3),
        (1.0, 2, 2),
        (1.1, 3, 2),
        (1.3, 3, 2),
        (1.5, 4, 2),
        (1.8, 4, 2),
        (2.2, 5, 1),
        (2.5, 5, 1),
    ][severity - 1]
    pixels = np.uint8(gaussian(rgb / 255.0, sigma=sigma, channel_axis=-1) * 255)
    for _ in range(repeats):
        for y in range(rgb.shape[0] - d, d, -1):
            for x in range(rgb.shape[1] - d, d, -1):
                dx, dy = rng.randint(-d, d, size=2)
                pixels[y, x], pixels[y + dy, x + dx] = pixels[y + dy, x + dx], pixels[y, x]
    expected = np.uint8(np.clip(gaussian(pixels / 255.0, sigma=sigma, channel_axis=-1), 0, 1) * 255)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(following, rng.random(20))
