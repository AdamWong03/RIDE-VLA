from types import SimpleNamespace

import numpy as np
import pytest

from aefd.data.pairs import CATEGORIES, sample_variant
from aefd.data.render import ScenePerturbation, changed


def variants():
    rng = np.random.default_rng(84)
    args = (np.array([0.0, 0.5, 1.5]), np.array([1.0, 0.0, 0.0, 0.0]), 0.8)
    return [sample_variant(rng, "pick up the red cup", args) for _ in range(300)]


def test_six_interventions_are_reproducible_and_protect_color_terms():
    samples = variants()
    assert samples == variants()
    assert {v.category for v in samples} == set(CATEGORIES)
    assert all("saturation" not in v.ops for v in samples)


def test_sensor_changes_only_the_external_view():
    variant = next(x for x in variants() if x.category == "sensor")
    rng = np.random.default_rng(7)
    views = tuple(rng.integers(256, size=(32, 32, 3), dtype=np.uint8) for _ in range(2))
    front, wrist = variant.apply(views, rng)
    assert wrist is views[1]
    assert not np.array_equal(front, views[0])


@pytest.mark.parametrize("category", ["camera", "lighting", "background"])
def test_failed_render_restores_simulator(category):
    model = SimpleNamespace(
        cam_pos=np.ones((2, 3)),
        cam_quat=np.array([[1.0, 0.0, 0.0, 0.0]] * 2),
        light_diffuse=np.ones((1, 3)),
        light_pos=np.zeros((1, 3)),
        mat_rgba=np.ones((3, 4)),
        mat_texid=np.arange(3),
    )
    params = {
        "camera": {"translation": [0, 0.2, 0], "rotation": [0.2, 0, 0]},
        "lighting": {"intensity": 0.5, "shift": [1, 2, 3]},
        "background": {"gain": 0.7, "hue_delta": 0.1, "flatten_texture": True},
    }
    change = ScenePerturbation(category, "mild", params[category])
    sim = SimpleNamespace(model=model, forward=lambda: None)
    before = {k: v.copy() for k, v in vars(model).items()}

    def render():
        with changed(sim, 0, np.array([2]), change):
            assert any(not np.array_equal(getattr(model, k), v) for k, v in before.items())
            raise RuntimeError("failed render")

    with pytest.raises(RuntimeError, match="render"):
        render()
    for name, arr in before.items():
        np.testing.assert_array_equal(getattr(model, name), arr)
