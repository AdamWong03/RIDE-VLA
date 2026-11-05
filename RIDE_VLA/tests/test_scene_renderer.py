"""Tests for the Level-2 re-render pair.

The simulator half is measured by `tools/check_level2_render.py` (MAE per category, exact
``restore()``, 2.1 ms/frame). What is testable without EGL is the part that can silently
corrupt training: which category is allowed in, that the magnitudes cannot collapse to a
no-op, and that a pair built in the pool actually reaches the model's perturbed branch
instead of being overwritten by a PIL draw.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from ride_vla.data.online_demo_generator import GeneratedDemo, OnlineDemoPool
from ride_vla.data.scene_renderer import (
    RENDER_CATEGORIES,
    _hue_shift,
    _quat_mul,
    _rotate_local,
    sample_perturbation,
)
from ride_vla.frameworks.ride_perturbation import PairedPerturbationSampler

CFG = {"category_probs": {c: 1.0 / len(RENDER_CATEGORIES) for c in RENDER_CATEGORIES},
       "severity_probs": {"mild": 1.0, "moderate": 0.0}}


# ------------------------------------------------------------------ sampling
def test_only_render_categories_are_ever_drawn():
    rng = np.random.default_rng(0)
    drawn = {sample_perturbation(rng, CFG).category for _ in range(300)}
    assert drawn == set(RENDER_CATEGORIES)


def test_camera_translation_has_a_floor_and_a_ceiling():
    rng = np.random.default_rng(1)
    for _ in range(200):
        perturbation = sample_perturbation(rng, CFG)
        if perturbation.category != "camera":
            continue
        magnitude = max(abs(v) for v in perturbation.parameters["translation"])
        assert 0.01 <= magnitude <= 0.03, "a 0-move camera is a wasted second forward"


def test_lighting_only_dims_by_default_so_the_change_is_visible():
    """Brightening saturates against LIBERO's lit table (measured 2.8 MAE) and is off."""
    rng = np.random.default_rng(2)
    intensities = [sample_perturbation(rng, CFG).parameters.get("intensity") for _ in range(300)]
    intensities = [value for value in intensities if value is not None]
    assert intensities and max(intensities) < 1.0


def test_background_flattens_the_texture_or_the_colour_would_not_show():
    rng = np.random.default_rng(3)
    for _ in range(200):
        perturbation = sample_perturbation(rng, CFG)
        if perturbation.category == "background":
            assert perturbation.parameters["flatten_texture"] is True
            assert perturbation.parameters["gain"] < 1.0


def test_sampling_is_reproducible_from_the_seed():
    a = [sample_perturbation(np.random.default_rng(7), CFG).as_dict() for _ in range(5)]
    b = [sample_perturbation(np.random.default_rng(7), CFG).as_dict() for _ in range(5)]
    assert a == b


# ------------------------------------------------------------------ math
def test_quaternion_helpers_preserve_norm_and_identity():
    quat = np.array([1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(_rotate_local(quat, np.zeros(3)), quat)
    rotated = _rotate_local(quat, np.array([0.0, 0.0, 0.3]))
    assert np.isclose(np.linalg.norm(rotated), 1.0)
    # half of 0.3 rad about z -> sin(0.15) on the z component
    assert rotated[3] == pytest.approx(np.sin(0.15), abs=1e-9)
    np.testing.assert_allclose(_quat_mul(quat, quat), quat)


def test_hue_shift_keeps_values_in_range_and_zero_is_identity():
    rgb = np.array([0.2, 0.5, 0.9])
    np.testing.assert_allclose(_hue_shift(rgb, 0.0), rgb)
    shifted = _hue_shift(rgb, 0.4)
    assert np.all(shifted >= 0.0) and np.all(shifted <= 1.0)


# ------------------------------------------------------------------ the pair
class FakeRenderer:
    camera_keys = ("agentview",)

    def __init__(self):
        self.applied = None

    def apply(self, perturbation):
        self.applied = perturbation
        return perturbation

    def restore(self):
        self.applied = None

    def render(self, state):
        return {"agentview": np.full((2, 2, 3), int(np.sum(state) + 1) % 255, dtype=np.uint8)}


class FakeWorker:
    def __init__(self, success=True):
        self.renderer = None
        self.success = success

    def rollout(self, *args, **kwargs):
        states = np.arange(12 * 79, dtype=np.float64).reshape(12, 79)
        return GeneratedDemo(
            suite="s", task="t", source="robot_init", states=states,
            actions=np.zeros((12, 7)), proprio=np.zeros((12, 8)),
            images={"agentview": np.zeros((12, 4, 4, 3), dtype=np.uint8)},
            success=self.success, seed=0, steps=12,
        )

    def render_pair(self, demo, perturbation):
        if self.renderer is None:
            raise RuntimeError("no renderer")
        self.renderer.apply(perturbation)
        try:
            return {key: np.stack([self.renderer.render(s)["agentview"] for s in demo.states])
                    for key in self.renderer.camera_keys}
        finally:
            self.renderer.restore()

    def close(self):
        pass


def test_a_successful_episode_gets_a_same_state_render_pair():
    worker = FakeWorker()
    pool = OnlineDemoPool(
        lambda rng: (np.zeros(79), None, "robot_init", ()),
        lambda: worker,
        suite="s", task="t", capacity=4, seed=0,
        perturbation_config=CFG,
        renderer_factory=lambda w: setattr(w, "renderer", FakeRenderer()) or w.renderer,
    )
    pool.start()
    try:
        import time
        deadline = time.time() + 10
        demo = None
        while demo is None and time.time() < deadline:
            time.sleep(0.02)
            demo = pool.sample()
    finally:
        pool.stop()
    assert demo is not None and demo.success
    assert demo.perturbed_variants, "an accepted episode must carry at least one twin"
    for variant in demo.perturbed_variants:
        # one perturbed frame per recorded frame: the pair is aligned in time by construction
        assert variant["images"]["agentview"].shape[0] == demo.images["agentview"].shape[0]
        assert variant["perturbation"]["category"] in RENDER_CATEGORIES
    stats = pool.stats_dict()
    assert stats["render_pairs"] >= 1 and stats["render_errors"] == 0


def test_a_render_failure_does_not_discard_the_episode():
    class BrokenWorker(FakeWorker):
        def render_pair(self, demo, perturbation):
            raise RuntimeError("EGL exploded")

    pool = OnlineDemoPool(
        lambda rng: (np.zeros(79), None, "robot_init", ()),
        BrokenWorker, suite="s", task="t", capacity=4, seed=0,
        perturbation_config=CFG, renderer_factory=lambda w: FakeRenderer(),
    )
    pool.start()
    try:
        import time
        deadline = time.time() + 10
        demo = None
        while demo is None and time.time() < deadline:
            time.sleep(0.02)
            demo = pool.sample()
    finally:
        pool.stop()
    assert demo is not None, "a good episode must not be lost to a rendering problem"
    assert demo.perturbed_variants == []
    assert pool.stats_dict()["render_errors"] >= 1


# ------------------------------------------------------------------ accounting
def test_the_model_prefers_a_prepaired_view_and_still_counts_it():
    """A sample that already carries its twin must not be re-drawn from PIL."""
    sampler = PairedPerturbationSampler(config={
        "category_probs": {"clean": 0.0, "appearance": 0.0, "sensor": 0.0,
                           "language": 0.0, "combined": 1.0},
    })
    sample = {
        "image": [Image.new("RGB", (4, 4), (10, 10, 10))],
        "lang": "put the cream cheese in the bowl",
        "state": np.zeros(8), "action": np.zeros((8, 7)),
        "_paired_image": [Image.new("RGB", (4, 4), (200, 30, 30))],
        "_paired_category": "camera",
    }
    from ride_vla.frameworks.pi05_intent import PI05Intent

    class Toy(PI05Intent):
        pass

    toy = Toy.__new__(Toy)
    toy.perturb_sampler = sampler
    toy.latest_perturbation_meta = []
    toy._perturb_batches_seen = 0

    out = toy._perturb_examples([sample])
    pixel = np.asarray(out[0]["image"][0])[0, 0]
    assert tuple(pixel) == (200, 30, 30), "the rendered twin must win over a PIL draw"
    assert out[0]["lang"] == sample["lang"], "a camera pair does not rewrite the instruction"
    assert sampler.stats["prepaired/camera"] == 1
    assert sampler.effective_perturbation_rate == 1.0


def test_a_sample_without_a_pair_is_still_drawn_normally():
    sampler = PairedPerturbationSampler(config={
        "category_probs": {"clean": 0.0, "appearance": 1.0, "sensor": 0.0,
                           "language": 0.0, "combined": 0.0},
    })
    sample = {"image": [Image.new("RGB", (8, 8), (128, 128, 128))],
              "lang": "x", "state": np.zeros(8), "action": np.zeros((8, 7))}
    from ride_vla.frameworks.pi05_intent import PI05Intent

    toy = PI05Intent.__new__(PI05Intent)
    toy.perturb_sampler = sampler
    toy.latest_perturbation_meta = []
    toy._perturb_batches_seen = 0
    out = toy._perturb_examples([sample])
    assert len(out[0]["image"]) == 1
    assert sampler.stats["prepaired/camera"] == 0


def test_an_episode_carries_as_many_variants_as_configured():
    """Resampling makes one perturbation per episode too few for the camera axis."""
    worker = FakeWorker()
    pool = OnlineDemoPool(
        lambda rng: (np.zeros(79), None, "robot_init", ()),
        lambda: worker, suite="s", task="t", capacity=2, seed=0,
        perturbation_config=CFG, render_variants=3,
        renderer_factory=lambda w: setattr(w, "renderer", FakeRenderer()) or w.renderer,
    )
    pool.start()
    try:
        import time
        deadline = time.time() + 10
        demo = None
        while demo is None and time.time() < deadline:
            time.sleep(0.02)
            demo = pool.sample()
    finally:
        pool.stop()
    assert demo is not None
    assert len(demo.perturbed_variants) == 3
    stats = pool.stats_dict()
    assert stats["render_pairs"] >= 3 and stats["render_pairs"] % 3 == 0, \
        "variants are counted, not episodes"
