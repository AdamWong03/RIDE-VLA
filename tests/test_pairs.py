"""The pair is the experiment: if a draw is not a perturbation, the step trains nothing.

These tests run on CPU with synthetic images. They pin the three ways this module has already
failed in this project: a category that cannot be built for the sample (identity pair while the
config says 100%), an appearance range whose mass sits at the identity, and a "combined" draw
that quietly becomes a single category.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from aefd.data.pairs import (
    DEFAULT_CONFIG,
    IMAGE_CATEGORIES,
    PairedPerturbationSampler,
    signed_magnitude,
)
from aefd.data.render import RENDER_CATEGORIES


def frames(n: int = 0, size: int = 48) -> list[Image.Image]:
    rng = np.random.default_rng(n)
    return [
        Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8), "RGB"),
        Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8), "RGB"),
    ]


def sampler(**overrides) -> PairedPerturbationSampler:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(overrides)
    return PairedPerturbationSampler(cfg, seed=7)


# ------------------------------------------------------------------ shares
def test_category_shares_match_the_frozen_taxonomy():
    s = sampler()
    for _ in range(4000):
        s.sample(frames(), "put the bowl on the plate")
    shares = s.stats()["by_category"]
    expected = s.category_probs
    for name, want in expected.items():
        assert abs(shares.get(name, 0.0) - want) < 0.03, (name, shares.get(name, 0.0), want)
    assert set(shares) == set(expected)


def test_no_clean_category_exists():
    with pytest.raises(ValueError, match="unknown perturbation categories"):
        sampler(category_probs={"clean": 0.5, "camera": 0.5})
    s = sampler(category_probs={"camera": 0.9, "sensor": 0.05})  # declared 0.95
    assert s.declared_sum == pytest.approx(0.95)
    assert sum(s.category_probs.values()) == pytest.approx(1.0)


def test_physical_state_categories_are_refused_not_ignored():
    with pytest.raises(ValueError, match="not an image transform"):
        sampler(category_probs={"camera": 0.5, "robot_init": 0.5})


# ------------------------------------------------------------- realisability
def test_without_a_renderer_no_render_request_escapes():
    s = sampler()
    for _ in range(500):
        example = s.sample(frames(), "pick up the black bowl", renderer=False)
        assert not example.needs_render
        assert set(example.applied) <= set(IMAGE_CATEGORIES)
    stats = s.stats(renderer=False)
    assert stats["redistributed_mass"] == pytest.approx(
        1.0 - sum(s.category_probs[k] for k in IMAGE_CATEGORIES)
    )
    assert set(stats["by_category"]) <= set(IMAGE_CATEGORIES)


def test_render_categories_come_back_as_requests_only():
    s = sampler(category_probs={"camera": 1.0, "lighting": 0.0, "background": 0.0,
                                "sensor": 0.0, "appearance": 0.0, "combined": 0.0})
    example = s.sample(frames(), "open the drawer")
    assert example.category == "camera"
    assert example.needs_render
    assert example.images is None
    assert example.render.category == "camera"
    assert example.render.severity in {"mild", "moderate"}


def test_combined_carries_one_render_and_one_image_op():
    s = sampler(category_probs={"camera": 0.0, "lighting": 0.0, "background": 0.0,
                                "sensor": 0.0, "appearance": 0.0, "combined": 1.0})
    seen = set()
    for _ in range(50):
        example = s.sample(frames(), "put the cream cheese in the bowl")
        assert example.needs_render
        assert example.images is not None
        assert example.render.category in RENDER_CATEGORIES
        assert len(example.applied) == 2
        seen.add(example.applied[1])
    assert seen == set(IMAGE_CATEGORIES)


# ------------------------------------------------------------------ magnitude
def test_appearance_never_lands_on_the_identity():
    s = sampler(category_probs={"camera": 0.0, "lighting": 0.0, "background": 0.0,
                                "sensor": 0.0, "appearance": 1.0, "combined": 0.0})
    before = frames(3)
    for _ in range(300):
        example = s.sample(before, "stack the blocks")
        assert any(
            not np.array_equal(np.asarray(a), np.asarray(b))
            for a, b in zip(before, example.images, strict=False)
        )
    assert s.stats()["effective_rate"] == 1.0
    assert not s.stats()["fallback"]


def test_signed_magnitude_respects_the_floor_and_the_side_mass():
    rng = np.random.default_rng(0)
    floor = 0.04
    values = np.array([signed_magnitude(rng, [0.90, 1.10], floor) for _ in range(20000)])
    assert np.all(np.abs(values - 1.0) >= floor - 1e-9)
    assert np.all(values >= 0.90 - 1e-9)
    assert np.all(values <= 1.10 + 1e-9)
    below = float(np.mean(values < 1.0))
    assert abs(below - 0.5) < 0.03


def test_a_range_with_no_room_above_the_floor_is_an_error():
    with pytest.raises(ValueError, match="no room above the floor"):
        signed_magnitude(np.random.default_rng(0), [0.99, 1.01], 0.04)


def test_colour_words_cap_the_severity_and_drop_saturation():
    s = sampler(category_probs={"camera": 0.0, "lighting": 0.0, "background": 0.0,
                                "sensor": 0.0, "appearance": 1.0, "combined": 0.0},
                severity_probs={"mild": 0.0, "moderate": 1.0})
    protected = [s.sample(frames(1), "put the red mug in the bowl").detail for _ in range(40)]
    assert all(d["color_protected"] for d in protected)
    assert all(d["effective_severity"] == "mild" for d in protected)
    assert all("saturation" not in d["ops"] for d in protected)

    plain = [s.sample(frames(1), "put the mug in the bowl").detail for _ in range(40)]
    assert not any(d["color_protected"] for d in plain)
    assert any("saturation" in d["ops"] for d in plain)


# ------------------------------------------------------------------ sensor
def test_sensor_ops_change_pixels_and_stay_in_range():
    s = sampler(category_probs={"camera": 0.0, "lighting": 0.0, "background": 0.0,
                                "sensor": 1.0, "appearance": 0.0, "combined": 0.0})
    ops = set()
    for _ in range(200):
        example = s.sample(frames(4), "open the top drawer")
        ops.update(example.detail["ops"])
        assert s.stats()["effective_rate"] == 1.0
    assert ops == {"gaussian_noise", "gaussian_blur", "jpeg"}


def test_prepaired_renders_are_counted_not_dropped():
    s = sampler()
    for _ in range(10):
        s.note_prepaired("camera", "mild")
    stats = s.stats()
    assert stats["prepaired"] == 10
    assert stats["effective_rate"] == 1.0
    assert stats["by_category"]["camera"] == 1.0


def test_seed_is_rank_dependent(monkeypatch):
    a = PairedPerturbationSampler(DEFAULT_CONFIG, seed=1)
    monkeypatch.setenv("RANK", "3")
    b = PairedPerturbationSampler(DEFAULT_CONFIG, seed=1)
    assert a.seed != b.seed
