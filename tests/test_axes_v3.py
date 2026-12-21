"""Unit tests for the Phase 2A / 2B single-factor 4-axis pairing module."""
from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from aefd.data.axes_v3 import (
    AXES,
    DEFAULT_AXIS_PROBS,
    AxisSampler,
    AxisStatsTracker,
    apply_photometric_perturbation,
    axes_config,
    build_single_factor_pair,
    parse_axis_probs,
    parse_photometric_params,
    sample_axis,
    summarize_axis_sums,
    validate_axis_probs,
    validate_photometric_params,
)


def _dummy_image(seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(20, 235, size=(32, 32, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def test_validate_and_sample_axis_distribution():
    probs = validate_axis_probs(DEFAULT_AXIS_PROBS)
    assert set(probs) == set(AXES)
    assert math.isclose(sum(probs.values()), 1.0, rel_tol=1e-9)

    rng = np.random.default_rng(123)
    counts = dict.fromkeys(AXES, 0)
    n = 4000
    for _ in range(n):
        counts[sample_axis(rng, probs)] += 1
    for axis, expected in probs.items():
        observed = counts[axis] / n
        assert abs(observed - expected) < 0.03, f"{axis}: {observed:.3f} vs {expected:.3f}"


def test_validate_axis_probs_errors():
    with pytest.raises(ValueError, match="unknown"):
        validate_axis_probs({"camera": 0.5, "bogus": 0.5})
    with pytest.raises(ValueError, match="finite"):
        validate_axis_probs({"camera": -0.1})
    with pytest.raises(ValueError, match="positive"):
        validate_axis_probs({"camera": 0.0})


def test_axes_config_marks_isolation_flags():
    cfg = axes_config(perturbed_fm_weight=0.0)
    assert cfg["mode"] == "single_factor_4axis"
    assert cfg["single_factor_isolation"] is True
    assert cfg["independent_color_jitter"] is False
    assert cfg["independent_sensor_aug"] is False
    assert cfg["perturbed_fm_weight"] == 0.0
    assert math.isclose(sum(cfg["axis_probs"].values()), 1.0)


def test_single_factor_camera_isolation():
    clean = _dummy_image(1)
    cam = _dummy_image(2)
    pair = build_single_factor_pair(
        "camera",
        clean_image=clean,
        camera_perturbed_image=cam,
        canonical_prompt="pick up the bowl",
        rewrites=["lift the bowl"],
        pixel_rng=np.random.default_rng(0),
        text_rng=np.random.default_rng(0),
    )
    assert pair.clean_image is clean
    assert pair.perturbed_image is cam
    assert pair.prompt_clean == "pick up the bowl"
    assert pair.prompt_perturbed == "pick up the bowl"
    assert pair.meta_fields()["paraphrased"] is False
    assert pair.meta_fields()["pair_axis"] == "camera"


def test_single_factor_sensor_uses_clean_image_and_shared_prompt():
    clean = _dummy_image(1)
    cam = _dummy_image(2)

    def fake_sensor(img, rng, prob):
        assert img is clean
        assert prob == 1.0
        arr = np.asarray(img, dtype=np.uint8).copy()
        arr[:, :, 0] = 255
        return Image.fromarray(arr), "gaussian_noise"

    pair = build_single_factor_pair(
        "sensor",
        clean_image=clean,
        camera_perturbed_image=cam,
        canonical_prompt="pick up the bowl",
        rewrites=["lift the bowl"],
        pixel_rng=np.random.default_rng(7),
        text_rng=np.random.default_rng(7),
        sensor_fn=fake_sensor,
    )
    assert pair.clean_image is clean
    assert pair.prompt_clean == pair.prompt_perturbed == "pick up the bowl"
    assert pair.sensor_op == "gaussian_noise"
    assert not np.array_equal(np.asarray(pair.perturbed_image), np.asarray(cam))
    assert not np.array_equal(np.asarray(pair.perturbed_image), np.asarray(clean))


def test_single_factor_photometric_bounds_and_isolation():
    clean = _dummy_image(3)
    cam = _dummy_image(4)
    rng = np.random.default_rng(9)
    pert, factors = apply_photometric_perturbation(clean, rng)
    assert pert.size == clean.size
    assert pert.mode == "RGB"
    assert set(factors) == {"brightness", "contrast", "saturation", "gamma"}

    pair = build_single_factor_pair(
        "photometric",
        clean_image=clean,
        camera_perturbed_image=cam,
        canonical_prompt="put the cup on the plate",
        rewrites=["place the cup onto the plate"],
        pixel_rng=np.random.default_rng(9),
        text_rng=np.random.default_rng(9),
    )
    assert pair.clean_image is clean
    assert pair.prompt_clean == pair.prompt_perturbed == "put the cup on the plate"
    assert pair.meta_fields()["sensor_perturbed"] == "none"
    assert pair.photometric_factors is not None


def test_single_factor_language_shares_exact_image():
    clean = _dummy_image(5)
    cam = _dummy_image(6)
    pair = build_single_factor_pair(
        "language",
        clean_image=clean,
        camera_perturbed_image=cam,
        canonical_prompt="open the drawer",
        rewrites=["pull the drawer open", "slide out the drawer"],
        pixel_rng=np.random.default_rng(1),
        text_rng=np.random.default_rng(1),
    )
    assert pair.clean_image is clean
    assert pair.perturbed_image is clean
    assert pair.prompt_clean == "open the drawer"
    assert pair.prompt_perturbed in {"pull the drawer open", "slide out the drawer"}
    assert pair.meta_fields()["paraphrased"] is True


def test_axis_stats_tracker_moments():
    tracker = AxisStatsTracker()
    tracker.update(
        ["camera", "camera", "sensor", "language"],
        weight_row=[0.3, 0.7, 0.25, 0.5],
        alpha_row=[0.1, 0.9, 0.0, 0.5],
        active_row=[True, True, True, False],
        gap_row=[0.04, 0.06, 0.02, 0.0],
        direction_agree_row=[1.0, 0.0, 1.0, 0.0],
    )
    summary = tracker.summarize()
    assert summary["axis_camera_count"] == 2
    assert summary["axis_camera_active"] == 2
    assert math.isclose(summary["axis_camera_sd_weight_mean"], 0.5)
    assert math.isclose(summary["axis_camera_sd_weight_std"], 0.2)
    assert math.isclose(summary["axis_camera_sd_alpha_std"], 0.4)
    assert math.isclose(summary["axis_camera_sd_direction_agree_rate"], 0.5)
    assert math.isclose(summary["axis_sensor_sd_weight_mean"], 0.25)
    assert summary["axis_language_count"] == 1
    assert summary["axis_language_active"] == 0
    assert summary["axis_language_sd_weight_mean"] is None
    assert summary["axis_photometric_count"] == 0
    assert summary["axis_photometric_gap_mean"] is None


def test_axis_sampler_parser_and_merged_moments():
    sampler = AxisSampler.from_probs({"camera": 0.45, "sensor": 0.20,
                                      "photometric": 0.15, "language": 0.20})
    rng = np.random.default_rng(4)
    counts = dict.fromkeys(AXES, 0)
    for _ in range(2000):
        counts[sampler.sample(rng)] += 1
    for axis, expected in DEFAULT_AXIS_PROBS.items():
        assert abs(counts[axis] / 2000 - expected) < 0.04

    parsed = parse_axis_probs('{"camera": 3, "language": 1}')
    assert math.isclose(parsed["camera"], 0.75)
    assert math.isclose(parsed["language"], 0.25)
    photo = parse_photometric_params('{"brightness": [0.6, 1.4]}')
    assert photo["brightness"] == (0.6, 1.4)
    assert photo["contrast"] == validate_photometric_params(None)["contrast"]
    with pytest.raises(ValueError, match="JSON"):
        parse_axis_probs("[1, 2]")
    with pytest.raises(ValueError, match="unknown photometric"):
        validate_photometric_params({"blur": (0.5, 1.0)})
    with pytest.raises(ValueError, match="0 < low <= high"):
        validate_photometric_params({"gamma": (1.2, 0.8)})

    left = AxisStatsTracker()
    left.update(["camera", "language"], weight_row=[0.4, 0.5], alpha_row=[0.2, 0.5],
                active_row=[True, False], gap_row=[0.1, 0.0], direction_agree_row=[1, 0])
    right = AxisStatsTracker()
    right.update(["camera"], weight_row=[0.6], alpha_row=[0.8],
                 active_row=[True], gap_row=[0.2], direction_agree_row=[0])
    merged = AxisStatsTracker()
    merged.merge_sums(left.sums_array())
    merged.merge_sums(right.sums_array())
    summary = merged.summarize()
    assert summary["axis_camera_count"] == 2
    assert math.isclose(summary["axis_camera_sd_weight_mean"], 0.5)
    assert math.isclose(summary["axis_camera_sd_alpha_mean"], 0.5)
    assert summary["axis_camera_sd_direction_agree_rate"] == 0.5
    assert summary == summarize_axis_sums(merged.sums_array())
