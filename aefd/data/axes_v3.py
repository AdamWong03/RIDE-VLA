"""Single-factor 4-axis pairing helpers for Phase 2A / 2B (v3 extension).

Each paired access draws exactly one invariance axis from ``DEFAULT_AXIS_PROBS``:
- ``camera`` (0.45): clean agentview vs. cached perturbed camera pose; shared original prompt.
- ``sensor`` (0.20): clean agentview vs. one ``sensor_v3`` op on clean; shared original prompt.
- ``photometric`` (0.15): clean agentview vs. strong lighting/color jitter on clean; shared original prompt.
- ``language`` (0.20): identical clean agentview on both views; original prompt vs. verified rewrite.

Keeping all axis logic, calibration config, and per-axis E weight statistics in one
self-contained module leaves existing ``paired_*_v3`` defaults untouched until opted in.
"""
from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from aefd.data.sensor_v3 import augment_sensor

AXES: tuple[str, ...] = ("camera", "sensor", "photometric", "language")

DEFAULT_AXIS_PROBS: dict[str, float] = {
    "camera": 0.45,
    "sensor": 0.20,
    "photometric": 0.15,
    "language": 0.20,
}

# Initial photometric ranges for single-side lighting/color perturbation.
# Calibrate against LIBERO-Plus Light stats before launching Phase 2 and log
# the final dict into training.json / protocol.json.
DEFAULT_PHOTOMETRIC_PARAMS: dict[str, tuple[float, float]] = {
    "brightness": (0.50, 1.50),
    "contrast": (0.45, 1.55),
    "saturation": (0.35, 1.65),
    "gamma": (0.70, 1.40),
}

_LUT_VALUES = np.arange(256, dtype=np.float32)
_CV2 = None


def _cv2_runtime():
    """Lazy-import OpenCV once per worker with single-threaded tiny-image ops."""
    global _CV2
    if _CV2 is None:
        import cv2 as module
        module.setNumThreads(1)
        _CV2 = module
    return _CV2


def validate_axis_probs(probs: Mapping[str, float]) -> dict[str, float]:
    """Validate and normalize an axis probability mapping."""
    unknown = set(probs) - set(AXES)
    if unknown:
        raise ValueError(f"unknown pair axis name(s): {sorted(unknown)}")
    normalized: dict[str, float] = {}
    for axis in AXES:
        value = float(probs.get(axis, 0.0))
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"axis probability for {axis!r} must be finite and >= 0, got {value}")
        normalized[axis] = value
    total = sum(normalized.values())
    if total <= 0.0:
        raise ValueError("at least one pair axis must have positive probability")
    return {axis: value / total for axis, value in normalized.items()}


def validate_photometric_params(
    params: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, tuple[float, float]]:
    """Validate photometric ranges, filling unspecified keys from the defaults."""
    resolved: dict[str, tuple[float, float]] = {}
    supplied = {} if params is None else dict(params)
    unknown = set(supplied) - set(DEFAULT_PHOTOMETRIC_PARAMS)
    if unknown:
        raise ValueError(f"unknown photometric parameter(s): {sorted(unknown)}")
    for key, default in DEFAULT_PHOTOMETRIC_PARAMS.items():
        value = supplied.get(key, default)
        if not isinstance(value, Sequence) or isinstance(value, str | bytes) or len(value) != 2:
            raise ValueError(f"photometric parameter {key!r} must be a (low, high) pair")
        low, high = float(value[0]), float(value[1])
        if not (math.isfinite(low) and math.isfinite(high)) or low <= 0.0 or low > high:
            raise ValueError(f"photometric parameter {key!r} needs finite 0 < low <= high, got {(low, high)}")
        resolved[key] = (low, high)
    return resolved


def parse_axis_probs(value: str | Mapping[str, float] | None) -> dict[str, float] | None:
    """Parse ``--axis-probs`` JSON (or accept a mapping) and normalize it."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"axis probabilities must be JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("axis probabilities must be a JSON object")
    return validate_axis_probs(value)


def parse_photometric_params(
    value: str | Mapping[str, Sequence[float]] | None,
) -> dict[str, tuple[float, float]] | None:
    """Parse ``--photometric-params`` JSON (or accept a mapping) and validate ranges."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"photometric parameters must be JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("photometric parameters must be a JSON object")
    return validate_photometric_params(value)


def axes_config(
    probs: Mapping[str, float] | None = None,
    photometric_params: Mapping[str, tuple[float, float]] | None = None,
    *,
    perturbed_fm_weight: float = 1.0,
) -> dict[str, Any]:
    """Serializable protocol description for args.json / training.json."""
    weight = float(perturbed_fm_weight)
    if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError(f"perturbed_fm_weight must be in [0, 1], got {perturbed_fm_weight}")
    resolved_probs = validate_axis_probs(DEFAULT_AXIS_PROBS if probs is None else probs)
    resolved_photo = validate_photometric_params(photometric_params)
    return {
        "mode": "single_factor_4axis",
        "single_factor_isolation": True,
        "independent_color_jitter": False,
        "independent_sensor_aug": False,
        "perturbed_fm_weight": weight,
        "axis_probs": resolved_probs,
        "photometric_params": {k: [float(v[0]), float(v[1])] for k, v in resolved_photo.items()},
    }


@dataclass(frozen=True)
class AxisSampler:
    """Prevalidated CDF sampler for the per-sample data-loader hot path."""

    axes: tuple[str, ...]
    cdf: tuple[float, ...]

    @classmethod
    def from_probs(cls, probs: Mapping[str, float] | None = None) -> AxisSampler:
        resolved = validate_axis_probs(DEFAULT_AXIS_PROBS if probs is None else probs)
        running = 0.0
        values = []
        for axis in AXES:
            running += resolved[axis]
            values.append(running)
        values[-1] = 1.0
        return cls(AXES, tuple(values))

    def sample(self, rng: np.random.Generator) -> str:
        index = bisect_right(self.cdf, float(rng.random()))
        return self.axes[min(index, len(self.axes) - 1)]

    __call__ = sample


def sample_axis(
    rng: np.random.Generator,
    probs: Mapping[str, float] | None = None,
) -> str:
    """Draw one pair axis from the validated distribution."""
    return AxisSampler.from_probs(probs).sample(rng)


def apply_photometric_perturbation(
    image: Image.Image,
    rng: np.random.Generator,
    params: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[Image.Image, dict[str, float]]:
    """Apply single-side lighting/color jitter to a uint8 RGB PIL image.

    Returns the perturbed image and the exact sampled factors for debugging/logging.
    """
    cfg = DEFAULT_PHOTOMETRIC_PARAMS if params is None else params
    b_lo, b_hi = cfg["brightness"]
    c_lo, c_hi = cfg["contrast"]
    s_lo, s_hi = cfg["saturation"]
    g_lo, g_hi = cfg["gamma"]

    brightness = float(rng.uniform(b_lo, b_hi))
    contrast = float(rng.uniform(c_lo, c_hi))
    saturation = float(rng.uniform(s_lo, s_hi))
    gamma = float(rng.uniform(g_lo, g_hi))

    cv2 = _cv2_runtime()
    array = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) and image.mode != "RGB"
                       else image, dtype=np.uint8)
    vals = _LUT_VALUES
    # Elementwise brightness and per-channel contrast are exact 256-entry C LUTs.
    bright_lut = np.rint(np.clip(vals * brightness, 0.0, 255.0)).astype(np.uint8)
    out = cv2.LUT(array, bright_lut)
    means = cv2.mean(out)[:3]
    contrast_lut = np.empty((256, 1, 3), dtype=np.uint8)
    for channel, mean in enumerate(means):
        contrast_lut[:, 0, channel] = np.rint(
            np.clip((vals - mean) * contrast + mean, 0.0, 255.0)).astype(np.uint8)
    out = cv2.LUT(out, contrast_lut)
    # RGB-mean saturation as one 3x3 matrix transform in C (no temporary gray image).
    off = (1.0 - saturation) / 3.0
    matrix = np.full((3, 3), off, dtype=np.float32)
    np.fill_diagonal(matrix, saturation + off)
    out = cv2.transform(out, matrix)
    if gamma != 1.0:
        gamma_lut = np.rint(np.clip((vals / 255.0) ** gamma * 255.0, 0.0, 255.0)).astype(np.uint8)
        out = cv2.LUT(out, gamma_lut)
    return Image.fromarray(out), {
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "gamma": gamma,
    }


@dataclass(frozen=True)
class AxisPair:
    """Resolved single-factor pair before image preprocessing/tokenization."""

    axis: str
    clean_image: Image.Image
    perturbed_image: Image.Image
    prompt_clean: str
    prompt_perturbed: str
    sensor_op: str = "none"
    photometric_factors: dict[str, float] | None = None

    def meta_fields(self) -> dict[str, Any]:
        return {
            "pair_axis": self.axis,
            "paraphrased": self.prompt_perturbed != self.prompt_clean,
            "sensor_clean": "none",
            "sensor_perturbed": self.sensor_op,
        }


def build_single_factor_pair(
    axis: str,
    *,
    clean_image: Image.Image,
    camera_perturbed_image: Image.Image | None = None,
    canonical_prompt: str,
    rewrites: Sequence[str] | None,
    pixel_rng: np.random.Generator,
    text_rng: np.random.Generator,
    sensor_fn=None,
    photometric_params: Mapping[str, tuple[float, float]] | None = None,
) -> AxisPair:
    """Construct one strictly single-factor pair for ``axis``.

    For ``language``, both views share the exact same ``clean_image`` and only
    ``prompt_perturbed`` uses a rewrite (falling back to ``canonical_prompt`` if
    ``rewrites`` is empty). For visual axes, both views share ``canonical_prompt``.
    """
    if axis == "camera":
        if camera_perturbed_image is None:
            raise ValueError("camera pair axis requires camera_perturbed_image")
        return AxisPair(
            axis="camera",
            clean_image=clean_image,
            perturbed_image=camera_perturbed_image,
            prompt_clean=canonical_prompt,
            prompt_perturbed=canonical_prompt,
        )
    if axis == "sensor":
        sensor_fn = augment_sensor if sensor_fn is None else sensor_fn
        pert, op = sensor_fn(clean_image, pixel_rng, 1.0)
        return AxisPair(
            axis="sensor",
            clean_image=clean_image,
            perturbed_image=pert,
            prompt_clean=canonical_prompt,
            prompt_perturbed=canonical_prompt,
            sensor_op=str(op),
        )
    if axis == "photometric":
        pert, factors = apply_photometric_perturbation(clean_image, pixel_rng, photometric_params)
        return AxisPair(
            axis="photometric",
            clean_image=clean_image,
            perturbed_image=pert,
            prompt_clean=canonical_prompt,
            prompt_perturbed=canonical_prompt,
            photometric_factors=factors,
        )
    if axis == "language":
        chosen = (str(rewrites[int(text_rng.integers(len(rewrites)))])
                  if rewrites else canonical_prompt)
        return AxisPair(
            axis="language",
            clean_image=clean_image,
            perturbed_image=clean_image,
            prompt_clean=canonical_prompt,
            prompt_perturbed=chosen,
        )
    raise ValueError(f"unknown pair axis {axis!r}; expected one of {AXES}")


AXIS_STAT_FIELDS = 8  # count, active, w_sum, w_sq, alpha_sum, alpha_sq, gap_sum, agree_sum


def summarize_axis_sums(sums: np.ndarray, axes: Sequence[str] = AXES) -> dict[str, Any]:
    """Turn per-axis moment sums ``[n_axes, 8]`` into flat metrics fields."""
    array = np.asarray(sums, dtype=np.float64)
    if array.shape != (len(axes), AXIS_STAT_FIELDS):
        raise ValueError(f"axis sums must have shape {(len(axes), AXIS_STAT_FIELDS)}, got {array.shape}")
    out: dict[str, Any] = {}

    def mean_std(total: float, total_sq: float, count: float) -> tuple[float | None, float | None]:
        if count <= 0.0:
            return None, None
        mean = total / count
        var = max(0.0, total_sq / count - mean * mean)
        return mean, math.sqrt(var)

    for index, axis in enumerate(axes):
        count, active, w_sum, w_sq, a_sum, a_sq, gap_sum, agree_sum = (
            float(value) for value in array[index])
        w_mean, w_std = mean_std(w_sum, w_sq, active)
        a_mean, a_std = mean_std(a_sum, a_sq, active)
        prefix = f"axis_{axis}"
        out[f"{prefix}_count"] = round(count)
        out[f"{prefix}_active"] = round(active)
        out[f"{prefix}_gap_mean"] = (gap_sum / count) if count > 0.0 else None
        out[f"{prefix}_sd_weight_mean"] = w_mean
        out[f"{prefix}_sd_weight_std"] = w_std
        out[f"{prefix}_sd_alpha_mean"] = a_mean
        out[f"{prefix}_sd_alpha_std"] = a_std
        out[f"{prefix}_sd_direction_agree_rate"] = (agree_sum / active) if active > 0.0 else None
    return out


class AxisStatsTracker:
    """Accumulate per-axis counts and E weight/alpha moments in pure NumPy.

    The vectorised ``update`` is suitable for the assembled CPU window from a
    training log interval, and ``merge_sums`` lets distributed ranks combine
    their moment sums with one small all-reduce.
    """

    def __init__(self, axes: Sequence[str] = AXES) -> None:
        self.axes = tuple(axes)
        self._position = {axis: index for index, axis in enumerate(self.axes)}
        self.reset()

    def reset(self) -> None:
        self._sums = np.zeros((len(self.axes), AXIS_STAT_FIELDS), dtype=np.float64)

    def sums_array(self) -> np.ndarray:
        return self._sums.copy()

    def merge_sums(self, sums: np.ndarray) -> None:
        array = np.asarray(sums, dtype=np.float64)
        if array.shape != self._sums.shape:
            raise ValueError(f"axis sums must have shape {self._sums.shape}, got {array.shape}")
        self._sums += array

    def update(
        self,
        pair_axes: Sequence[str],
        *,
        weight_row: Sequence[float] | np.ndarray,
        alpha_row: Sequence[float] | np.ndarray,
        active_row: Sequence[bool] | np.ndarray,
        gap_row: Sequence[float] | np.ndarray,
        direction_agree_row: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        w = np.asarray(weight_row, dtype=np.float64)
        a = np.asarray(alpha_row, dtype=np.float64)
        act = np.asarray(active_row, dtype=bool)
        g = np.asarray(gap_row, dtype=np.float64)
        agr = None if direction_agree_row is None else np.asarray(direction_agree_row, dtype=np.float64)
        n = len(pair_axes)
        if not (w.shape[0] == n and a.shape[0] == n and act.shape[0] == n and g.shape[0] == n):
            raise ValueError("pair_axes and metric arrays must have the same length")
        if agr is not None and agr.shape[0] != n:
            raise ValueError("direction_agree_row length must match pair_axes")
        try:
            ids = np.fromiter((self._position[axis] for axis in pair_axes), dtype=np.intp, count=n)
        except KeyError as exc:
            raise ValueError(f"unknown axis {exc.args[0]!r}") from exc
        if n == 0:
            return
        act_f = act.astype(np.float64)
        n_axes = len(self.axes)
        self._sums[:, 0] += np.bincount(ids, minlength=n_axes)
        self._sums[:, 1] += np.bincount(ids, weights=act_f, minlength=n_axes)
        self._sums[:, 2] += np.bincount(ids, weights=w * act_f, minlength=n_axes)
        self._sums[:, 3] += np.bincount(ids, weights=w * w * act_f, minlength=n_axes)
        self._sums[:, 4] += np.bincount(ids, weights=a * act_f, minlength=n_axes)
        self._sums[:, 5] += np.bincount(ids, weights=a * a * act_f, minlength=n_axes)
        self._sums[:, 6] += np.bincount(ids, weights=g, minlength=n_axes)
        if agr is not None:
            self._sums[:, 7] += np.bincount(ids, weights=agr * act_f, minlength=n_axes)

    def summarize(self) -> dict[str, Any]:
        """Return flat metrics suitable for merging into a ``metrics.jsonl`` record."""
        return summarize_axis_sums(self._sums, self.axes)
