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

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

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


def axes_config(
    probs: Mapping[str, float] | None = None,
    photometric_params: Mapping[str, tuple[float, float]] | None = None,
    *,
    perturbed_fm_weight: float = 1.0,
) -> dict[str, Any]:
    """Serializable protocol description for args.json / training.json."""
    if not 0.0 <= float(perturbed_fm_weight) <= 1.0:
        raise ValueError(f"perturbed_fm_weight must be in [0, 1], got {perturbed_fm_weight}")
    resolved_probs = validate_axis_probs(DEFAULT_AXIS_PROBS if probs is None else probs)
    resolved_photo = dict(DEFAULT_PHOTOMETRIC_PARAMS if photometric_params is None else photometric_params)
    return {
        "mode": "single_factor_4axis",
        "single_factor_isolation": True,
        "independent_color_jitter": False,
        "independent_sensor_aug": False,
        "perturbed_fm_weight": float(perturbed_fm_weight),
        "axis_probs": resolved_probs,
        "photometric_params": {k: [float(v[0]), float(v[1])] for k, v in resolved_photo.items()},
    }


def sample_axis(
    rng: np.random.Generator,
    probs: Mapping[str, float] | None = None,
) -> str:
    """Draw one pair axis from the validated distribution."""
    resolved = validate_axis_probs(DEFAULT_AXIS_PROBS if probs is None else probs)
    weights = np.array([resolved[axis] for axis in AXES], dtype=np.float64)
    idx = int(rng.choice(len(AXES), p=weights))
    return AXES[idx]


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

    x = np.asarray(image, dtype=np.float32) / 255.0
    x = np.clip(x * brightness, 0.0, 1.0)
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = np.clip((x - mean) * contrast + mean, 0.0, 1.0)
    gray = x.mean(axis=2, keepdims=True)
    x = np.clip(gray + (x - gray) * saturation, 0.0, 1.0)
    x = np.power(np.clip(x, 0.0, 1.0), gamma)
    out = Image.fromarray(np.rint(x * 255.0).clip(0, 255).astype(np.uint8))
    return out, {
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
    camera_perturbed_image: Image.Image,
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
        return AxisPair(
            axis="camera",
            clean_image=clean_image,
            perturbed_image=camera_perturbed_image,
            prompt_clean=canonical_prompt,
            prompt_perturbed=canonical_prompt,
        )
    if axis == "sensor":
        if sensor_fn is None:
            from aefd.data.sensor_v3 import augment_sensor

            sensor_fn = augment_sensor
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
        if rewrites:
            chosen = str(rewrites[int(text_rng.integers(len(rewrites)))])
        else:
            chosen = canonical_prompt
        return AxisPair(
            axis="language",
            clean_image=clean_image,
            perturbed_image=clean_image,
            prompt_clean=canonical_prompt,
            prompt_perturbed=chosen,
        )
    raise ValueError(f"unknown pair axis {axis!r}; expected one of {AXES}")


class AxisStatsTracker:
    """Accumulate per-axis counts and E weight/alpha moments for ``metrics.jsonl``.

    Keeps pure NumPy/Python sums so training can call ``update`` on detached CPU
    arrays once per log step or microbatch without adding GPU synchronizations.
    """

    def __init__(self, axes: Sequence[str] = AXES) -> None:
        self.axes = tuple(axes)
        self.reset()

    def reset(self) -> None:
        self._count = {a: 0 for a in self.axes}
        self._active = {a: 0 for a in self.axes}
        self._w_sum = {a: 0.0 for a in self.axes}
        self._w_sq = {a: 0.0 for a in self.axes}
        self._alpha_sum = {a: 0.0 for a in self.axes}
        self._alpha_sq = {a: 0.0 for a in self.axes}
        self._gap_sum = {a: 0.0 for a in self.axes}
        self._agree_sum = {a: 0.0 for a in self.axes}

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
        for i, axis in enumerate(pair_axes):
            if axis not in self._count:
                raise ValueError(f"unknown axis {axis!r}")
            self._count[axis] += 1
            self._gap_sum[axis] += float(g[i])
            if act[i]:
                self._active[axis] += 1
                self._w_sum[axis] += float(w[i])
                self._w_sq[axis] += float(w[i]) ** 2
                self._alpha_sum[axis] += float(a[i])
                self._alpha_sq[axis] += float(a[i]) ** 2
                if agr is not None:
                    self._agree_sum[axis] += float(agr[i])

    @staticmethod
    def _mean_std(total: float, total_sq: float, count: int) -> tuple[float | None, float | None]:
        if count <= 0:
            return None, None
        mean = total / count
        var = max(0.0, total_sq / count - mean * mean)
        return mean, math.sqrt(var)

    def summarize(self) -> dict[str, Any]:
        """Return flat metrics suitable for merging into a ``metrics.jsonl`` record."""
        out: dict[str, Any] = {}
        for axis in self.axes:
            cnt = self._count[axis]
            act = self._active[axis]
            w_mean, w_std = self._mean_std(self._w_sum[axis], self._w_sq[axis], act)
            a_mean, a_std = self._mean_std(self._alpha_sum[axis], self._alpha_sq[axis], act)
            prefix = f"axis_{axis}"
            out[f"{prefix}_count"] = cnt
            out[f"{prefix}_active"] = act
            out[f"{prefix}_gap_mean"] = (self._gap_sum[axis] / cnt) if cnt > 0 else None
            out[f"{prefix}_sd_weight_mean"] = w_mean
            out[f"{prefix}_sd_weight_std"] = w_std
            out[f"{prefix}_sd_alpha_mean"] = a_mean
            out[f"{prefix}_sd_alpha_std"] = a_std
            out[f"{prefix}_sd_direction_agree_rate"] = (self._agree_sum[axis] / act) if act > 0 else None
        return out
