"""Mild, per-view sensor augmentation for the v3 training loader.

Operate on the decoded agent camera in its native orientation. Each worker
processes only selected frames, before pinning the uint8 batch for the GPU.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from aefd.data.pairs import apply_sensor_ops

# Uniform choice conditional on augmentation. Keep the actual ranges in the
# checkpoint and launcher preview so a run describes the distribution it used.
_PARAMETERS = {
    "gaussian_noise": {"sigma_01": (0.005, 0.02)},
    "gaussian_blur": {"sigma_px": (0.5, 3.0)},
    "jpeg": {"quality": (75, 95)},
    "motion_blur": {"length_px": (3, 5, 7), "angle_deg": (-45, 45)},
    "zoom_blur": {"max_scale": (1.02, 1.08), "samples": 4},
    "fog": {"opacity": (0.1, 0.3), "grid": (4, 8, 16)},
    "glass_blur": {"sigma_px": (0.5, 1.0), "radius_px": (1, 2)},
}
SENSOR_OPS = tuple(_PARAMETERS)


def sensor_config(probability: float) -> dict:
    return {"probability": probability, "independent_views": True, "selection": "uniform_one",
            "before_color_jitter": True, "operators": _PARAMETERS}


def _motion(image, rng, length_px, angle_deg):
    # Integrate a short, centred line exposure with replicated border pixels.
    length = int(rng.choice(length_px))
    angle = np.deg2rad(rng.uniform(*angle_deg))
    radius = length // 2
    w, h = image.size
    pixels = np.pad(np.asarray(image), ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    total = np.zeros((h, w, 3), dtype=np.uint16)
    for step in range(-radius, radius + 1):
        y = radius + round(step * np.sin(angle))
        x = radius + round(step * np.cos(angle))
        total += pixels[y:y + h, x:x + w]
    return Image.fromarray(((total + radius) // length).astype(np.uint8))


def _zoom(image, rng, max_scale, samples):
    # Average the original frame with several centred exposures, never
    # substitute a single zoomed/cropped frame for the camera observation.
    w, h = image.size
    total = np.array(image, dtype=np.uint16)
    for scale in np.linspace(1, rng.uniform(*max_scale), samples)[1:]:
        dx, dy = 0.5 * w * (1 - 1 / scale), 0.5 * h * (1 - 1 / scale)
        total += np.asarray(image.resize(image.size, Image.Resampling.BILINEAR, box=(dx, dy, w - dx, h - dy)))
    return Image.fromarray(((total + samples // 2) // samples).astype(np.uint8))


def _fog(image, rng, opacity, grid):
    # Smooth haze with coarse-to-fine variations in local airlight.
    field = np.zeros((image.height, image.width), dtype=np.float32)
    for level, size in enumerate(grid):
        noise = Image.fromarray(rng.random((size, size), dtype=np.float32))
        field += np.asarray(noise.resize(image.size, Image.Resampling.BILINEAR)) * (0.5 ** level)
    field *= rng.uniform(*opacity) / sum(0.5 ** level for level in range(len(grid)))
    return Image.composite(Image.new("RGB", image.size, "white"), image,
                           Image.fromarray(np.rint(255 * field).astype(np.uint8)))


def _glass(image, rng, sigma_px, radius_px):
    blur = ImageFilter.GaussianBlur(rng.uniform(*sigma_px))
    radius = int(rng.choice(radius_px))
    h, w = image.height, image.width
    dy, dx = rng.integers(-radius, radius + 1, size=(2, h, w), dtype=np.int32)
    y = (np.arange(h)[:, None] + dy).clip(0, h - 1)
    x = (np.arange(w)[None, :] + dx).clip(0, w - 1)
    return Image.fromarray(np.asarray(image.filter(blur))[y, x]).filter(blur)


def augment_sensor(image: Image.Image, rng: np.random.Generator, probability: float) -> tuple[Image.Image, str]:
    """Draw zero or one operation; never modify the cache or use a global RNG."""
    if probability == 0.0 or rng.random() >= probability:
        return image, "none"
    op = SENSOR_OPS[int(rng.integers(len(SENSOR_OPS)))]
    params = _PARAMETERS[op]
    if op == "gaussian_noise":
        noise = rng.standard_normal((image.height, image.width, 3), dtype=np.float32)
        noise *= rng.uniform(*params["sigma_01"]) * 255
        noise += np.asarray(image)
        result = Image.fromarray(np.rint(noise.clip(0, 255)).astype(np.uint8))
    elif op == "gaussian_blur":
        result = image.filter(ImageFilter.GaussianBlur(rng.uniform(*params["sigma_px"])))
    elif op == "jpeg":
        low, high = params["quality"]
        result = apply_sensor_ops([image], {op: int(rng.integers(low, high + 1))}, rng)[0]
    elif op == "motion_blur":
        result = _motion(image, rng, **params)
    elif op == "zoom_blur":
        result = _zoom(image, rng, **params)
    elif op == "fog":
        result = _fog(image, rng, **params)
    else:
        result = _glass(image, rng, **params)
    return result, op
