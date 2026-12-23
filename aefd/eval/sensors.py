"""Fast image transforms shared by official and diagnostic rollouts."""

from __future__ import annotations

import functools

import numpy as np


def _glass_shifts(severity, height, width):
    border = (severity + 1) // 2
    passes = 3 if severity <= 3 else (2 if severity <= 8 else 1)
    shape = (passes, height - 2 * border, width - 2 * border, 2)
    return np.random.randint(-border, border, size=shape), border


def advance_noise(noise, resolution):
    """Consume LIBERO-plus's post-physics draws for one discarded image."""
    if 1 <= noise <= 10:
        np.random.uniform(-45, 45)  # motion angle
    # Gaussian and zoom blur draw nothing.
    elif 31 <= noise <= 40:
        # Fog's 256-square diamond-square map draws once per cell except the origin.
        np.random.random_sample(256**2 - 1)
    elif 41 <= noise <= 50:
        _glass_shifts(noise - 40, resolution, resolution)


@functools.cache
def _glass_loop():
    from numba import njit

    @njit(cache=True)
    def propagate(image, shifts, border):
        # The two NumPy RHS values in the reference tuple assignment are views.
        # The second reads the already-overwritten pixel. Preserve that aliasing exactly.
        height, width = image.shape[:2]
        for pass_id in range(shifts.shape[0]):
            for y in range(height - border, border, -1):
                for x in range(width - border, border, -1):
                    k = shifts[pass_id, height - border - y, width - border - x]
                    for channel in range(3):
                        image[y, x, channel] = image[y + k[1], x + k[0], channel]

    return propagate


def glass_blur(image, severity=1):
    """Match LIBERO-plus glass blur pixels and advance its global NumPy stream."""
    from skimage.filters import gaussian

    rgb = np.asarray(image)
    # Indexed by LIBERO-Plus severity 1..10. Regression-checked against the live wrapper.
    sigma = (0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5, 1.8, 2.2, 2.5)[severity - 1]
    pixels = (gaussian(rgb / 255.0, sigma=sigma, channel_axis=-1) * 255).astype(np.uint8)
    shifts, border = _glass_shifts(severity, *rgb.shape[:2])
    _glass_loop()(pixels, shifts, border)
    return (np.clip(gaussian(pixels / 255.0, sigma=sigma, channel_axis=-1), 0.0, 1.0) * 255).astype(np.uint8)
