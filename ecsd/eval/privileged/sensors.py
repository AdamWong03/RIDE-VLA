"""Apply only the benchmark sensor transform, with no shared environment RNG consumption."""

from __future__ import annotations

import functools
from types import SimpleNamespace

import numpy as np

from ecsd.eval.privileged.setup import digest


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


def _glass(rgb, severity):
    from skimage.filters import gaussian

    # Indexed by LIBERO-Plus severity 1..10. Regression-checked against the live wrapper.
    sigma = (0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5, 1.8, 2.2, 2.5)[severity - 1]
    border = (severity + 1) // 2
    passes = 3 if severity <= 3 else (2 if severity <= 8 else 1)
    pixels = (gaussian(rgb / 255.0, sigma=sigma, channel_axis=-1) * 255).astype(np.uint8)
    h, w = rgb.shape[:2]
    shifts = np.random.randint(-border, border, size=(passes, h - 2 * border, w - 2 * border, 2))
    _glass_loop()(pixels, shifts, border)
    return (np.clip(gaussian(pixels / 255.0, sigma=sigma, channel_axis=-1), 0.0, 1.0) * 255).astype(np.uint8)


def reference(rgb: np.ndarray, noise: int) -> np.ndarray:
    """Call LIBERO-Plus's own postprocessing on a copy. No step of a real environment."""
    from libero.libero.envs.env_wrapper import ControlEnv

    fake = SimpleNamespace(noise=noise, env=SimpleNamespace(step=lambda _action: ({"agentview_image": rgb.copy()},)))
    return ControlEnv.step(fake, None)[0]["agentview_image"]


def sensor(rgb: np.ndarray, noise: int, seed: int) -> np.ndarray:
    if not 1 <= noise <= 50 or rgb.dtype != np.uint8:
        raise ValueError((noise, rgb.dtype))
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        if noise > 40:
            return _glass(rgb, noise - 40)
        return reference(rgb, noise)
    finally:
        np.random.set_state(state)


def validate() -> None:
    from libero.libero.envs import env_wrapper

    from ecsd.eval.privileged.manifest import SEED, seed_for

    print("benchmark", env_wrapper.__file__)
    rng = np.random.default_rng(SEED)
    for noise in range(1, 51):
        raw = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        seed = seed_for(SEED, str(noise), "sensor")
        np.random.seed(seed)
        original = reference(raw, noise)
        mark = np.random.get_state()
        expected = np.random.random(5)
        np.random.set_state(mark)
        recovered = sensor(raw, noise, seed)
        if not np.array_equal(original, recovered) or not np.array_equal(expected, np.random.random(5)):
            raise ValueError((noise, np.abs(original.astype(int) - recovered).max()))
        print("pixel-identical, random stream isolated", noise, digest(original)[:16], flush=True)


if __name__ == "__main__":
    validate()
