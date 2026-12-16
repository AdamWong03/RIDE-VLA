"""Apply only the benchmark sensor transform, with no shared environment RNG consumption."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from aefd.eval.privileged.setup import digest
from aefd.eval.sensors import glass_blur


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
            return glass_blur(rgb, noise - 40)
        return reference(rgb, noise)
    finally:
        np.random.set_state(state)


def validate() -> None:
    from libero.libero.envs import env_wrapper

    from aefd.eval.privileged.manifest import SEED, seed_for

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
