"""Sample agent-view camera moves in the three families LIBERO-plus evaluates on.

``scene_renderer.sample_perturbation`` moves the camera by 1-6 cm, which is far milder than
the benchmark. This module draws distance / orbit / in-place rotation moves, expressed as the
``translation`` + local ``rotation`` that ``LiberoSceneRenderer.apply`` already understands,
so the renderer itself does not change.

The ranges below are deliberately narrower than the benchmark's (distance up to 2.0x, orbit
up to 75 degrees, rotation up to 10 degrees): the part of the test distribution beyond them
is what measures extrapolation.

Only the scene camera moves. A wrist camera is rigidly mounted on the hand, so moving it
would describe a different robot; ``jitter_wrist`` is always ``False`` here.

Pure numpy: no simulator is needed to test it.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ecsd.data.render import ScenePerturbation

FAMILIES = ("distance", "orbit", "rotation")


@dataclass(frozen=True)
class CameraRanges:
    distance_scale: tuple[float, float] = (1.05, 1.50)
    orbit_degrees: tuple[float, float] = (15.0, 45.0)
    rotation_degrees: tuple[float, float] = (2.0, 6.0)
    #: An orbit that ends below this height above the look-at point sees under the table.
    min_height: float = 0.15

    @classmethod
    def from_config(cls, config: Mapping | None) -> CameraRanges:
        if not config:
            return cls()
        known = {key: tuple(value) if isinstance(value, list | tuple) else value
                 for key, value in dict(config).items()
                 if key in cls.__dataclass_fields__}
        return cls(**known)


def quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    """MuJoCo ``(w, x, y, z)`` quaternion -> rotation matrix."""
    w, x, y, z = np.asarray(quat, dtype=np.float64) / max(np.linalg.norm(quat), 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew


def look_at_point(position: np.ndarray, rotation: np.ndarray, target_z: float) -> np.ndarray:
    """Where the optical axis meets the plane ``z = target_z`` (MuJoCo cameras look along -Z)."""
    forward = -rotation[:, 2]
    if forward[2] >= -1e-6:
        raise ValueError("camera does not look down at the workspace")
    if float(target_z) >= float(position[2]):
        raise ValueError(
            f"target_z ({target_z:.3f}) is at or above camera z ({position[2]:.3f}); "
            "pass the scene's workspace_offset[2], not a hardcoded tabletop height"
        )
    return position + forward * ((target_z - position[2]) / forward[2])


def orbit(rng, position, rotation, target, ranges: CameraRanges):
    radial = position - target
    helper = np.array([0.0, 0.0, 1.0]) if abs(radial[2]) < 0.9 * np.linalg.norm(radial) \
        else np.array([1.0, 0.0, 0.0])
    first = np.cross(radial, helper)
    first /= np.linalg.norm(first)
    second = np.cross(radial, first)
    second /= np.linalg.norm(second)
    low, high = np.deg2rad(ranges.orbit_degrees)
    for _ in range(32):
        angle = float(rng.uniform(low, high))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        axis = np.cos(phase) * first + np.sin(phase) * second
        world = rodrigues(axis, angle)
        moved = target + world @ radial
        if moved[2] - target[2] >= ranges.min_height:
            # R_new = R_world @ R, and the renderer post-multiplies, so the local rotation
            # is R.T @ R_world @ R: the same angle about the axis seen from the camera.
            return moved - position, rotation.T @ axis * angle, float(np.rad2deg(angle))
    raise ValueError("no orbit stays above min_height; the camera is too low for these ranges")


def sample_camera_perturbation(
    rng: np.random.Generator,
    position: np.ndarray,
    quaternion: np.ndarray,
    target_z: float,
    ranges: CameraRanges | None = None,
) -> ScenePerturbation:
    """One scene-camera move, as a ``ScenePerturbation`` of category ``camera``."""
    ranges = ranges or CameraRanges()
    position = np.asarray(position, dtype=np.float64)
    rotation = quat_to_matrix(quaternion)
    target = look_at_point(position, rotation, float(target_z))
    family = FAMILIES[int(rng.integers(len(FAMILIES)))]
    if family == "distance":
        magnitude = float(rng.uniform(*ranges.distance_scale))
        translation = (magnitude - 1.0) * (position - target)
        local = np.zeros(3)
    elif family == "orbit":
        translation, local, magnitude = orbit(rng, position, rotation, target, ranges)
    else:
        low, high = np.deg2rad(ranges.rotation_degrees)
        signs = rng.choice([-1.0, 1.0], size=3)
        local = signs * rng.uniform(low, high, size=3)
        translation = np.zeros(3)
        magnitude = float(np.rad2deg(np.linalg.norm(local)))
    return ScenePerturbation(
        category="camera",
        severity=family,
        parameters={
            "translation": [float(v) for v in translation],
            "rotation": [float(v) for v in local],
            "jitter_wrist": False,
            "family": family,
            "magnitude": magnitude,
        },
    )
