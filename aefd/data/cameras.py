"""External-camera pose sampling for LIBERO training pairs.

Historical arms use local offsets and the narrower ranges in CameraRanges.
The v3 arms use LIBERO-Plus parameter pools and absolute world-frame poses.
The wrist stays fixed on the hand. These NumPy helpers also support offline
manifest validation without starting the simulator.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from aefd.data.render import ScenePerturbation, quat_mul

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


# --------------------------------------------------------------------------- paired-camera v3
# The Cross-View / LIBERO-plus camera families and parameter pools.  These are kept
# separate from the mild synthetic ``CameraRanges`` above: v3 deliberately trains on the
# exact LIBERO-plus C1/C2/C3 distribution that the benchmark evaluates.

PLUS_CLASSES = ("C1", "C2", "C3")
PLUS_CATEGORY_PROBS = {"C1": 0.196, "C2": 0.620, "C3": 0.184}
PLUS_SCALE_PIVOT = np.array([0.0, 0.0, 0.8], dtype=np.float64)
C2_HORIZON_POOL = list(range(1, 76)) + list(range(285, 360))
C2_VERTICAL_POOL = [0, 15]
C3_ROT_POOL = [2, 4, 6, 8, 10, 350, 352, 354, 356, 358]
C1_SCALE_RANGE = (115, 200)


def sample_camera_v3(rng: np.random.Generator, category: str | None = None) -> dict[str, Any]:
    """Sample one LIBERO-plus C1/C2/C3 camera plan.

    Mirrors the public Cross-View sampler's integer convention and draw order:
    ``category = rng.choice(["C1", "C2", "C3"], p=...)`` on first draw; C1 draws
    ``rng.integers(115, 201)``; C2 draws horizon then vertical; C3 draws
    ``end_rot`` then ``end_vert``.  Passing ``category`` forces a redraw in the
    same class without consuming the category draw.
    """
    if category is None:
        cats = list(PLUS_CATEGORY_PROBS)
        category = str(rng.choice(cats, p=[PLUS_CATEGORY_PROBS[name] for name in cats]))
    if category not in PLUS_CLASSES:
        raise ValueError(f"unknown camera class {category!r}; expected one of {PLUS_CLASSES}")
    if category == "C1":
        return {
            "category": "C1",
            "horizon": 0,
            "vertical": 0,
            "scale": int(rng.integers(C1_SCALE_RANGE[0], C1_SCALE_RANGE[1] + 1)),
            "end_rot": 0,
            "end_vert": 0,
        }
    if category == "C2":
        return {
            "category": "C2",
            "horizon": int(rng.choice(C2_HORIZON_POOL)),
            "vertical": int(rng.choice(C2_VERTICAL_POOL)),
            "scale": 100,
            "end_rot": 0,
            "end_vert": 0,
        }
    return {
        "category": "C3",
        "horizon": 0,
        "vertical": 0,
        "scale": 100,
        "end_rot": int(rng.choice(C3_ROT_POOL)),
        "end_vert": int(rng.choice(C3_ROT_POOL)),
    }


def v3_plan_seed(seed: int, task_index: int, demo_id: int) -> int:
    """Stable nonnegative 63-bit plan seed derived from the sampling entropy."""
    state = np.random.SeedSequence([int(seed), int(task_index), int(demo_id)]).generate_state(
        1, dtype=np.uint64)
    return int(int(state[0]) & ((1 << 63) - 1))


def redraw_camera_v3(seed: int, task_index: int, demo_id: int, class_name: str,
                      attempt: int) -> dict[str, int]:
    """Repeat a rejected draw within its original camera class."""
    if attempt < 1:
        raise ValueError("redraw attempt must be positive")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(task_index), int(demo_id), int(attempt)]))
    sampled = sample_camera_v3(rng, category=class_name)
    sampled.pop("category")
    return sampled


def _rotate_world_z(pos: np.ndarray, quat: np.ndarray, degrees: float):
    """Left-multiply a world-Z rotation on both the position and WXYZ quaternion."""
    angle = np.deg2rad(float(degrees))
    rotation = rodrigues(np.array([0.0, 0.0, 1.0]), angle)
    half = angle / 2.0
    delta = np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)
    return rotation @ pos, quat_mul(delta, quat)


def _rotate_world_y_pivot(pos: np.ndarray, quat: np.ndarray, degrees: float):
    """Left-multiply a world-Y rotation through ``PLUS_SCALE_PIVOT``.

    This follows LIBERO-plus' ``rotate_around_y``: a positive ``degrees`` rotates
    by ``Rotation.from_rotvec(radians(-degrees) * [0, 1, 0])``.  The quaternion
    uses the same world rotation and WXYZ order.
    """
    angle = -np.deg2rad(float(degrees))
    rotation = rodrigues(np.array([0.0, 1.0, 0.0]), angle)
    half = angle / 2.0
    delta = np.array([np.cos(half), 0.0, np.sin(half), 0.0], dtype=np.float64)
    moved = PLUS_SCALE_PIVOT + rotation @ (pos - PLUS_SCALE_PIVOT)
    return moved, quat_mul(delta, quat)


def compute_camera_v3(
    nominal_pos: np.ndarray,
    nominal_quat: np.ndarray,
    *,
    horizon: int = 0,
    vertical: int = 0,
    scale: int = 100,
    end_rot: int = 0,
    end_vert: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the Cross-View/LIBERO-plus camera transform to one absolute nominal pose.

    Order is fixed by the public builder: vertical Y-pivot rotation (if any), then
    Z rotation (if any), then radial scaling about the pivot (if any), then
    orientation-only Z and Y rotations for C3.  Quaternions are WXYZ.  No
    intermediate rounding is applied.
    """
    pos = np.asarray(nominal_pos, dtype=np.float64).copy()
    quat = np.asarray(nominal_quat, dtype=np.float64).copy()
    if pos.shape != (3,) or quat.shape != (4,):
        raise ValueError(f"camera pose needs [3] position and [4] quaternion, got {pos.shape} / {quat.shape}")
    if vertical != 0:
        pos, quat = _rotate_world_y_pivot(pos, quat, float(vertical))
    if horizon != 0:
        pos, quat = _rotate_world_z(pos, quat, float(horizon))
    factor = float(scale) / 100.0
    if factor != 1.0:
        pos = PLUS_SCALE_PIVOT + (pos - PLUS_SCALE_PIVOT) * factor
    if end_rot != 0:
        # Position is untouched; apply the same world-Z rotation to the orientation only.
        quat = _rotate_world_z(np.zeros(3), quat, float(end_rot))[1]
    if end_vert != 0:
        # Position is untouched; apply the same world-Y rotation about the pivot.
        quat = _rotate_world_y_pivot(PLUS_SCALE_PIVOT, quat, float(end_vert))[1]
    quat = quat / max(float(np.linalg.norm(quat)), 1e-12)
    return pos, quat


def camera_pose_v3(nominal_pos: np.ndarray, nominal_quat: np.ndarray,
                   params: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """``compute_camera_v3`` from a plan parameter mapping (category key ignored)."""
    return compute_camera_v3(
        nominal_pos, nominal_quat,
        horizon=int(params.get("horizon", 0)),
        vertical=int(params.get("vertical", 0)),
        scale=int(params.get("scale", 100)),
        end_rot=int(params.get("end_rot", 0)),
        end_vert=int(params.get("end_vert", 0)),
    )
