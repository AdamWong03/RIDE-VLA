"""CPU tests for the LIBERO-plus-aligned agent-view camera moves across all LIBERO arenas."""

from __future__ import annotations

import numpy as np
import pytest

from aefd.data.cameras import (
    CameraRanges,
    look_at_point,
    orbit,
    quat_to_matrix,
    sample_camera_perturbation,
)

#: Measured agentview (cam_pos, cam_quat, workspace_offset[2]) for all four LIBERO arena classes.
ARENAS = {
    "tabletop": (
        np.array([0.6586131746834771, 0.0, 1.6103500240372424]),
        np.array([0.6380177212293417, 0.30484971880648903, 0.30484983801576876, 0.6380177212293417]),
        0.9,
    ),
    "floor": (
        np.array([0.8965773716836134, 0.0, 0.65]),
        np.array([0.6182166363517068, 0.3432307224633757, 0.3432314079167274, 0.6182176496305745]),
        -0.035,
    ),
    "living_room": (
        np.array([0.6065773716836134, 0.0, 0.96]),
        np.array([0.6182166363517068, 0.3432307224633757, 0.3432314079167274, 0.6182176496305745]),
        0.41,
    ),
    "study": (
        np.array([0.4586131746834771, 0.0, 1.6103500240372424]),
        np.array([0.6380177212293417, 0.30484971880648903, 0.30484983801576876, 0.6380177212293417]),
        0.867,
    ),
}


@pytest.mark.parametrize("arena", list(ARENAS))
def test_look_at_and_orbit_stay_above_min_height_for_every_libero_arena(arena: str):
    position, quat, target_z = ARENAS[arena]
    ranges = CameraRanges()
    rotation = quat_to_matrix(quat)
    target = look_at_point(position, rotation, target_z)
    assert target[2] == pytest.approx(target_z, abs=1e-9)
    # Ray intersection must be in front of the camera (along -Z in camera frame)
    forward = -rotation[:, 2]
    assert float(np.dot(target - position, forward)) > 0.5

    rng = np.random.default_rng(11)
    for _ in range(200):
        translation, local, angle = orbit(rng, position, rotation, target, ranges)
        moved = position + translation
        assert moved[2] - target_z >= ranges.min_height - 1e-9
        assert ranges.orbit_degrees[0] - 1e-6 <= angle <= ranges.orbit_degrees[1] + 1e-6
        assert np.linalg.norm(local) == pytest.approx(np.deg2rad(angle), rel=1e-6)


def test_look_at_point_rejects_target_z_above_camera():
    """Passing a hardcoded tabletop z=0.80 for libero_object (cam_z=0.65) must fail loudly."""
    position, quat, _ = ARENAS["floor"]
    rotation = quat_to_matrix(quat)
    with pytest.raises(ValueError, match="workspace_offset"):
        look_at_point(position, rotation, 0.80)


@pytest.mark.parametrize("arena", list(ARENAS))
def test_all_three_camera_families_work_and_keep_wrist_fixed(arena: str):
    position, quat, target_z = ARENAS[arena]
    ranges = CameraRanges()
    radial = position - look_at_point(position, quat_to_matrix(quat), target_z)
    rng = np.random.default_rng(7)

    seen: set[str] = set()
    for _ in range(120):
        pert = sample_camera_perturbation(rng, position, quat, target_z, ranges)
        family = pert.parameters["family"]
        seen.add(family)
        assert pert.parameters["jitter_wrist"] is False
        translation = np.asarray(pert.parameters["translation"], dtype=np.float64)
        if family == "distance":
            assert np.linalg.norm(translation) > 0.0
            assert np.allclose(np.cross(translation, radial), 0.0, atol=1e-9)
            assert float(np.dot(translation, radial)) > 0.0  # zooms outward, never through the workspace
        elif family == "rotation":
            assert np.allclose(translation, 0.0)
            assert float(pert.parameters["magnitude"]) > 0.0
        elif family == "orbit":
            moved = position + translation
            assert moved[2] - target_z >= ranges.min_height - 1e-9
    assert seen == {"distance", "orbit", "rotation"}
