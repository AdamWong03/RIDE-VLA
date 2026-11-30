"""CPU tests for offline perturbation rendering and cache generation."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from ecsd.data.cache import write_episode
from ecsd.data.pairs import PairedPerturbationSampler
from ecsd.data.pairset import PairedDataset
from ecsd.data.render import DEFAULT_CONFIG, ScenePerturbation, sample_perturbation
from ecsd.data.render_cache import ALL_SHARES, draw_perturbations, render_episode
from ecsd.data.space import DatasetSpace

STATS = {
    "franka": {
        "state": {"q01": [-0.88, -0.87, -0.94, -0.15, -0.20, -0.27, 0.0, -0.04],
                  "q99": [0.94, 0.91, 0.94, 0.20, 0.26, 0.37, 0.04, -0.039]},
        "action": {"q01": [-0.88, -0.88, -0.94, -0.15, -0.21, -0.27, 0.0],
                   "q99": [0.94, 0.91, 0.94, 0.20, 0.26, 0.37, 1.0]},
    }
}
SPACE = DatasetSpace.from_statistics(STATS)


def test_render_perturbation_has_random_signs_and_keeps_wrist_fixed_by_default():
    before = deepcopy(DEFAULT_CONFIG)
    rng = np.random.default_rng(0)

    cams = [sample_perturbation(rng, category="camera") for _ in range(200)]
    translations = np.array([c.parameters["translation"] for c in cams])
    rotations = np.array([c.parameters["rotation"] for c in cams])
    for axis in range(3):
        assert (translations[:, axis] < 0).any()
        assert (translations[:, axis] > 0).any()
        assert (rotations[:, axis] < 0).any()
        assert (rotations[:, axis] > 0).any()
    assert all(c.parameters["jitter_wrist"] is False for c in cams)

    # Custom overrides do not mutate DEFAULT_CONFIG and wrist remains fixed
    custom = sample_perturbation(rng, {"camera": {"translation": {"mild": [0.02, 0.03]}}}, category="camera")
    assert custom.parameters["jitter_wrist"] is False
    assert before == DEFAULT_CONFIG

    lights = [sample_perturbation(rng, category="lighting") for _ in range(200)]
    shifts = np.array([light.parameters["shift"] for light in lights])
    intensities = np.array([light.parameters["intensity"] for light in lights])
    for axis in range(3):
        assert (shifts[:, axis] < 0).any()
        assert (shifts[:, axis] > 0).any()
    assert (intensities < 1.0).any()
    assert (intensities > 1.0).any()

    bgs = [sample_perturbation(rng, category="background") for _ in range(200)]
    hues = np.array([b.parameters["hue_delta"] for b in bgs])
    flattens = [b.parameters["flatten_texture"] for b in bgs]
    assert (hues < 0).any()
    assert (hues > 0).any()
    assert any(flattens)
    assert not all(flattens)


class FakeRenderer:
    """Minimal renderer stub that mimics MuJoCo scene shifts without EGL."""

    def __init__(self, *, with_camera_pose: bool = True) -> None:
        self.camera_keys = ("agentview", "robot0_eye_in_hand")
        self.camera_ids = {"agentview": 0, "robot0_eye_in_hand": 1}
        self.applied: ScenePerturbation | None = None
        self.apply_count = 0
        if with_camera_pose:
            self.model = SimpleNamespace(
                cam_pos=np.array([[0.66, 0.0, 1.61], [0.1, 0.0, 1.0]], dtype=np.float64),
                cam_quat=np.array([[0.638, 0.305, 0.305, 0.638], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
            )
            self.env = SimpleNamespace(env=SimpleNamespace(table_offset=np.array([0.0, 0.0, 0.9])))
        else:
            self.model = None
            self.env = None

    def apply(self, perturbation: ScenePerturbation) -> ScenePerturbation:
        assert self.applied is None
        self.applied = perturbation
        self.apply_count += 1
        return perturbation

    def restore(self) -> None:
        self.applied = None

    def render(self, state: np.ndarray) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(round(float(state[0]) * 1000) + 7)
        agent = rng.integers(30, 220, size=(32, 32, 3), dtype=np.uint8)
        wrist = rng.integers(30, 220, size=(32, 32, 3), dtype=np.uint8)
        if self.applied is not None:
            offset = {"camera": 15, "lighting": -20, "background": 25}[self.applied.category]
            agent = np.clip(agent.astype(np.int16) + offset, 0, 255).astype(np.uint8)
            if self.applied.category != "camera" or self.applied.parameters.get("jitter_wrist", False):
                wrist = np.clip(wrist.astype(np.int16) + offset, 0, 255).astype(np.uint8)
        return {"agentview_image": agent, "robot0_eye_in_hand_image": wrist}


def test_render_cache_builds_all_six_categories_offline_and_loads_in_pairset(tmp_path):
    renderer = FakeRenderer(with_camera_pose=True)
    sampler = PairedPerturbationSampler({"category_probs": ALL_SHARES}, seed=11)
    n_frames = 5
    states = np.arange(n_frames, dtype=np.float64)[:, None] * np.ones((1, 4))
    proprio = np.zeros((n_frames, 8), dtype=np.float64)
    actions = np.zeros((n_frames, 7), dtype=np.float64)

    episode = render_episode(
        renderer=renderer,
        sampler=sampler,
        suite="libero_goal_no_noops_1.0.0_lerobot",
        task="put the cream cheese in the bowl",
        seed=0,
        states=states,
        proprio=proprio,
        actions=actions,
        variants=60,
    )

    cats = [v["perturbation"]["category"] for v in episode.perturbed_variants]
    assert set(cats) == {"camera", "lighting", "background", "sensor", "appearance", "combined"}

    # Pure sensor & appearance never called renderer.apply()
    render_variants = sum(1 for c in cats if c in {"camera", "lighting", "background", "combined"})
    assert renderer.apply_count == render_variants * n_frames

    # Sensor variants perturb agentview only and leave wrist camera identical to clean
    for v in episode.perturbed_variants:
        cat = v["perturbation"]["category"]
        if cat == "sensor":
            assert not np.array_equal(v["images"]["agentview_image"], episode.images["agentview_image"])
            np.testing.assert_array_equal(
                v["images"]["robot0_eye_in_hand_image"], episode.images["robot0_eye_in_hand_image"]
            )
        elif cat == "camera":
            assert v["perturbation"]["parameters"]["jitter_wrist"] is False
            assert v["perturbation"]["parameters"]["family"] in {"distance", "orbit", "rotation"}
            np.testing.assert_array_equal(
                v["images"]["robot0_eye_in_hand_image"], episode.images["robot0_eye_in_hand_image"]
            )
        elif cat == "combined":
            assert len(v["perturbation"]["applied"]) == 2
            assert not np.array_equal(v["images"]["agentview_image"], episode.images["agentview_image"])

    # Every variant actually changed pixels and sampler reports effective_rate == 1.0
    assert sampler.stats(renderer=True)["effective_rate"] == pytest.approx(1.0)

    # Round-trip through write_episode -> PairedDataset with zero online augmentation
    write_episode(tmp_path, episode, 0, quality=0)
    ds = PairedDataset(tmp_path, space=SPACE, horizon=3, seed=0, image_size=16)
    assert len(ds) == n_frames
    seen = {ds[i % n_frames]["meta"]["category"] for i in range(120)}
    assert {"camera", "sensor", "appearance", "lighting", "background"} <= seen


def test_draw_perturbations_falls_back_cleanly_without_camera_pose():
    renderer = FakeRenderer(with_camera_pose=False)
    sampler = PairedPerturbationSampler({"category_probs": {"camera": 1.0}}, seed=3)
    examples = draw_perturbations(sampler, 10, "open the drawer", renderer=renderer)
    assert all(ex.render is not None and ex.render.parameters["jitter_wrist"] is False for ex in examples)


def test_render_cache_reads_workspace_offset_for_floor_and_living_room_arenas():
    """libero_object (FloorArena) and libero_10 have table_offset=None and expose workspace_offset."""
    renderer = FakeRenderer(with_camera_pose=True)
    # Simulate libero_object: cam_z=0.65, workspace_offset[2]=-0.035, NO table_offset attribute
    renderer.model.cam_pos[0] = np.array([0.897, 0.0, 0.65], dtype=np.float64)
    renderer.model.cam_quat[0] = np.array([0.618, 0.343, 0.343, 0.618], dtype=np.float64)
    renderer.env = SimpleNamespace(env=SimpleNamespace(workspace_offset=np.array([0.0, 0.0, -0.035])))

    sampler = PairedPerturbationSampler({"category_probs": {"camera": 1.0}}, seed=5)
    examples = draw_perturbations(sampler, 60, "pick up the bbq sauce and place it in the basket",
                                  renderer=renderer)
    families = {ex.render.parameters["family"] for ex in examples}
    assert families == {"distance", "orbit", "rotation"}
    for ex in examples:
        if ex.render.parameters["family"] == "orbit":
            moved_z = 0.65 + ex.render.parameters["translation"][2]
            assert moved_z - (-0.035) >= 0.15 - 1e-6
