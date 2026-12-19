"""The strict paired cache builder: fixture poses, joint plans and image-domain ops."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from aefd.data import paired_cache
from aefd.data.cache import read_episode, write_episode
from aefd.data.index import LeRobotEpisode
from aefd.data.paired_cache import (
    apply_frame_ops,
    choose_dev_demos,
    demo_seed,
    fixed_paraphrase,
    fixture_poses,
    sample_appearance,
    sample_joint_plan,
    scene_perturbations,
)

XML = """<mujoco model="base"><worldbody>
  <body name="table" pos="0 0 0.875"></body>
  <body name="wooden_cabinet_1_main" pos="0.02 -0.27 0.905" quat="0.2 0 0 0.98"></body>
  <body name="akita_bowl_1_main" pos="0.1 0.2 0.9"><freejoint/></body>
  <body name="flat_stove_1_main" pos="-0.4 -0.1 0.905"></body>
</worldbody></mujoco>"""


def test_fixture_poses_reads_only_fixed_root_bodies():
    poses = fixture_poses(XML)
    assert set(poses) == {"wooden_cabinet_1_main", "flat_stove_1_main"}
    np.testing.assert_allclose(poses["wooden_cabinet_1_main"]["pos"], [0.02, -0.27, 0.905])
    quat = np.asarray(poses["wooden_cabinet_1_main"]["quat"])
    assert np.isclose(np.linalg.norm(quat), 1.0)
    assert poses["flat_stove_1_main"]["quat"] == [1.0, 0.0, 0.0, 0.0]
    assert fixture_poses("<mujoco><worldbody><body name='table'/></worldbody></mujoco>") == {}


def test_demo_seed_and_split_are_deterministic_and_balanced():
    demos = [f"demo_{index}" for index in range(19)]
    assert choose_dev_demos(demos, suite="libero_goal", task="t", split_seed=0,
                            fraction=0.1) == choose_dev_demos(demos, suite="libero_goal", task="t",
                                                              split_seed=0, fraction=0.1)
    dev = choose_dev_demos(demos, suite="libero_goal", task="t", split_seed=0, fraction=0.1)
    assert len(dev) == 2
    assert dev < set(demos)
    assert choose_dev_demos(["demo_0"], suite="s", task="t", split_seed=0, fraction=0.1) == set()
    assert choose_dev_demos(demos, suite="s", task="t", split_seed=0, fraction=0.0) == set()
    assert demo_seed(1, "train", "s", "t", "demo_0") == demo_seed(1, "train", "s", "t", "demo_0")
    assert demo_seed(1, "train", "s", "t", "demo_0") != demo_seed(1, "dev", "s", "t", "demo_0")


def test_fixed_paraphrase_matches_the_dataset_choice(tmp_path):
    from aefd.data.pairset import PairedDataset
    from tests.test_pairset import HORIZON, SIZE, SPACE, TASK, build_cache

    build_cache(tmp_path, episodes=1)
    bank = {TASK: ["rewrite one", "rewrite two", "rewrite three"]}
    dataset = PairedDataset(tmp_path, space=SPACE, horizon=HORIZON, seed=17, image_size=SIZE,
                            paraphrases=bank, paraphrase_prob=0.0, fixed_pairing=True)
    sample = dataset[0]
    expected = fixed_paraphrase(TASK, bank[TASK], dataset.paths[0].name)
    assert sample["prompt_perturbed"] == expected
    assert fixed_paraphrase(TASK, None, "x.npz") == TASK


class FakeModel:
    def __init__(self):
        self.cam_pos = np.array([[0.0, 0.0, 1.2], [0.0, 0.0, 1.0]])
        self.cam_quat = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])


class FakeEnv:
    class _Env:
        workspace_offset = np.array([0.0, 0.0, 0.9])

    def __init__(self):
        self.env = self._Env()
        self.sim = SimpleNamespace(forward=lambda: None)


def fake_renderer():
    return SimpleNamespace(model=FakeModel(), camera_ids={"agentview": 0, "robot0_eye_in_hand": 1},
                           env=FakeEnv())


def test_joint_plan_activates_every_factor_and_round_trips_through_json():
    renderer = fake_renderer()
    plan = sample_joint_plan(np.random.default_rng(11), renderer, "pick up the red mug", seed=11)
    assert plan["category"] == "joint"
    assert plan["applied"] == ["camera", "lighting", "background", "appearance", "sensor"]
    assert plan["camera"]["parameters"]["jitter_wrist"] is False
    assert plan["appearance"]["color_protected"] is True
    assert "saturation" not in plan["appearance"]["ops"]
    assert len(plan["sensor"]["ops"]) == 1
    decoded = json.loads(json.dumps(plan))
    assert decoded == plan
    again = sample_joint_plan(np.random.default_rng(11), renderer, "pick up the red mug", seed=11)
    assert again == plan
    perturbations = scene_perturbations(plan)
    assert [p.category for p in perturbations] == ["camera", "lighting", "background"]
    assert perturbations[0].parameters == plan["camera"]["parameters"]


def test_image_ops_are_deterministic_per_frame_and_keep_the_wrist_untouched():
    rng = np.random.default_rng(0)
    images = {"agentview_image": rng.integers(0, 256, (8, 8, 3), dtype=np.uint8),
              "robot0_eye_in_hand_image": rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)}
    plan = {"seed": 5, "appearance": {"ops": {}},
            "sensor": {"ops": {"gaussian_noise": 0.02}}}
    first = apply_frame_ops(images, plan, 0)
    again = apply_frame_ops(images, plan, 0)
    other = apply_frame_ops(images, plan, 1)
    np.testing.assert_array_equal(first["agentview_image"], again["agentview_image"])
    assert not np.array_equal(first["agentview_image"], other["agentview_image"])
    np.testing.assert_array_equal(first["robot0_eye_in_hand_image"],
                                  images["robot0_eye_in_hand_image"])
    assert not np.array_equal(first["agentview_image"], images["agentview_image"])
    appearance = {"seed": 5, "appearance": {"ops": {"brightness": 1.2}}, "sensor": {"ops": {}}}
    bright = apply_frame_ops(images, appearance, 0)
    assert bright["agentview_image"].mean() > images["agentview_image"].mean()
    assert not np.array_equal(bright["robot0_eye_in_hand_image"],
                              images["robot0_eye_in_hand_image"])  # appearance hits both cameras
    painted = apply_frame_ops(images, appearance, 9)
    np.testing.assert_array_equal(painted["agentview_image"], bright["agentview_image"])


def test_colour_grounding_protects_saturation_ops():
    rng = np.random.default_rng(3)
    detail = sample_appearance(rng, "put the red block in the bowl", "moderate")
    assert detail["color_protected"] is True
    assert detail["effective_severity"] == "mild"
    assert "saturation" not in detail["ops"]
    detail = sample_appearance(np.random.default_rng(3), "put the block in the bowl", "moderate")
    assert detail["color_protected"] is False


def test_episode_states_survive_the_cache_round_trip(tmp_path):
    frames = 3
    episode = SimpleNamespace(
        suite="libero_goal_no_noops_1.0.0_lerobot", task="open the drawer",
        source="same_state_render", seed=4,
        proprio=np.zeros((frames, 8), dtype=np.float32),
        actions=np.zeros((frames, 7), dtype=np.float32),
        images={"agentview_image": np.zeros((frames, 4, 4, 3), dtype=np.uint8)},
        perturbed_variants=[{"images": {"agentview_image": np.ones((frames, 4, 4, 3), dtype=np.uint8)},
                             "perturbation": {"category": "joint", "seed": 4}}],
        states=np.arange(frames * 2, dtype=np.float64).reshape(frames, 2),
    )
    path = write_episode(tmp_path, episode, 7, quality=0)
    loaded = read_episode(path)
    assert loaded.states.shape == (frames, 2)
    np.testing.assert_array_equal(loaded.states, episode.states)
    assert loaded.variants[0]["perturbation"] == {"category": "joint", "seed": 4}


def test_full_trajectory_alignment_checks_gripper_and_isolated_wrong_commands():
    signed = np.zeros((100, 7))
    signed[::2, 6], signed[1::2, 6] = 1, -1
    reference = signed.copy()
    reference[:, 6] = (1 - signed[:, 6]) / 2
    assert paired_cache.action_alignment(signed, reference, 0.05) == {
        "action_max_abs6": 0, "action_max_abs_gripper": 0}
    for channel in (1, 6):
        broken = signed.copy()
        broken[1, channel] += 0.1
        with pytest.raises(paired_cache.InvalidPairError, match="action mismatch"):
            paired_cache.action_alignment(broken, reference, 0.05)
    with pytest.raises(paired_cache.InvalidPairError, match="frame counts"):
        paired_cache.action_alignment(signed, reference[:-1], 0.05)


@pytest.mark.parametrize("failure", [None, "apply", "render", "state"])
def test_render_uses_one_fixed_scene_and_restores_it_on_failure(tmp_path, failure):
    calls = []

    class Renderer:
        camera_keys = ("agentview",)
        active = False
        pixels = np.empty((8, 8, 3), dtype=np.uint8)

        def observation(self, state):
            index = int(state[0])
            calls.append((self.active, index))
            if self.active and failure == "render":
                raise RuntimeError("render")
            self.pixels.fill(index + 60 * self.active)
            return {"agentview_image": self.pixels, "robot0_eef_pos": [index, 0, self.active and failure == "state"],
                    "robot0_eef_quat": [0., 0., 0., 1.], "robot0_gripper_qpos": [0.03, -0.03]}

        def apply_scene(self, changes):
            assert [change.category for change in changes] == list(paired_cache.SCENE_FACTORS)
            calls.append("apply")
            self.active = True
            if failure == "apply":
                raise RuntimeError("apply")

        def restore(self):
            calls.append("restore")
            self.active = False

    renderer = Renderer()
    plan = sample_joint_plan(np.random.default_rng(5), fake_renderer(), "open the drawer", seed=5)
    states = np.arange(3)[:, None]
    args = {"out_root": tmp_path, "split": "dev", "short": "libero_goal", "renderer": renderer, "plan": plan,
            "states": states, "actions": np.zeros((3, 7)), "suite": "libero_goal",
            "task": "open the drawer", "seed": 5, "episode_index": 12, "store_states": True, "quality": 0}
    if failure:
        with pytest.raises(paired_cache.InvalidPairError if failure == "state" else RuntimeError, match=failure):
            paired_cache._render_and_write(**args)
        assert calls[-1] == "restore"
        assert not renderer.active
        assert not list(tmp_path.rglob("*.npz"))
        return
    path, changed = paired_cache._render_and_write(**args)
    assert changed
    assert not renderer.active
    assert calls == [(False, 0), (False, 1), (False, 2), "apply",
                     (True, 0), (True, 1), (True, 2), "restore"]
    result = read_episode(path)
    np.testing.assert_array_equal(result.states, states)
    np.testing.assert_array_equal(result.proprio[:, 0], states[:, 0])
    np.testing.assert_allclose(result.proprio[:, -2:], np.tile([0.03, -0.03], (3, 1)))
    for i in range(3):
        expected = apply_frame_ops({"agentview_image": np.full_like(renderer.pixels, i + 60)}, plan, i)
        assert np.all(result.images["agentview_image"].frames[i] == i)
        np.testing.assert_array_equal(result.variants[0]["images"]["agentview_image"].frames[i],
                                      expected["agentview_image"])


def test_resuming_reads_arrays_only_for_pending_tasks_on_this_rank(tmp_path, monkeypatch):
    tasks = ["done", "other rank", "also other rank", "pending"]
    episodes = [LeRobotEpisode(i, 10 - i, (task,)) for i, task in enumerate(tasks)]
    monkeypatch.setattr(paired_cache, "read_lerobot_episodes", lambda path: episodes)
    suite = paired_cache.suite_name("libero_goal")
    paired_cache.write_json_atomic(paired_cache._report_path(tmp_path, suite, "done"),
                                   {"suite": suite, "train_files": [], "dev_records": []})
    reads, builds = [], []

    def read_arrays(path, selected):
        reads.append([ep.episode_index for ep in selected])
        return {}, {}

    def build(**kwargs):
        builds.append(kwargs["task"])
        return {"episodes_kept": 0, "train_episodes": 0, "dev_episodes": 0, "frames": 0, "rejected": []}

    monkeypatch.setattr(paired_cache, "read_lerobot_episode_arrays", read_arrays)
    monkeypatch.setattr(paired_cache, "build_task_paired", build)
    argv = ["--data-root", str(tmp_path), "--out", str(tmp_path), "--suites", "libero_goal",
            "--world", "2", "--rank", "0"]
    assert paired_cache.main(argv) == 0
    assert paired_cache.main(argv) == 0
    assert reads == [[3]]
    assert builds == ["pending"]
    with pytest.raises(ValueError, match="settings changed"):
        paired_cache.main([*argv, "--split-seed", "1"])
    assert reads == [[3]]
