"""CPU tests for certified self-distillation (docs/CERTIFIED_SD.md).

No checkpoint, no simulator, no CUDA. The properties pinned here are the ones whose failure
would still produce a plausible-looking run:

* the stored frames are what the policy is fed at evaluation (180 degree rotation);
* the teacher's velocity replaces the label only on samples the rule trusts, and only on real
  action channels;
* the teacher never receives a gradient and is never averaged towards the student;
* a sample keeps its label when its teacher is not the teacher of this run;
* a camera move keeps looking at the workspace and leaves the wrist camera alone.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ride_vla.data.camera_families import (
    CameraRanges,
    look_at_point,
    quat_to_matrix,
    sample_camera_perturbation,
)
from ride_vla.data.dataset_space import DatasetSpace
from ride_vla.data.episode_cache import CertifiedStateSampler, EpisodeCache, read_episode, write_episode
from ride_vla.data.sim_adapter import (
    object_positions_in,
    offset_arm_joints,
    policy_gripper_to_sim,
    shift_objects,
    to_policy_frame,
)
from ride_vla.data.trajectory_retargeter import JointSlot
from ride_vla.data.teacher_rollout import Attempt, BucketPlanner, attempt_instance, failure_stage, rollout
from ride_vla.frameworks.pi05_intent import _UNSET, PI05Intent
from tools.summarize_teacher_probe import classify, summarize

STATS = {"franka": {
    "state": {"q01": [-0.9] * 7 + [-0.04], "q99": [0.9] * 7 + [-0.039]},
    "action": {"q01": [-1.0] * 6 + [0.0], "q99": [1.0] * 6 + [1.0]},
}}
CAMS = ("agentview_image", "robot0_eye_in_hand_image")


# ----------------------------------------------------------------- image pipeline
def test_policy_frame_is_rotated_180_degrees():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[0, 0] = (255, 10, 20)
    out = to_policy_frame(frame, size=4)
    assert tuple(out[3, 3]) == (255, 10, 20), "pixel must land opposite, channels untouched"
    assert tuple(out[0, 0]) == (0, 0, 0)


def test_policy_frame_is_resized():
    assert to_policy_frame(np.zeros((256, 256, 3), dtype=np.uint8), size=224).shape == (224, 224, 3)


def test_gripper_matches_the_evaluation_client():
    assert policy_gripper_to_sim(0.9) == -1.0   # open
    assert policy_gripper_to_sim(0.1) == 1.0    # close


# ---------------------------------------------------------------- state surgery
#: A two-joint arm and one free object: nq = 9, nv = 8, flat = [time, qpos*9, qvel*8].
SLOTS = [
    JointSlot("robot0_joint1", 0, "hinge", -3.0, 3.0, 1, 9),
    JointSlot("robot0_joint2", 1, "hinge", -3.0, 3.0, 1, 10),
    JointSlot("bowl_joint0", 2, "free", 0.0, 0.0, 7, 11),
]


def flat_state():
    return np.concatenate([[7.0], np.arange(1.0, 10.0), np.full(8, 5.0)])


def test_joint_offset_addresses_qpos_not_time():
    out = offset_arm_joints(flat_state(), SLOTS, np.random.default_rng(0), 0.2)
    base = flat_state()
    assert out[0] == 7.0, "index 0 of a flattened state is the simulation time"
    assert (out[1:3] != base[1:3]).all() and (np.abs(out[1:3] - base[1:3]) <= 0.2).all()
    assert (out[3:10] == base[3:10]).all(), "objects stay where they are"
    assert (out[10:12] == 0.0).all() and (out[12:] == 5.0).all(), "only the arm's own velocities are cleared"


def test_object_shift_moves_only_the_horizontal_position():
    out = shift_objects(flat_state(), SLOTS, np.random.default_rng(0), 0.1)
    base = flat_state()
    delta = out - base
    assert 0.05 <= np.linalg.norm(delta[3:5]) <= 0.1
    assert out[0] == base[0] and (delta[1:3] == 0).all() and (delta[5:10] == 0).all()
    assert (out[12:18] == 0.0).all(), "the object starts at rest"
    assert object_positions_in(out, SLOTS)[0].tolist() == out[3:6].tolist()


# ------------------------------------------------------------------------ rollout
class FakeAdapter:
    def __init__(self, succeed_after=None, outcomes=None):
        self.t = 0
        self.succeed_after = succeed_after
        self.outcomes = list(outcomes or [])
        self.commands = []

    def reset_to(self, state):
        self.t = 0
        self.target = self.outcomes.pop(0) if self.outcomes else self.succeed_after
        return {}

    def object_positions(self):
        return np.zeros((1, 3))

    def policy_input(self, obs):
        return [np.zeros((4, 4, 3), dtype=np.uint8)] * 2, np.arange(8, dtype=np.float64) + self.t

    def get_state(self):
        return np.array([float(self.t)])

    def step(self, command):
        self.commands.append(np.array(command))
        self.t += 1
        return {}, self.target is not None and self.t >= self.target

    def is_success(self):
        return self.target is not None and self.t >= self.target


class FakePolicy:
    def __init__(self):
        self.calls = []

    def act(self, images, state, instruction, noise_scale=1.0):
        self.calls.append(noise_scale)
        chunk = np.zeros((8, 7))
        chunk[:, 6] = 1.0     # stay open
        return chunk


def run(adapter, policy, **kwargs):
    return rollout(adapter, policy, state=np.zeros(3), suite="s", task="t", instruction="i", max_steps=20, **kwargs)


def test_rollout_queries_once_per_chunk_and_sends_osc_gripper():
    adapter, policy = FakeAdapter(succeed_after=10), FakePolicy()
    attempt = run(adapter, policy)
    assert len(policy.calls) == 2, "steps 0 and 8 only: open-loop chunks, as in evaluation"
    assert attempt.success and attempt.length == 10
    assert (attempt.actions[:, 6] == -1.0).all(), "open gripper is -1 in OSC"
    assert attempt.images[CAMS[0]].shape[0] == 10


def test_rollout_stops_at_the_step_budget_and_reports_a_stage():
    attempt = run(FakeAdapter(), FakePolicy())
    assert not attempt.success and attempt.length == 20 and attempt.stage == "never_closed"


def test_failure_stage():
    assert failure_stage(True, False, False) == "success"
    assert failure_stage(False, True, False) == "closed_no_motion"
    assert failure_stage(False, True, True) == "object_moved"


def instance(adapter, policy, **kwargs):
    return attempt_instance(adapter, policy, state=np.zeros(3), suite="s", task="t", instruction="i",
                            max_steps=12, repeats=3, taus=(1.0, 1.5), **kwargs)


def test_noise_scale_escalates_only_after_a_scale_wins_nothing():
    attempts = instance(FakeAdapter(outcomes=[None, None, None, 4, None, None]), FakePolicy())
    assert [a.certified["tau"] for a in attempts] == [1.0] * 3 + [1.5] * 3
    assert attempts[3].certified == {"tau": 1.5, "wins": 1, "repeats": 3}


def test_one_win_stops_escalation():
    attempts = instance(FakeAdapter(outcomes=[None, 4, None]), FakePolicy())
    assert len(attempts) == 3 and attempts[0].certified["wins"] == 1


def test_success_hook_runs_before_the_next_reset():
    # LIBERO's reset() rebuilds the model, so a variant rendered later would use another one.
    adapter = FakeAdapter(outcomes=[3, None, 3])
    resets_at_hook = []
    original = adapter.reset_to
    resets = []
    adapter.reset_to = lambda state: (resets.append(1), original(state))[1]
    instance(adapter, FakePolicy(), on_success=lambda item: resets_at_hook.append(len(resets)))
    assert resets_at_hook == [1, 3]


def test_exhaustive_mode_runs_every_scale():
    assert len(instance(FakeAdapter(succeed_after=4), FakePolicy(), exhaustive=True)) == 6


# ------------------------------------------------------------------------ planner
def test_planner_fills_buckets_evenly_and_respects_the_cap():
    planner = BucketPlanner([0, 1], [0.1, 0.2], quota=2, cap_factor=2.0)
    first = planner.next()
    planner.report(first, successes=1, attempts=3)
    assert planner.next() is not first, "the emptiest bucket goes first"
    for bucket in planner.buckets:
        bucket.attempts = bucket.attempt_cap
    assert planner.next() is None


def test_arm_and_layout_buckets_are_separate_axes():
    planner = BucketPlanner([0, 1], [0.1], quota=2, cap_factor=2.0, radii={0: [0.03, 0.06], 1: [0.03]})
    assert {(b.task_index, b.sigma, b.radius) for b in planner.buckets} == {
        (0, 0.1, 0.0), (1, 0.1, 0.0), (0, 0.0, 0.03), (0, 0.0, 0.06), (1, 0.0, 0.03)}


def test_probe_classes():
    assert (classify(3, 3), classify(1, 3), classify(0, 3)) == ("always", "sometimes", "never")
    records = [{"task_position": 0, "sigma": 0.1, "instance": i, "tau": 1.0, "wins": w, "repeats": 2,
                "stage": "success" if w else "never_closed"} for i, w in enumerate([2, 1, 0, 0])]
    row = summarize(records)[0]
    assert (row["always"], row["sometimes"], row["never"]) == (0.25, 0.25, 0.5)


# ------------------------------------------------------------------------- camera
CAM_QUAT = np.array([0.6532815, 0.2705981, 0.2705981, 0.6532815])  # looks down at the table
CAM_POS = np.array([0.6, 0.0, 1.5])


def test_camera_moves_keep_the_workspace_in_view():
    rng = np.random.default_rng(0)
    for _ in range(300):
        draw = sample_camera_perturbation(rng, CAM_POS, CAM_QUAT, 0.9, CameraRanges())
        params = draw.parameters
        assert params["jitter_wrist"] is False, "a wrist camera is bolted to the hand"
        if params["family"] == "rotation":
            continue
        original = look_at_point(CAM_POS, quat_to_matrix(CAM_QUAT), 0.9)
        moved = CAM_POS + np.array(params["translation"])
        local = np.array(params["rotation"])
        angle = np.linalg.norm(local)
        rotation = quat_to_matrix(CAM_QUAT)
        if angle > 0:
            axis = local / angle
            skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            rotation = rotation @ (np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew)
        assert np.linalg.norm(look_at_point(moved, rotation, 0.9) - original) < 1e-6
        assert moved[2] > 0.9 + 0.1


def test_camera_ranges_hold_back_part_of_the_benchmark():
    ranges = CameraRanges()
    assert ranges.distance_scale[1] < 2.0 and ranges.orbit_degrees[1] < 75 and ranges.rotation_degrees[1] < 10


# ------------------------------------------------------------------- cache/sampler
def frames(n, value):
    return np.full((n, 8, 8, 3), value, dtype=np.uint8)


def write(root, index, certified, n=12):
    attempt = Attempt(
        suite="libero_goal", task="open the door", source="teacher_rollout", seed=0, success=True, stage="success",
        states=np.zeros((n, 3)),
        proprio=np.zeros((n, 8)), actions=np.zeros((n, 7)),
        images={CAMS[0]: frames(n, 10), CAMS[1]: frames(n, 20)},
        perturbed_variants=[{"images": {CAMS[0]: frames(n, 200), CAMS[1]: frames(n, 20)},
                             "perturbation": {"category": "camera"}}],
        certified=certified,
    )
    return write_episode(root, attempt, index, quality=0)


def make_sampler(root, teacher_id="gen1", **kwargs):
    return CertifiedStateSampler(EpisodeCache(root), space=DatasetSpace.from_statistics(STATS),
                                 teacher_id=teacher_id, share=0.5, **kwargs)


TRUSTED = {"tau": 1.0, "wins": 3, "repeats": 3, "teacher_id": "gen1"}


def test_certification_survives_the_round_trip(tmp_path):
    assert read_episode(write(tmp_path, 0, TRUSTED)).certified == TRUSTED


@pytest.mark.parametrize("certified,expected", [
    (TRUSTED, True),
    ({**TRUSTED, "wins": 2}, False),                    # selection happened: v_T is not the target
    ({**TRUSTED, "tau": 1.5}, False),                   # the teacher's own distribution did not do this
    ({**TRUSTED, "teacher_id": "gen0"}, False),         # no matching teacher in this run
])
def test_trust_rule(tmp_path, certified, expected):
    write(tmp_path, 0, certified)
    assert make_sampler(tmp_path)._sample()["_certified"]["trust"] is expected


def test_clean_view_shows_the_student_the_standard_image(tmp_path):
    write(tmp_path, 0, TRUSTED)
    sample = make_sampler(tmp_path, clean_view_prob=1.0)._sample()
    assert sample["_paired_category"] == "clean"
    assert np.asarray(sample["_paired_image"][0]).mean() == pytest.approx(np.asarray(sample["image"][0]).mean())


def test_rendered_view_changes_only_the_scene_camera(tmp_path):
    write(tmp_path, 0, TRUSTED)
    sample = make_sampler(tmp_path, clean_view_prob=0.0, render_prob=1.0)._sample()
    assert np.asarray(sample["image"][0]).mean() == pytest.approx(10, abs=1)
    assert np.asarray(sample["_paired_image"][0]).mean() == pytest.approx(200, abs=1)
    assert np.asarray(sample["_paired_image"][1]).mean() == pytest.approx(20, abs=1)


def test_a_sample_with_no_render_goes_to_the_image_perturbations(tmp_path):
    write(tmp_path, 0, TRUSTED)
    assert "_paired_image" not in make_sampler(tmp_path, clean_view_prob=0.0, render_prob=0.0)._sample()


def test_ranks_hold_disjoint_slices_and_refresh_keeps_them(tmp_path):
    for index in range(4):
        write(tmp_path, index, TRUSTED)
    ranks = [EpisodeCache(tmp_path, shard=(rank, 2)) for rank in range(2)]
    assert set(ranks[0].paths).isdisjoint(ranks[1].paths) and len(ranks[0].paths) == 2
    before = list(ranks[0].paths)
    write(tmp_path, 4, TRUSTED)
    assert sum(rank.refresh() for rank in ranks) >= 1
    assert ranks[0].paths[:2] == before


# ---------------------------------------------------------------------- training
class ToyHead:
    def __init__(self):
        self.action_in_proj = SimpleNamespace(weight=torch.zeros(1))
        self.action_out_proj = torch.nn.Linear(1, 1)

    def prepare_flow_targets(self, actions, noise=None, time=None):
        x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
        return x_t, noise - actions, noise, time


class ToyPolicy(PI05Intent):
    """A real subclass with the 3.3B model skipped: ``v = w * obs`` (student), ``5 * obs`` (teacher)."""

    TEACHER_GAIN = 5.0

    def __init__(self, samples, teacher_velocity=True):
        torch.nn.Module.__init__(self)
        self.train_variant = "certified_sd"
        self.certified_teacher_velocity = teacher_velocity
        self.online_state_share = 0.5
        self._certified_steps = 0
        self._sd_calib_left = 0
        self._sd_calib_disabled = True
        self._sd_real_dim_override = 7
        self._sd_real_dim_cache = _UNSET
        self.action_dim = 32
        self.action_head = ToyHead()
        self.vlm = "student"
        self.ecsd_teacher = {"vlm": "teacher", "action_head": "teacher"} if teacher_velocity else None
        self.w = torch.nn.Parameter(torch.tensor(2.0))
        self.sampler = SimpleNamespace(substitute=lambda ex, share: (samples, {"requested": share}),
                                       generated_sample_share=0.5)
        self.perturb_sampler = SimpleNamespace(effective_perturbation_rate=1.0, language_perturbation_rate=1.0)
        self.synced = 0
        self.teacher_grad_enabled = []
        self.teacher_observations = []

    def _online_state_sampler(self):
        return self.sampler

    def _sync_teacher_from_student(self):
        self.synced += 1

    def _perturb_examples(self, examples):
        return [dict(ex, obs=ex["student_obs"]) for ex in examples]

    def _prepare_batch(self, examples):
        observation = torch.tensor([float(ex["obs"]) for ex in examples])
        return observation, torch.zeros(len(examples), 8, 32)

    def _sample_shared_flow(self, actions):
        return torch.ones_like(actions), torch.zeros(actions.shape[0])

    def _policy_forward(self, vlm, action_head, observation, actions, noise, time, record, no_grad=False):
        if vlm == "teacher":
            self.teacher_grad_enabled.append(torch.is_grad_enabled())
            self.teacher_observations.append(observation.clone())
            velocity = self.TEACHER_GAIN * observation
        else:
            velocity = self.w * observation
        return None, velocity[:, None, None].expand(-1, actions.shape[1], actions.shape[2]), None


def batch():
    demo = {"obs": 1.0}
    trusted = {"obs": 3.0, "student_obs": 7.0, "_certified": {"trust": True}, "_paired_category": "camera"}
    label_only = {"obs": 4.0, "student_obs": 8.0, "_certified": {"trust": False}, "_paired_category": "clean"}
    return [demo, trusted, label_only]


def closed_form(student_obs, target_real, w=2.0, label=1.0):
    """Per-sample MSE over 7 real channels with ``target_real`` and 25 padded with ``label``."""
    v = w * student_obs
    return (7 * (v - target_real) ** 2 + 25 * (v - label) ** 2) / 32


def test_only_trusted_samples_take_the_teacher_velocity_on_real_channels():
    policy = ToyPolicy(batch())
    out = policy.forward(batch())
    # u = noise - action = 1. Trusted teacher target: 5 * standard-view obs (3.0) = 15.
    expected = (closed_form(1.0, 1.0) + closed_form(7.0, 15.0) + closed_form(8.0, 1.0)) / 3
    assert float(out["loss"]) == pytest.approx(expected)
    assert float(out["trust_frac"]) == pytest.approx(0.5)
    assert float(out["clean_view_frac"]) == pytest.approx(0.5)
    assert float(out["teacher_label_gap"]) == pytest.approx((15.0 - 1.0) ** 2)


def test_teacher_sees_the_standard_view_with_no_gradient():
    policy = ToyPolicy(batch())
    policy.forward(batch())
    assert policy.teacher_grad_enabled == [False]
    assert policy.teacher_observations[0].tolist() == [3.0], "standard view, trusted sample only"
    assert policy.synced == 1


def test_gradient_reaches_the_student_only():
    policy = ToyPolicy(batch())
    policy.forward(batch())["loss"].backward()
    assert policy.w.grad is not None and float(policy.w.grad) != 0


def test_teacher_free_arm_regresses_labels_everywhere():
    policy = ToyPolicy(batch(), teacher_velocity=False)
    out = policy.forward(batch())
    expected = (closed_form(1.0, 1.0) + closed_form(7.0, 1.0) + closed_form(8.0, 1.0)) / 3
    assert float(out["loss"]) == pytest.approx(expected)
    assert policy.teacher_observations == []


def test_certified_teacher_is_never_averaged():
    policy = ToyPolicy(batch())
    policy.ecsd_teacher = torch.nn.ModuleDict({"vlm": torch.nn.Linear(1, 1), "action_head": torch.nn.Linear(1, 1)})
    policy.register_buffer("ecsd_ema_step", torch.zeros((), dtype=torch.long))
    before = policy.ecsd_teacher["vlm"].weight.clone()
    policy.update_ema()
    assert torch.equal(before, policy.ecsd_teacher["vlm"].weight) and int(policy.ecsd_ema_step) == 0
