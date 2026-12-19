"""Paired closed-loop PSR evaluation: lockstep rollouts, outcomes and protocol guard."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aefd.eval import libero_env
from aefd.eval.paired_libero import (
    PROTOCOL_KEYS,
    _EnvironmentPair,
    make_paired_policy,
    parse_args,
    perturb_images,
    read_contract,
    record_protocol,
    run_paired_record,
    seed_for,
    summarize,
)

PLAN = {
    "category": "joint",
    "seed": 3,
    "applied": ["camera", "lighting", "background", "appearance", "sensor"],
    "camera": {"category": "camera", "severity": "distance", "parameters": {}},
    "lighting": {"category": "lighting", "severity": "mild", "parameters": {}},
    "background": {"category": "background", "severity": "mild", "parameters": {}},
    "appearance": {"ops": {"brightness": 1.2}},
    "sensor": {"ops": {}},
}

RECORD = {
    "suite": "libero_goal_no_noops_1.0.0_lerobot",
    "task": "open the drawer",
    "episode_index": 0,
    "instruction": "clean instruction",
    "paraphrase": "rewritten instruction",
    "bddl": "/tmp/fake.bddl",
    "init_state": [0.0, 1.0, 2.0],
    "perturbation": PLAN,
}


class FakeSim:
    def __init__(self):
        self.data = SimpleNamespace(time=0.0, qpos=np.zeros(3), qvel=np.zeros(3), act=np.zeros(1))
        self.solves = 0

    def forward(self):
        self.solves += 1


class FakeEnv:
    def __init__(self, bddl, seed, horizon, success_action):
        self.bddl = bddl
        self.seed_value = seed
        self.horizon = horizon
        self.success_action = success_action
        self.sim = FakeSim()
        self.steps = 0
        self.observation = {"marker": 100}
        self.closed = False
        self.qpos_offset = 0.0

    def seed(self, value):
        self.seed_value = value

    def reset(self):
        self.sim.data.time = 0.0
        self.sim.data.qpos[:] = 0.0
        self.sim.data.qpos[0] = self.qpos_offset
        self.sim.data.qvel[:] = 0.0
        self.steps = 0
        return self.observation

    def set_init_state(self, state):
        self.init_state = np.asarray(state)
        return self.observation

    def step(self, action):
        self.steps += 1
        self.sim.data.time += 1.0
        self.sim.data.qpos[0] += float(action[0]) * 0.01
        done = float(action[0]) == self.success_action
        return self.observation, 0.0, done, {}

    def close(self):
        self.closed = True


def fake_make_env(success=(1.0, 2.0), *, perturbed_physics=False):
    created = []

    def make_env(bddl, seed=7, horizon=None):
        side = len(created)
        env = FakeEnv(bddl, seed, horizon, success[side])
        if side == 1 and perturbed_physics:
            env.qpos_offset = 0.5
        created.append(env)
        return env

    return make_env, created


class FakeRenderer:
    def __init__(self, env):
        self.env = env
        self.applied = None
        self.restored = False

    def apply_scene(self, perturbations):
        self.applied = list(perturbations)
        self.env.sim.forward()

    def restore(self):
        self.restored = True


@pytest.fixture
def image_hooks(monkeypatch):
    def policy_images(obs, *, wrist_mask=False):
        return np.full((1 if wrist_mask else 2, 3, 8, 8), obs["marker"], dtype=np.uint8)

    monkeypatch.setattr(libero_env, "policy_images", policy_images)
    monkeypatch.setattr(libero_env, "robot_state", lambda obs: np.zeros(8, dtype=np.float32))


class Policy:
    def __init__(self, clean_action=1.0, perturbed_action=2.0):
        self.clean_action = clean_action
        self.perturbed_action = perturbed_action
        self.calls = []

    def __call__(self, queries):
        self.calls.append([(images.copy(), prompt, seed) for images, _, prompt, seed in queries])
        out = []
        for _, _, prompt, _ in queries:
            chunk = np.zeros((10, 7), dtype=np.float32)
            chunk[:, 0] = self.clean_action if prompt == RECORD["instruction"] else self.perturbed_action
            out.append(chunk)
        return out


def run(policy, *, success=(1.0, 2.0), perturbed_physics=False, max_steps=6):
    factory, created = fake_make_env(success, perturbed_physics=perturbed_physics)
    renderers = []

    def renderer_factory(env):
        renderer = FakeRenderer(env)
        renderers.append(renderer)
        return renderer

    result = run_paired_record(RECORD, policy, make_env=factory,
                               renderer_factory=renderer_factory, max_steps=max_steps)
    return result, created, renderers


@pytest.mark.parametrize("width", [3, 4])
def test_both_sides_reset_from_demo_xml_before_initial_state(image_hooks, width):
    xml = '<mujoco><worldbody><site name="goal" size=".03"/></worldbody></mujoco>'
    events = []

    class DemoEnv(FakeEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, success_action=1.0)
            self.env = SimpleNamespace(model=SimpleNamespace(get_xml=lambda: "<mujoco/>"), object_sites_dict={})
            self.sim.model = SimpleNamespace()
            self.robots = []

        def reset(self):
            raise AssertionError("a hard BDDL reset would discard the recorded XML")

        def reset_from_xml_string(self, value):
            assert 'size=".03"' in value
            self.observation = {"marker": 42}
            events.append("xml")

        def get_sim_state(self):
            return np.zeros(width)

        def set_init_state(self, state):
            events.append("state")
            return super().set_init_state(state)

    policy = Policy(perturbed_action=1.0)
    result = run_paired_record(RECORD | {"model_xml": xml}, policy, make_env=DemoEnv,
                               renderer_factory=FakeRenderer, max_steps=1)
    if width == 3:
        assert result["valid"], result
        assert events == ["xml", "state", "xml", "state"]
        clean, perturbed = policy.calls[0]
        assert clean[0].mean() == 42
        assert perturbed[0].mean() == round(42 * 1.2)
    else:
        assert not result["valid"]
        assert "state width" in result["reason"]
        assert not policy.calls


@pytest.mark.parametrize("field", ["body_pos", "body_quat", "site_pos", "site_quat", "site_size", "cam_pos"])
def test_initial_physics_covers_static_geometry_but_allows_camera_motion(image_hooks, field):
    make_env, _ = fake_make_env()
    policy = Policy()

    class Renderer(FakeRenderer):
        def apply_scene(self, perturbations):
            super().apply_scene(perturbations)
            setattr(self.env.sim.model, field, np.ones(3))

    def factory(*args, **kwargs):
        env = make_env(*args, **kwargs)
        env.sim.model = SimpleNamespace(**{field: np.zeros(3)})
        return env

    result = run_paired_record(RECORD, policy, make_env=factory, renderer_factory=Renderer, max_steps=1)
    assert result["valid"] == (field == "cam_pos"), result
    if field != "cam_pos":
        assert result["reason"] == "initial physics differ"
        assert not policy.calls


def test_consecutive_records_reseed_and_hard_reset_only_matching_environments(image_hooks):
    created = []

    def create(path, seed, horizon):
        env = FakeEnv(path, seed, horizon, 1.0 + len(created) % 2)
        env.env = SimpleNamespace(hard_reset=True)
        created.append(env)
        return env

    pair = _EnvironmentPair()
    kwargs = {"make_env": create, "renderer_factory": FakeRenderer, "fast_sim": True,
              "max_steps": 6, "shared_pair": pair}
    assert run_paired_record(RECORD, Policy(), **kwargs)["outcome"] == "both_success"
    for env in created:
        env.seed(123456)
        env.sim.data.qpos[0] += 3
    other = RECORD | {"episode_index": 1, "init_state": [4, 5, 6]}
    result = run_paired_record(other, Policy(), **kwargs)
    assert result["outcome"] == "both_success"
    assert len(created) == 2
    for env in created:
        assert env.steps == libero_env.NUM_STEPS_WAIT + 1
        assert env.seed_value == libero_env.SEED
        np.testing.assert_array_equal(env.init_state, other["init_state"])
    assert run_paired_record(RECORD | {"bddl": "another.bddl"}, Policy(), **kwargs)["valid"]
    assert len(created) == 4
    assert all(env.closed for env in created[:2])
    created[-1].qpos_offset = 0.5
    assert not run_paired_record(RECORD | {"bddl": "another.bddl"}, Policy(), **kwargs)["valid"]
    assert all(env.closed for env in created)
    assert not pair.envs


@pytest.mark.parametrize("last_commands", [(1.0, -1.0), (1.0, 1.0)])
def test_xml_replay_resets_gripper_history_even_when_both_sides_match(image_hooks, last_commands):
    class ReplayEnv(FakeEnv):
        def __init__(self, path, seed, horizon):
            super().__init__(path, seed, horizon, success_action=1.0)
            self.env = SimpleNamespace(hard_reset=True, model=SimpleNamespace(get_xml=lambda: "<mujoco/>"),
                                       object_sites_dict={})
            self.sim.model = SimpleNamespace()
            self.gripper = SimpleNamespace(dof=1, current_action=np.zeros(1))
            self.robots = [SimpleNamespace(has_gripper=True, gripper=self.gripper)]

        def reset_from_xml_string(self, xml):
            # As in robosuite, replace the simulator and keep the Python gripper.
            self.sim = FakeSim()
            self.sim.model = SimpleNamespace()
            self.steps = 0

        def get_sim_state(self):
            return self.sim.data.qpos

        def step(self, action):
            if self.steps == 0:
                self.sim.data.qpos[1] += self.gripper.current_action[0]
            return super().step(action)

    pair = _EnvironmentPair()
    kwargs = {"make_env": ReplayEnv, "renderer_factory": FakeRenderer, "fast_sim": True,
              "max_steps": 1, "shared_pair": pair}
    record = RECORD | {"model_xml": "<mujoco/>"}
    first = run_paired_record(record, Policy(), **kwargs)
    assert first["valid"]
    existing = tuple(pair.envs)
    for env, action in zip(existing, last_commands, strict=True):
        env.gripper.current_action = np.array([action, -action])
    repeated = run_paired_record(record, Policy(), **kwargs)
    assert repeated["valid"]
    assert tuple(pair.envs) == existing
    assert repeated["initial_physics_digest"] == first["initial_physics_digest"]
    for env in pair.envs:
        np.testing.assert_array_equal(env.gripper.current_action, np.zeros(1))
    pair.close()


def test_partial_pair_creation_closes_the_first_environment(image_hooks):
    first = FakeEnv("fake", 1, 10, 1.0)
    created = iter([first])

    def create(path, seed, horizon):
        if env := next(created, None):
            return env
        raise RuntimeError("second simulator failed")

    result = run_paired_record(RECORD, Policy(), make_env=create)
    assert not result["valid"]
    assert "second simulator failed" in result["reason"]
    assert first.closed


def test_both_succeed_counts_a_paired_success_and_shares_noise_and_ops(image_hooks):
    policy = Policy()
    result, created, renderers = run(policy)
    assert result["valid"] is True
    assert result["outcome"] == "both_success"
    assert result["success_clean"]
    assert result["success_perturbed"]
    assert (result["steps_clean"], result["steps_perturbed"]) == (1, 1)
    # both environments were seeded and reset from the same init state
    assert [env.seed_value for env in created] == [libero_env.SEED, libero_env.SEED]
    np.testing.assert_array_equal(created[0].init_state, created[1].init_state)
    assert all(env.closed for env in created)
    # one query batch carried both sides with the same keyed noise sequence
    assert len(policy.calls) == 1
    assert len(policy.calls[0]) == 2
    (clean_images, clean_prompt, clean_seed), (pert_images, pert_prompt, pert_seed) = policy.calls[0]
    assert clean_images.shape[0] == pert_images.shape[0] == 1
    assert clean_prompt == RECORD["instruction"]
    assert pert_prompt == RECORD["paraphrase"]
    assert clean_seed == pert_seed == seed_for(libero_env.SEED, result["uid"], "action", 0)
    assert not np.array_equal(clean_images, pert_images)  # appearance op reached agent view
    # only the perturbed side carried a scene plan, restored at the end
    assert len(renderers) == 1
    assert [p.category for p in renderers[0].applied] == ["camera", "lighting", "background"]
    assert renderers[0].restored is True


def test_control_step_sensor_and_replan_noise_are_separate_from_environment_seed(monkeypatch, image_hooks):
    from aefd.eval import paired_libero

    indices = []

    def perturb(images, plan, frame_index):
        indices.append(frame_index)
        return images

    monkeypatch.setattr(paired_libero, "perturb_images", perturb)
    factory, envs = fake_make_env()
    policy = Policy(9.0, 9.0)
    row = run_paired_record(RECORD, policy, make_env=factory, renderer_factory=FakeRenderer,
                            replan_steps=3, max_steps=7, noise_seed=1234, seed=41, wrist_mask=True)
    assert row["valid"]
    assert [env.seed_value for env in envs] == [41, 41]
    assert indices == [0, 3, 6]
    for k, (clean, perturbed) in enumerate(policy.calls):
        assert clean[2] == perturbed[2] == seed_for(1234, row["uid"], "action", k)
        assert clean[0].shape == perturbed[0].shape == (1, 3, 8, 8)


def test_four_paired_outcomes_are_distinguished(image_hooks):
    clean_only, _, _ = run(Policy(perturbed_action=9.0), success=(1.0, 2.0), max_steps=2)
    assert clean_only["outcome"] == "clean_only"
    assert clean_only["success_clean"]
    assert not clean_only["success_perturbed"]
    perturbed_only, _, _ = run(Policy(clean_action=9.0), success=(1.0, 2.0), max_steps=2)
    assert perturbed_only["outcome"] == "perturbed_only"
    both_fail, _, _ = run(Policy(clean_action=9.0, perturbed_action=9.0), max_steps=2)
    assert both_fail["outcome"] == "both_fail"
    assert (both_fail["steps_clean"], both_fail["steps_perturbed"]) == (2, 2)


def test_differing_initial_physics_is_an_invalid_pair(image_hooks):
    result, _, _ = run(Policy(), perturbed_physics=True)
    assert result["valid"] is False
    assert result["outcome"] == "invalid"
    assert "initial physics differ" in result["reason"]


def test_scene_is_in_first_query_and_fast_sim_only_renders_decisions(monkeypatch, image_hooks):
    class SensorEnv(FakeEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.renders = []
            self.sensor = SimpleNamespace(_sensor=self.render, _current_observed_value=0)
            self.env = SimpleNamespace(_observables={"agentview_image": self.sensor})

        def reset(self):
            self.marker = 0
            return super().reset()

        def set_init_state(self, state):
            assert self.marker > 0
            assert self.sim.solves == 1
            return super().set_init_state(state)

        def render(self, _cache):
            self.renders.append(self.steps)
            return self.marker + self.steps

        def step(self, action):
            _, reward, done, info = super().step(action)
            self.sensor._current_observed_value = self.sensor._sensor({})
            return {"marker": self.sensor._current_observed_value}, reward, done, info

    class Renderer(FakeRenderer):
        def apply_scene(self, perturbations):
            super().apply_scene(perturbations)
            self.env.marker += 30

    def restore(env, poses):
        env.marker = poses["marker"]

    monkeypatch.setattr("aefd.eval.paired_libero.apply_fixture_poses", restore)
    record = RECORD | {"fixture_poses": {"marker": 10}}
    runs = []
    for fast in (False, True):
        envs = []

        def make_env(*args, envs=envs, **kwargs):
            envs.append(SensorEnv(*args, success_action=9.0, **kwargs))
            return envs[-1]

        policy = Policy()
        result = run_paired_record(record, policy, make_env=make_env, renderer_factory=Renderer,
                                   max_steps=12, wrist_mask=True, fast_sim=fast)
        assert result["valid"]
        wait = libero_env.NUM_STEPS_WAIT
        expected = [wait, wait + 5, wait + 10] if fast else list(range(1, wait + 13))
        assert all(env.renders == expected for env in envs)
        clean, pert = policy.calls[0]
        assert clean[0].shape == (1, 3, 8, 8)
        assert clean[0].mean() == 10 + wait
        assert pert[0].mean() == (40 + wait) * 1.2
        runs.append((result, [(img.tobytes(), text, seed) for call in policy.calls for img, text, seed in call]))
    assert runs[0] == runs[1]


def test_paired_policy_keeps_keyed_noise_dynamic_and_independent_of_global_rng(monkeypatch):
    from aefd import flow, model

    seen = []
    monkeypatch.setattr(model.Inputs, "observation", lambda self, batch, **kwargs: batch)

    def sample(_net, observation, noise, *, num_steps, image_keys, collect_path):
        assert image_keys == model.WRIST_MASKED_SLOTS
        assert not collect_path
        assert num_steps == 10
        seen.append(noise)
        return noise, None, None

    monkeypatch.setattr(flow, "sample_with_path", sample)
    args = SimpleNamespace(wrist_mask=True, flow_steps=10, discrete_state=False, max_token_len=48,
                           graph_batches=[1, 2])
    net = SimpleNamespace(config=SimpleNamespace(action_dim=32, action_horizon=10))
    stats = {"actions": SimpleNamespace(q01=-np.ones(7), q99=np.ones(7))}
    policy = make_paired_policy(net, stats, args, "cpu")
    query = (np.zeros((1, 3, 8, 8), dtype=np.uint8), np.zeros(8), "instruction")
    before = torch.get_rng_state()
    for seeds in ([2, 2], [4], [4, 9]):
        policy([(*query, seed) for seed in seeds])
        expected = torch.stack([torch.randn((10, 32), generator=torch.Generator().manual_seed(seed))
                                for seed in seeds])
        assert torch.equal(seen[-1], expected)
    assert torch.equal(before, torch.get_rng_state())


def test_perturb_images_modifies_only_the_agentview_plane():
    images = np.full((2, 3, 8, 8), 100, dtype=np.uint8)
    changed = perturb_images(images, PLAN, 0)
    assert changed.shape == images.shape
    assert changed[0].mean() > images[0].mean()
    np.testing.assert_array_equal(changed[1], images[1])


def test_summarize_reports_psr_and_paired_counts():
    results = [
        {"uid": "a", "suite": RECORD["suite"], "valid": True, "outcome": "both_success",
         "success_clean": True, "success_perturbed": True},
        {"uid": "b", "suite": RECORD["suite"], "valid": True, "outcome": "clean_only",
         "success_clean": True, "success_perturbed": False},
        {"uid": "c", "suite": RECORD["suite"], "valid": True, "outcome": "perturbed_only",
         "success_clean": False, "success_perturbed": True},
        {"uid": "d", "suite": RECORD["suite"], "valid": True, "outcome": "both_fail",
         "success_clean": False, "success_perturbed": False},
        {"uid": "e", "suite": RECORD["suite"], "valid": False, "outcome": "invalid",
         "reason": "boom"},
    ]
    summary = summarize(results)
    assert summary["records"] == 5
    assert summary["valid"] == 4
    assert summary["invalid"] == 1
    assert summary["psr"] == pytest.approx(0.25)
    assert summary["counts"] == {"both_success": 1, "clean_only": 1, "perturbed_only": 1,
                                 "both_fail": 1}
    assert summary["success_rate_clean"] == pytest.approx(0.5)
    assert summary["success_rate_perturbed"] == pytest.approx(0.5)
    assert summary["by_suite"]["libero_goal"]["psr"] == pytest.approx(0.25)
    assert summary["invalid_reasons"] == {"boom": 1}


def test_protocol_guard_refuses_a_changed_manifest_or_execution(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "model.safetensors").write_bytes(b"weights")
    (ckpt / "assets").mkdir()
    (ckpt / "assets" / "norm_stats.json").write_text('{"norm_stats": {}}')
    (ckpt / "aefd.json").write_text(json.dumps({"input_contract": {
        "action_horizon": 10, "discrete_state": False, "max_token_len": 48,
        "wrist_mask": True}}))
    manifest = tmp_path / "dev.json"
    header = {"protocol": "paired_fixed_v1", "perturbation": "joint", "wrist_mask": True}
    manifest.write_text(json.dumps(header | {"records": [RECORD]}))
    out = tmp_path / "out"
    out.mkdir()
    args = parse_args(["--ckpt", str(ckpt), "--dev-manifest", str(manifest),
                       "--out", str(out)])
    for key, value in read_contract(ckpt).items():
        if key in ("discrete_state", "action_horizon", "max_token_len", "wrist_mask"):
            setattr(args, key, value)
    protocol = record_protocol(args, out)
    assert protocol["wrist_mask"] is True
    assert protocol["scene_setup"] == "before_init_state"
    assert protocol["fast_sim"] is True
    assert protocol["graph_batches"] == [1, 2]
    assert set(PROTOCOL_KEYS) <= set(protocol)
    assert protocol["noise_seed"] == protocol["env_seed"]
    record_protocol(args, out)
    replay = tmp_path / "xml_replay"
    replay.mkdir()
    snapshot = ({"protocol": "paired_fixed_v2", "records": [RECORD]}, "dev_hash")
    current = record_protocol(args, replay, manifest=snapshot)
    assert current["scene_setup"] == "demo_xml_reset_gripper_before_init_state"
    current["scene_setup"] = "demo_xml_before_init_state"
    (replay / "protocol.json").write_text(json.dumps(current))
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args, replay, manifest=snapshot)
    args.noise_seed = args.seed + 1
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args, out)
    args.noise_seed = None
    args.fast_sim = False
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args, out)
    args.fast_sim = True
    args.flow_steps = 5
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args, out)
    args.flow_steps = 10
    args.graph_batches = []
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args, out)
    args.graph_batches = [1, 2]
    manifest.write_text(json.dumps(header | {"records": [RECORD, RECORD]}))
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args, out)
    manifest.write_text(json.dumps(header | {"records": [RECORD]}))
    protocol.pop("scene_setup")
    (out / "protocol.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args, out)
    meta = json.loads((ckpt / "aefd.json").read_text())
    meta["dev_manifest_sha256"] = "wrong split"
    (ckpt / "aefd.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="training split"):
        record_protocol(args, out)
    meta["input_contract"]["wrist_mask"] = False
    (ckpt / "aefd.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="wrist-masked"):
        record_protocol(args, out)


def test_graph_and_sim_defaults_can_be_disabled_and_resume_previous_settings(tmp_path):
    from aefd.eval.libero_plus import resolve_performance_options

    base = ["--ckpt", "checkpoint", "--dev-manifest", "dev.json", "--out", str(tmp_path)]
    args = parse_args([*base, "--no-graphs", "--no-fast-sim"])
    resolve_performance_options(args, default_graph_batches=(1, 2))
    assert args.graph_batches == []
    assert not args.fast_sim
    short = parse_args([*base, "--flow-steps", "5"])
    resolve_performance_options(short, default_graph_batches=(1, 2))
    assert short.graph_batches == []
    assert short.fast_sim
    (tmp_path / "protocol.json").write_text(json.dumps({"graph_batches": [], "fast_sim": False}))
    resumed = parse_args(base)
    resolve_performance_options(resumed, default_graph_batches=(1, 2))
    assert resumed.graph_batches == []
    assert not resumed.fast_sim
    for option in ("--flow-steps", "--replan-steps"):
        with pytest.raises(SystemExit):
            parse_args([*base, option, "0"])


def test_contract_from_checkpoint_defaults_wrist_mask_off(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "aefd.json").write_text(json.dumps({"input_contract": {
        "action_horizon": 10, "discrete_state": False, "max_token_len": 48}}))
    assert read_contract(ckpt)["wrist_mask"] is False
    (ckpt / "aefd.json").write_text(json.dumps({"input_contract": {}}))
    with pytest.raises(ValueError, match="input_contract has no discrete_state"):
        read_contract(ckpt)
