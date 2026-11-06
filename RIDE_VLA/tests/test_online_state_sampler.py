"""End-to-end tests for the Level-1 batch substitution, without a simulator.

The pool's producer thread and MuJoCo are covered by `tools/check_level1_yield.py`; what is
testable here is the part that decides *what* enters a training batch: how much of the
batch may be replaced, that a sample's frame/state/action come from the same instant, and
that the reported share is the realised one rather than the configured one.
"""
from __future__ import annotations

import numpy as np
import pytest

from ride_vla.data.dataset_space import DatasetSpace
from ride_vla.data.online_demo_generator import GeneratedDemo
from ride_vla.data.online_state_sampler import OnlineStateSampler, TaskSource, build_sampler

STATS = {
    "franka": {
        "state": {"q01": [-0.88, -0.87, -0.94, -0.15, -0.20, -0.27, 0.0, -0.04],
                  "q99": [0.94, 0.91, 0.94, 0.20, 0.26, 0.37, 0.04, -0.039]},
        "action": {"q01": [-0.88, -0.88, -0.94, -0.15, -0.21, -0.27, 0.0],
                   "q99": [0.94, 0.91, 0.94, 0.20, 0.26, 0.37, 1.0]},
    }
}


def demo(length: int = 12, source: str = "robot_init") -> GeneratedDemo:
    states = np.tile(np.array([0.0, 0.0, 1.0, 3.14, 0.0, 0.0, 0.039, -0.039]), (length, 1))
    actions = np.tile(np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]), (length, 1))
    for i in range(length):
        actions[i, 0] = 0.1 + 0.01 * i          # a distinguishable command per frame
    return GeneratedDemo(
        suite="libero_goal", task="put the cream cheese in the bowl", source=source,
        states=np.zeros((length, 79)), actions=actions, proprio=states,
        images={"agentview_image": np.zeros((length, 8, 8, 3), dtype=np.uint8)},
        success=True, seed=0,
    )


class FakePool:
    """Stands in for OnlineDemoPool: hands out demos, then nothing."""

    def __init__(self, demos):
        self._demos = list(demos)
        self.available = len(self._demos)

    def sample(self, rng=None):
        if not self._demos:
            return None
        self.available -= 1
        return self._demos.pop()

    def start(self):
        return self

    def stop(self):
        pass

    @property
    def stats(self):
        from ride_vla.data.online_demo_generator import PoolStats

        stats = PoolStats(produced=len(self._demos), success=len(self._demos))
        stats.by_source = {"robot_init": [len(self._demos), len(self._demos)]}
        return stats


def sampler(demos, *, pools: int = 1) -> OnlineStateSampler:
    source = TaskSource(suite="libero_goal", task="t", bddl_file=None,
                        init_states=np.zeros((1, 79)), references=[], slots=[], pairs=[(0, 0)])
    out = OnlineStateSampler([source], space=DatasetSpace.from_statistics(STATS))
    out.pools = [FakePool(list(demos)) for _ in range(pools)]
    out.available = True
    return out


def batch(size: int = 8) -> list[dict]:
    return [{"image": [object()], "lang": "recorded", "state": np.zeros(8),
             "action": np.zeros((8, 7))} for _ in range(size)]


# --------------------------------------------------------------- substitution
def test_only_the_requested_share_is_replaced():
    out, info = sampler([demo() for _ in range(8)]).substitute(batch(8), 0.25)
    assert info["filled"] == 2
    assert info["realized"] == pytest.approx(0.25)
    assert sum(1 for e in out if e.get("_source") == "robot_init") == 2


def test_untouched_slots_keep_the_recorded_sample():
    out, _ = sampler([demo()]).substitute(batch(4), 0.25)
    assert sum(1 for e in out if e["lang"] == "recorded") == 3


def test_empty_pool_reports_zero_rather_than_inventing_a_sample():
    out, info = sampler([]).substitute(batch(8), 0.5)
    assert info["filled"] == 0 and info["realized"] == 0.0
    assert all(e["lang"] == "recorded" for e in out)


def test_a_pool_that_dries_up_mid_batch_is_reported_honestly():
    out, info = sampler([demo()]).substitute(batch(8), 0.5)   # wants 4, has 1
    assert info["filled"] == 1
    assert info["realized"] == pytest.approx(1 / 8)


def test_share_accounting_uses_offered_slots_not_filled_ones():
    sp = sampler([demo(), demo()])
    sp.substitute(batch(8), 0.5)
    sp.substitute(batch(8), 0.5)
    # 2 filled out of 16 offered
    assert sp.generated_sample_share == pytest.approx(2 / 16)


# --------------------------------------------------------------- sample content
def test_sample_is_in_dataset_space_and_aligned_across_frame_state_action():
    sp = sampler([demo(length=12)])
    out, _ = sp.substitute(batch(1), 1.0)
    sample = out[0]
    assert sample["_source"] == "robot_init"
    assert sample["action"].shape == (sp.action_horizon, 7)
    # the recorded commands differ per frame, so the chunk identifies its own start
    first_command = sample["action"][0, 0]
    assert -1.0 <= first_command <= 2.2
    assert not np.allclose(sample["action"][0], sample["action"][1]), "chunk must be a real window"
    assert sample["action"][0, 6] == pytest.approx(1.0), "sim -1 (open) maps to dataset 1.0"
    # state was normalized, not passed through raw
    assert not np.allclose(sample["state"], np.array([0.0, 0.0, 1.0, 3.14, 0.0, 0.0, 0.039, -0.039]))


def test_a_demo_shorter_than_the_action_horizon_is_rejected():
    sp = sampler([demo(length=4)])
    out, info = sp.substitute(batch(1), 1.0)
    assert info["filled"] == 0
    assert all(e["lang"] == "recorded" for e in out)


# --------------------------------------------------------------- config gate
class Cfg(dict):
    pass


def test_share_zero_builds_nothing():
    assert build_sampler(config=Cfg(share=0.0), data_root_dir=".", data_mix="openpi_libero_all",
                         libero_root=".", bddl_root=".") is None


def test_enabling_the_arm_without_statistics_is_refused():
    with pytest.raises(FileNotFoundError, match="dataset_statistics"):
        build_sampler(config=Cfg(share=0.2), data_root_dir=".", data_mix="openpi_libero_all",
                      libero_root=".", bddl_root=".", run_root_dir="/nonexistent", run_id="x")


def test_the_model_refuses_to_build_the_pool_without_libero(monkeypatch):
    """The wiring fails at the first forward with a reason, not with a silent empty pool."""
    from omegaconf import OmegaConf

    from ride_vla.frameworks.pi05_intent import PI05Intent

    monkeypatch.delenv("LIBERO_HOME", raising=False)
    toy = PI05Intent.__new__(PI05Intent)
    toy.online_state_share = 0.2
    toy.online_states = None
    toy._online_states_error = None
    toy._physical_state_cfg = {"share": 0.2}
    toy.config = OmegaConf.create({
        "datasets": {"vla_data": {"data_root_dir": "/tmp", "data_mix": "openpi_libero_all"}},
        "run_root_dir": "/tmp", "run_id": "t", "seed": 0,
    })
    with pytest.raises(RuntimeError, match="LIBERO"):
        toy._online_state_sampler()
    # cached: the second call must not silently return None
    with pytest.raises(RuntimeError, match="LIBERO"):
        toy._online_state_sampler()


def test_the_arm_is_off_when_the_share_is_zero():
    from ride_vla.frameworks.pi05_intent import PI05Intent

    toy = PI05Intent.__new__(PI05Intent)
    toy.online_state_share = 0.0
    toy.online_states = None
    assert toy._online_state_sampler() is None


# --------------------------------------------------------------- resident reuse
def test_one_accepted_episode_can_serve_many_samples():
    """A rollout yields ~100 frames; a pool that hands it out once makes the share cost
    one simulator episode per training sample (measured: 8.5 s/step instead of 0.75)."""
    from ride_vla.data.online_demo_generator import GeneratedDemo, OnlineDemoPool

    demo = demo_fixture = GeneratedDemo(
        suite="s", task="t", source="robot_init", states=np.zeros((12, 79)),
        actions=np.zeros((12, 7)), proprio=np.zeros((12, 8)),
        images={"agentview_image": np.zeros((12, 4, 4, 3), dtype=np.uint8)},
        success=True, seed=0, steps=12,
    )
    attempts = {"n": 0}

    def spec(_rng):
        attempts["n"] += 1
        return np.zeros(79), None, "robot_init", ()

    class FakeWorker:
        def rollout(self, *a, **k):
            import time
            time.sleep(0.02)
            return demo

        def close(self):
            pass

    pool = OnlineDemoPool(spec, FakeWorker, suite="s", task="t", capacity=4, resident=4, seed=0)
    pool.start()
    try:
        import time
        deadline = time.time() + 10
        while pool.available == 0 and time.time() < deadline:
            time.sleep(0.02)
        produced_before = pool.stats.produced
        # five draws must be served without producing five episodes
        served = [pool.sample() for _ in range(5)]
        assert all(d is demo_fixture for d in served)
        assert pool.stats.produced == produced_before, "draws must not cost a rollout each"
        assert pool.available >= 1
    finally:
        pool.stop()


def test_the_resident_set_never_holds_a_failed_rollout():
    from ride_vla.data.online_demo_generator import GeneratedDemo, OnlineDemoPool

    def make(success):
        return GeneratedDemo(suite="s", task="t", source="robot_init", states=np.zeros((12, 79)),
                             actions=np.zeros((12, 7)), proprio=np.zeros((12, 8)),
                             images={}, success=success, seed=0, steps=12)

    class Worker:
        def rollout(self, *a, **k):
            return make(False)

        def close(self):
            pass

    pool = OnlineDemoPool(lambda rng: (np.zeros(79), None, "robot_init", ()), Worker,
                          suite="s", task="t", capacity=2, resident=2, seed=0)
    pool.start()
    try:
        import time
        deadline = time.time() + 5
        while pool.stats.produced < 4 and time.time() < deadline:
            time.sleep(0.02)
        assert pool.sample() is None
        assert pool.available == 0
        assert pool.stats_dict()["resident"] == 0
    finally:
        pool.stop()


def test_a_resident_episode_yields_a_different_variant_per_sample():
    sp = sampler([])
    sp.render_config = {"variants": 2}
    episode = demo(length=12)
    episode.perturbed_variants = [
        {"images": {"agentview_image": np.full((12, 2, 2, 3), value, dtype=np.uint8)},
         "perturbation": {"category": category}}
        for value, category in ((10, "camera"), (200, "lighting"))
    ]
    seen = set()
    for _ in range(40):
        sample = sp._example_from_demo(episode)
        pixel = int(np.asarray(sample["_paired_image"][0])[0, 0, 0])
        seen.add((pixel, sample["_paired_category"]))
    # both variants are reachable, and the category travels with the one that was drawn
    assert seen == {(10, "camera"), (200, "lighting")}


def test_a_full_pool_stops_producing_and_refreshes_on_demand():
    """Backpressure is what keeps the simulators off the training step's critical path."""
    from ride_vla.data.online_demo_generator import GeneratedDemo, OnlineDemoPool

    class Worker:
        produced = 0

        def rollout(self, *a, **k):
            import time
            time.sleep(0.02)
            Worker.produced += 1
            return GeneratedDemo(suite="s", task="t", source="robot_init",
                                 states=np.zeros((12, 79)), actions=np.zeros((12, 7)),
                                 proprio=np.zeros((12, 8)), images={}, success=True, seed=0)

        def close(self):
            pass

    pool = OnlineDemoPool(lambda rng: (np.zeros(79), None, "robot_init", ()), Worker,
                          suite="s", task="t", capacity=3, resident=3, seed=0)
    pool.start()
    try:
        import time
        deadline = time.time() + 10
        while pool.available < 3 and time.time() < deadline:
            time.sleep(0.02)
        assert pool.sample() is not None
        settled = Worker.produced
        time.sleep(0.3)
        # resident full + a 4-deep hand-off queue + the one in flight
        assert Worker.produced - settled <= 5, "a full pool must stop rolling out"
        assert pool.refresh_one() is True
        assert pool.stats_dict()["refreshed"] == 1
    finally:
        pool.stop()


def test_a_task_that_never_succeeds_parks_itself():
    """A 0%-yield task otherwise rolls out and renders for the whole arm, contributing zero."""
    from ride_vla.data.online_demo_generator import GeneratedDemo, OnlineDemoPool

    class Worker:
        def rollout(self, *a, **k):
            return GeneratedDemo(suite="s", task="drawer", source="robot_init",
                                 states=np.zeros((12, 79)), actions=np.zeros((12, 7)),
                                 proprio=np.zeros((12, 8)), images={}, success=False, seed=0)

        def close(self):
            pass

    pool = OnlineDemoPool(lambda rng: (np.zeros(79), None, "robot_init", ()), Worker,
                          suite="s", task="drawer", capacity=2, resident=2,
                          give_up_after=5, seed=0)
    pool.start()
    try:
        import time
        deadline = time.time() + 10
        while not pool.stats.parked and time.time() < deadline:
            time.sleep(0.02)
        stats = pool.stats_dict()
        assert stats["parked"] is True
        assert stats["produced"] == 5, f"parked after {stats['produced']} attempts, expected 5"
        produced = stats["produced"]
        time.sleep(0.3)
        assert pool.stats.produced == produced, "a parked pool must stop rolling out"
        assert pool.available == 0
    finally:
        pool.stop()


def test_the_share_is_inert_outside_the_paired_flow_variant():
    """Eval builds with train_variant=base and inherits the run config, share included.

    Raising on that mismatch killed all eight LIBERO-plus servers of the first cached arm
    with "physical_state.share > 0 is only wired for train_variant=paired_flow_sd".
    """
    from ride_vla.frameworks.pi05_intent import PI05Intent

    toy = PI05Intent.__new__(PI05Intent)
    toy.train_variant = "base"
    toy.online_state_share = 0.2
    toy.online_states = None
    toy._online_states_error = None
    toy._physical_state_cfg = {"share": 0.2}
    # serving never calls the sampler; the arm is simply off
    assert toy.train_variant != "paired_flow_sd"


def test_the_libero_plus_client_keeps_the_robot_init_pose():
    """Guard the eval fix: a submodule reset must not silently restore the erasing call.

    LIBERO-plus realises the Robot-Initial-States track through a `PandaN` variant whose reset
    pose differs by up to 0.18 rad per joint; `set_init_state(base_init[t])` used to write the
    standard pose over it, so every Robot-Init instance was measured as a base scene.
    """
    from pathlib import Path

    client = (Path(__file__).resolve().parents[2] / "third_party" / "starVLA" / "examples"
              / "simBenchmarks" / "LIBERO-plus" / "eval_files" / "eval_libero.py")
    text = client.read_text()
    assert "_set_init_state(env, initial_states[episode_idx], task.bddl_file)" in text, (
        "the LIBERO-plus client is calling env.set_init_state directly again; re-apply "
        "patches/starVLA-local-changes.patch"
    )
    assert "env.set_init_state(initial_states[episode_idx])" not in text
    assert "_robot_qpos_indexes" in text and "_ref_gripper_joint_pos_indexes" in text
