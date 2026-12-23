"""Batched rollouts, reset order and per-environment OpenGL state."""

from __future__ import annotations

import numpy as np
import pytest

from aefd.eval.actors import Actor, run_refill_pool


class FakeEnv:
    """A step counter that reports success at ``succeed_at``."""

    def __init__(self, succeed_at: int | None = None) -> None:
        self.succeed_at = succeed_at
        self.steps = 0
        self.settled = 0

    def observation(self) -> dict:
        return {
            "robot0_eef_pos": np.zeros(3),
            "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "robot0_gripper_qpos": np.zeros(2),
            "agentview_image": np.zeros((8, 8, 3), np.uint8),
            "robot0_eye_in_hand_image": np.zeros((8, 8, 3), np.uint8),
        }

    def reset(self):
        self.steps = 0
        return self.observation()

    def seed(self, value):
        pass

    def close(self):
        pass

    def set_init_state(self, state):
        return self.observation()

    def step(self, action):
        self.steps += 1
        done = self.succeed_at is not None and self.steps >= self.succeed_at
        return self.observation(), 0.0, done, {}


def actor_for_test(env, prompt, max_steps, instance=(0, 0)):
    return Actor(env, prompt, max_steps, np.zeros(1), instance)


def run_pool(actors, policy, *, replan_steps):
    factories = [lambda actor=actor: actor for actor in actors]
    return run_refill_pool(factories, policy, width=len(actors), replan_steps=replan_steps)


def policy_recording(batch_sizes: list[int]):
    def policy(queries):
        batch_sizes.append(len(queries))
        return np.zeros((len(queries), 8, 7), dtype=np.float32)

    return policy


def test_every_environment_that_needs_a_chunk_shares_one_forward():
    sizes: list[int] = []
    actors = [actor_for_test(env=FakeEnv(), prompt=f"task {i}", max_steps=20) for i in range(3)]
    run_pool(actors, policy_recording(sizes), replan_steps=5)
    assert sizes[0] == 3, "the first tick must batch all three"
    assert all(size <= 3 for size in sizes)


def test_an_environment_that_finishes_leaves_the_batch():
    sizes: list[int] = []
    actors = [
        actor_for_test(env=FakeEnv(succeed_at=2), prompt="a", max_steps=50),
        actor_for_test(env=FakeEnv(), prompt="b", max_steps=50),
    ]
    results = run_pool(actors, policy_recording(sizes), replan_steps=5)
    assert results[0][0] is True
    assert sizes[0] == 2
    assert sizes[-1] == 1


def test_a_plan_is_executed_before_the_next_query():
    sizes: list[int] = []
    actor = actor_for_test(env=FakeEnv(), prompt="a", max_steps=10)
    run_pool([actor], policy_recording(sizes), replan_steps=5)
    assert actor.steps == 10
    assert sizes == [1, 1]


def test_the_step_cap_ends_an_episode_without_a_success():
    actor = actor_for_test(env=FakeEnv(), prompt="a", max_steps=7)
    results = run_pool([actor], policy_recording([]), replan_steps=5)
    assert results == [(False, 7)]


def test_a_short_chunk_is_an_error_not_a_silent_short_execution():
    actor = actor_for_test(env=FakeEnv(), prompt="a", max_steps=10)

    def short(queries):
        return np.zeros((len(queries), 2, 7), dtype=np.float32)

    with pytest.raises(RuntimeError, match="need 5"):
        run_pool([actor], short, replan_steps=5)


def test_the_evaluation_stack_is_frozen(monkeypatch):
    import importlib.metadata

    from aefd.eval import libero_env

    libero_env.check_stack()

    real = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.5.2" if name == "robosuite" else real(name))
    with pytest.raises(RuntimeError, match="stack is pinned"):
        libero_env.check_stack()


def test_rollout_noise_is_independent_of_server_order_and_unique_by_decision():
    first, second = (actor_for_test(FakeEnv(), "task", 15, instance=(17, i)) for i in (1, 2))
    first.start()
    second.start()
    original = first.query()[1]
    assert not np.array_equal(original, second.query()[1])
    np.testing.assert_array_equal(first.query()[1], original)
    first.advance(np.zeros((10, 7)), 5)
    assert not np.array_equal(first.query()[1], original)


def test_run_unit_builds_one_environment_per_instance():
    from aefd.eval.libero_plus import Task, run_unit

    tasks = [Task("libero_goal", i, "Camera Viewpoints", f"{i}.bddl", f"do {i}", np.zeros(1)) for i in range(5)]
    built, closed, sizes = [], [], []

    class Env(FakeEnv):
        def __init__(self, path, **_):
            super().__init__(succeed_at=12)
            self.path = str(path)
            built.append(self.path)

        def close(self):
            closed.append(self.path)

    rows = run_unit(tasks, policy_recording(sizes), suite="libero_goal", width=2, make_env=Env)
    assert built == [task.bddl for task in tasks]
    assert closed == built
    assert sizes == [2, 2, 1]
    assert rows["Camera Viewpoints"] == {"total_count": 5, "success_count": 5}


def test_patch_robosuite_render_context_binds_gl_context_before_every_gl_call():
    """Multi-env rendering inside one process requires binding each env's own EGL context."""
    from aefd.eval.libero_env import patch_robosuite_render_context

    events: list[tuple[str, str]] = []

    class FakeGLCtx:
        def __init__(self, name: str, active: bool = True) -> None:
            self.name = name
            self._context = object() if active else None

        def make_current(self) -> None:
            events.append((self.name, "make_current"))

    class FakeRenderContext:
        def __init__(self, name: str, active: bool = True) -> None:
            self.gl_ctx = FakeGLCtx(name, active=active)

        def render(self, w: int, h: int) -> str:
            events.append((self.gl_ctx.name, "render"))
            return f"{w}x{h}"

        def read_pixels(self, w: int, h: int) -> str:
            events.append((self.gl_ctx.name, "read_pixels"))
            return "rgb"

        def update_offscreen_size(self, w: int, h: int) -> None:
            events.append((self.gl_ctx.name, "update_offscreen_size"))

        def _set_mujoco_context_and_buffers(self) -> None:
            events.append((self.gl_ctx.name, "_set_mujoco_context_and_buffers"))

        def __del__(self) -> None:
            events.append((self.gl_ctx.name, "__del__"))

    patch_robosuite_render_context(FakeRenderContext)
    patch_robosuite_render_context(FakeRenderContext)  # idempotent: must not double-wrap

    ctx = FakeRenderContext("env0")
    assert ctx.render(256, 256) == "256x256"
    assert ctx.read_pixels(256, 256) == "rgb"
    ctx.update_offscreen_size(256, 256)
    ctx._set_mujoco_context_and_buffers()
    ctx.__del__()

    assert events == [
        ("env0", "make_current"),
        ("env0", "render"),
        ("env0", "make_current"),
        ("env0", "read_pixels"),
        ("env0", "make_current"),
        ("env0", "update_offscreen_size"),
        ("env0", "make_current"),
        ("env0", "_set_mujoco_context_and_buffers"),
        ("env0", "make_current"),
        ("env0", "__del__"),
    ]

    events.clear()
    freed = FakeRenderContext("env1", active=False)
    freed.__del__()
    assert events == [("env1", "__del__")]


def test_actor_start_seeds_each_environment_before_reset():
    """Lockstep pools must seed each env immediately before its own reset."""
    calls: list[tuple[int, str]] = []

    class SeededEnv(FakeEnv):
        def __init__(self, idx: int) -> None:
            super().__init__(succeed_at=1)
            self.idx = idx

        def seed(self, value: int) -> None:
            calls.append((self.idx, f"seed:{value}"))

        def reset(self):
            calls.append((self.idx, "reset"))
            return super().reset()

    actors = [actor_for_test(env=SeededEnv(i), prompt=f"t{i}", max_steps=5) for i in range(3)]
    run_pool(actors, policy_recording([]), replan_steps=5)
    assert calls == [
        (0, "seed:7"),
        (0, "reset"),
        (1, "seed:7"),
        (1, "reset"),
        (2, "seed:7"),
        (2, "reset"),
    ]


def test_refill_pool_immediately_replaces_finished_envs_and_preserves_order():
    """Fast tasks free their slot and pull in the next task instead of waiting for a slow straggler."""
    events: list[str] = []
    batch_sizes: list[int] = []

    class TrackingEnv(FakeEnv):
        def __init__(self, idx: int, succeed_at: int | None) -> None:
            super().__init__(succeed_at=succeed_at)
            self.idx = idx

        def close(self) -> None:
            events.append(f"close:{self.idx}")

    def make_factory(idx: int, succeed_at: int | None, max_steps: int):
        def factory():
            events.append(f"build:{idx}")
            return actor_for_test(env=TrackingEnv(idx, succeed_at), prompt=f"t{idx}", max_steps=max_steps)

        return factory

    # Width 2: task 0 finishes after 2 policy steps (10 settle + 2), while task 1 runs for 20 steps;
    # task 2 must start immediately after task 0 closes (before task 1 closes) and share GPU ticks.
    factories = [
        make_factory(0, succeed_at=12, max_steps=20),
        make_factory(1, succeed_at=None, max_steps=20),
        make_factory(2, succeed_at=12, max_steps=20),
    ]
    results = run_refill_pool(factories, policy_recording(batch_sizes), width=2, replan_steps=5)

    assert results == [(True, 2), (False, 20), (True, 2)]
    assert events.index("close:0") < events.index("build:2") < events.index("close:1")
    assert all(f"close:{i}" in events for i in range(3))
    # Tick 1 batches tasks (0, 1); tick 2 must batch (1, 2) once slot 0 refills
    assert batch_sizes[0] == 2
    assert batch_sizes[1] == 2


def test_server_window_dispatches_early_once_target_batch_is_reached():
    """Once pending queries reach TARGET_BATCH, the server does not stall for the rest of BATCH_WINDOW_S."""
    from aefd.eval.cluster import TARGET_BATCH, Server

    server = Server(policy=None, shards=4)
    server.clients = {object(): 0.0 for _ in range(4)}
    server.pending = [(object(), [()] * TARGET_BATCH)]

    def fail_if_waited(*_args, **_kwargs):
        raise AssertionError("window() should return immediately when TARGET_BATCH is already queued")

    server.selector.select = fail_if_waited
    try:
        server.window()
    finally:
        server.selector.close()
