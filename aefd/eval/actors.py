"""Batch active environments and refill finished slots, with a separate RNG per instance."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from aefd.eval import libero_env
from aefd.recipe import ACTION_DIM, HORIZON

BatchPolicy = Callable[[list[tuple[np.ndarray, np.ndarray, str]]], np.ndarray]


@dataclass
class Actor:
    env: object
    prompt: str
    max_steps: int
    init_state: np.ndarray
    instance: tuple[int, int]
    query_rgb_only: bool = False
    steps: int = 0
    done: bool = False

    @property
    def finished(self) -> bool:
        return self.done or self.steps >= self.max_steps

    def start(self) -> None:
        """Use the benchmark state verbatim, including the robot joints, then settle."""
        self.env.seed(libero_env.SEED)
        self.env.reset()
        self.env.set_init_state(self.init_state)
        for tick in range(libero_env.NUM_STEPS_WAIT):
            self.observation, _, _, _ = self._step(
                libero_env.DUMMY_ACTION, need_rgb=tick + 1 == libero_env.NUM_STEPS_WAIT
            )
        self.sensor_state = np.random.get_state()

    def _step(self, action, *, need_rgb):
        if self.query_rgb_only and not need_rgb:
            with libero_env.hold_rgb(self.env):
                return self.env.step(action)
        return self.env.step(action)

    def query(self) -> tuple[np.ndarray, np.ndarray, str]:
        # An instance receives the same noise irrespective of server batching and scheduling.
        rng = np.random.default_rng((libero_env.SEED, *self.instance, self.steps))
        noise = rng.standard_normal((HORIZON, ACTION_DIM), dtype=np.float32)
        return libero_env.policy_images(self.observation), noise, self.prompt

    def advance(self, chunk: np.ndarray, replan_steps: int) -> None:
        if len(chunk) < replan_steps:
            raise RuntimeError(f"policy returned {len(chunk)} actions, need {replan_steps}")
        np.random.set_state(self.sensor_state)
        for tick, action in enumerate(chunk[:replan_steps], 1):
            self.observation, _, self.done, _ = self._step(action.tolist(), need_rgb=tick == replan_steps)
            self.steps += 1
            if self.finished:
                break
        self.sensor_state = np.random.get_state()


def run_refill_pool(
    factories: Sequence[Callable[[], Actor]], policy: BatchPolicy, *, width: int, replan_steps: int
) -> list[tuple[bool, int]]:
    """Run one batched forward per tick. Return results in task order, regardless of finish order."""
    if width < 1 or replan_steps < 1:
        raise ValueError("width and replan_steps must be positive")
    active: dict[int, Actor] = {}
    results = {}
    next_index = 0
    try:
        while next_index < len(factories) or active:
            while len(active) < width and next_index < len(factories):
                actor = factories[next_index]()
                active[next_index] = actor
                actor.start()
                next_index += 1
            chunks = policy([actor.query() for actor in active.values()])
            if len(chunks) != len(active):
                raise RuntimeError(f"policy returned {len(chunks)} chunks for {len(active)} queries")
            for index, chunk in zip(list(active), chunks, strict=True):
                actor = active[index]
                actor.advance(chunk, replan_steps)
                if actor.finished:
                    results[index] = actor.done, actor.steps
                    active.pop(index).env.close()
    finally:
        for actor in active.values():
            actor.env.close()
    return [results[i] for i in range(len(factories))]
