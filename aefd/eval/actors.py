"""K environments stepped in lockstep so one policy forward serves K queries.

Why this exists, in numbers measured on this box (RTX A6000, LIBERO-plus, 256 px):

* one ``env.step()`` costs **27 ms** of CPU, of which MuJoCo physics is 0.3 ms, the two 256 px
  renders are 1.7 ms, and the rest is robosuite's controller and bookkeeping;
* one policy query costs **79 ms** for a batch of 8 (10 Euler steps, prefix cached), i.e. ~10 ms
  of GPU per query.

So an episode of ~250 steps is ~6.7 s of CPU against ~3.2 s of GPU, and the GPU is idle most of the
time no matter how the evaluation is arranged: the simulator is the bottleneck and it does not run
on the card.

**This pool does not make an evaluation faster by itself.** K environments stepped round-robin in one
process are still one core of serialised work. A cProfile of 200 ``env.step`` calls attributes
9.1 ms/step to ``mj_forward`` (called 50 times per control step, twice per physics substep), 5.1 ms
to ``mj_step`` (25 substeps), 2.9 ms to ``mjr_readPixels`` for the two cameras, and ~9 ms to
robosuite's own Python (OSC controller, observables, action limits). Batching the policy call does
not parallelise any of it. What the pool buys is that the forward is paid once per tick instead of
once per environment, which matters when the policy is the wider side; when the simulator is, the
speedup has to come from processes, one per core.

Lockstep is deliberate: every environment that needs a chunk at the same tick contributes to the
same batch, so the batch is as wide as K without a queue, a thread or a batching window.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from aefd.eval import libero_env

#: ``policy(batch) -> (B, H, 7)``: one forward over the queries of every environment that needs one.
BatchPolicy = Callable[[list[tuple[np.ndarray, np.ndarray, str]]], np.ndarray]


@dataclass
class Actor:
    """One environment's state inside the pool."""

    env: object
    prompt: str
    max_steps: int
    init_state: np.ndarray | None = None
    seed: int | None = libero_env.SEED
    observation: dict | None = None
    plan: list[np.ndarray] = field(default_factory=list)
    steps: int = 0
    done: bool = False
    query_rgb_only: bool = False

    @property
    def finished(self) -> bool:
        return self.done or self.steps >= self.max_steps

    def start(self) -> None:
        """Reset, apply the instance's recorded state, and run the official settle steps.

        The state is written verbatim, which is what the reference loop does
        (``examples/libero/main.py``: ``env.set_init_state(init_states[0])`` then ten static steps).
        It also settles a question this client got wrong twice: LIBERO-plus carries the
        Robot-Initial-States perturbation in the variant robot class's ``init_qpos``, and the
        benchmark's own state row already contains the joints that go with the instance. Preserving
        the post-reset joints instead -- first from a shifted write, then from the class's declared
        pose -- measured 56.7% and 25.4% on that track where the reference reports 78.8%, so the
        row is applied as it comes.
        """
        if self.seed is not None and hasattr(self.env, "seed"):
            self.env.seed(self.seed)
        obs = self.env.reset()
        self.observation = (self.env.set_init_state(self.init_state)
                            if self.init_state is not None else obs)
        for tick in range(1, libero_env.NUM_STEPS_WAIT + 1):
            self.observation, _, _, _ = self._step(
                libero_env.DUMMY_ACTION, need_rgb=tick == libero_env.NUM_STEPS_WAIT)

    def _step(self, action, *, need_rgb):
        if self.query_rgb_only and not need_rgb:
            with libero_env.hold_rgb(self.env):
                return self.env.step(action)
        return self.env.step(action)

    def query(self) -> tuple[np.ndarray, np.ndarray, str]:
        return (libero_env.policy_images(self.observation),
                libero_env.robot_state(self.observation), self.prompt)

    def advance(self, chunk: np.ndarray, replan_steps: int) -> None:
        """Execute ``replan_steps`` of a fresh chunk; stop early on success or at the cap.

        ``replan_steps=0`` means "the model's whole chunk", which is what the previous arms on
        this benchmark used. openpi's own client re-plans after 5 of a 10-step chunk; LIBERO-plus's
        issue thread reports several points between 5 and the full chunk for pi0, so the number is
        a knob here rather than an assumption, and every result records the value.
        """
        actions = np.asarray(chunk)
        want = replan_steps or len(actions)
        if len(actions) < want:
            raise RuntimeError(f"policy returned {len(actions)} actions, need {want}")
        self.plan = [np.asarray(action) for action in actions[:want]]
        while self.plan and not self.finished:
            try:
                action = self.plan.pop(0).tolist()
                self.observation, _, self.done, _ = self._step(action, need_rgb=not self.plan)
            except ValueError:
                # robosuite refuses to step a terminated episode. The environment's horizon is set
                # from ours (``libero_env.make_env``), so this only fires if the two disagree again
                # -- count it as the episode ending rather than losing the whole unit to a crash.
                self.done = False
                self.steps = self.max_steps
                break
            self.steps += 1
            if self.done:
                break


def run_pool(actors: Sequence[Actor], policy: BatchPolicy, *, replan_steps: int = 0) -> list[tuple[bool, int]]:
    """Run every actor to completion, one batched policy forward per tick."""
    for actor in actors:
        actor.start()
    while not all(actor.finished for actor in actors):
        waiting = [actor for actor in actors if not actor.finished and not actor.plan]
        if waiting:
            chunks = policy([actor.query() for actor in waiting])
            if len(chunks) != len(waiting):
                raise RuntimeError(f"policy returned {len(chunks)} chunks for {len(waiting)} queries")
            for actor, chunk in zip(waiting, chunks, strict=True):
                actor.advance(chunk, replan_steps)
    return [(actor.done, actor.steps) for actor in actors]


def _close_actor(actor: Actor) -> None:
    close = getattr(actor.env, "close", None)
    if close is not None:
        with contextlib.suppress(Exception):
            close()


def run_refill_pool(factories: Sequence[Callable[[], Actor]], policy: BatchPolicy, *,
                    width: int = 1, replan_steps: int = 0) -> list[tuple[bool, int]]:
    """Keep up to ``width`` actors in flight, refilling each freed slot immediately.

    Unlike a fixed barrier of ``width`` actors where 3 fast episodes sit idle while 1 timeout
    episode runs to the step cap (e.g. 520 steps on ``libero_10``), closing each finished
    environment and immediately starting the next task keeps all ``width`` slots saturated with
    zero change to per-episode seeding, settling, or replanning.
    """
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    total = len(factories)
    results: list[tuple[bool, int] | None] = [None] * total
    active: list[tuple[int, Actor]] = []
    next_index = 0

    def fill_slots() -> None:
        nonlocal next_index
        while len(active) < width and next_index < total:
            index = next_index
            next_index += 1
            actor = factories[index]()
            try:
                actor.start()
            except Exception:
                _close_actor(actor)
                raise
            if actor.finished:
                results[index] = (actor.done, actor.steps)
                _close_actor(actor)
            else:
                active.append((index, actor))

    try:
        fill_slots()
        while active:
            waiting = [actor for _, actor in active if not actor.finished and not actor.plan]
            if waiting:
                chunks = policy([actor.query() for actor in waiting])
                if len(chunks) != len(waiting):
                    raise RuntimeError(f"policy returned {len(chunks)} chunks for {len(waiting)} queries")
                for actor, chunk in zip(waiting, chunks, strict=True):
                    actor.advance(chunk, replan_steps)
            still_active: list[tuple[int, Actor]] = []
            for index, actor in active:
                if actor.finished:
                    results[index] = (actor.done, actor.steps)
                    _close_actor(actor)
                else:
                    still_active.append((index, actor))
            active = still_active
            fill_slots()
    finally:
        for _, actor in active:
            _close_actor(actor)
    completed: list[tuple[bool, int]] = []
    for index, result in enumerate(results):
        if result is None:
            raise RuntimeError(f"run_refill_pool finished without a result for task {index}")
        completed.append(result)
    return completed
