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

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ecsd.eval import libero_env

#: ``policy(batch) -> (B, H, 7)``: one forward over the queries of every environment that needs one.
BatchPolicy = Callable[[list[tuple[np.ndarray, np.ndarray, str]]], np.ndarray]


@dataclass
class Actor:
    """One environment's state inside the pool."""

    env: object
    prompt: str
    max_steps: int
    init_state: np.ndarray | None = None
    preserve_robot_pose: bool = False
    observation: dict | None = None
    plan: list[np.ndarray] = field(default_factory=list)
    steps: int = 0
    done: bool = False

    @property
    def finished(self) -> bool:
        return self.done or self.steps >= self.max_steps

    def start(self) -> None:
        """Reset, apply the init state, and run the official settle steps.

        ``preserve_robot_pose`` is for the Robot-Initial-States track: the variant lives in a
        registered robot class, and writing the benchmark's row over it would erase the very
        perturbation the instance is testing. The joints are taken *after* the reset, which is where
        the variant's pose comes from.
        """
        # LIBERO-plus's Sensor-Noise track draws motion-blur angles and blur permutations from the
        # global numpy RNG while the episode runs, and the official client seeds it once at start.
        # Seeding per episode makes a unit reproduce whatever order the queue hands it in.
        np.random.seed(libero_env.SEED)
        self.env.reset()
        state = self.init_state
        if state is not None and self.preserve_robot_pose:
            state = np.array(state, dtype=np.float64, copy=True)
            state[:9] = np.asarray(self.env.get_sim_state(), dtype=np.float64)[:9]
        self.observation = (self.env.set_init_state(state)
                            if state is not None else self.env.reset())
        for _ in range(libero_env.NUM_STEPS_WAIT):
            self.observation, _, _, _ = self.env.step(libero_env.DUMMY_ACTION)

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
                self.observation, _, self.done, _ = self.env.step(self.plan.pop(0).tolist())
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
