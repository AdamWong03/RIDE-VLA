"""Let the frozen teacher attempt perturbed starts, and keep what it completes.

docs/CERTIFIED_SD.md. A perturbed start has no demonstration, so the only labels available
there are the teacher's own actions, and they are believed only if the task's predicate
accepts the finished episode.

Everything here is independent of LIBERO and of the policy's transport: it sees a
``SimAdapter`` and anything with ``act(images, state, instruction, noise_scale)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence

import numpy as np

from ride_vla.data.sim_adapter import SimAdapter, policy_gripper_to_sim

#: Same step budgets as the evaluation client.
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300,
             "libero_10": 520, "libero_90": 400}
#: An object that moved this far (metres) was manipulated, not merely brushed.
OBJECT_MOVED = 0.02


class TeacherPolicy(Protocol):
    def act(self, images: list[np.ndarray], state: np.ndarray, instruction: str,
            noise_scale: float = 1.0) -> np.ndarray:
        """``(T, 7)`` un-normalized actions, gripper as ``{1 open, 0 closed}``."""


@dataclass
class Attempt:
    """One finished rollout, in the shape ``episode_cache.write_episode`` stores."""

    suite: str
    task: str
    source: str
    seed: int
    success: bool
    stage: str
    states: np.ndarray
    proprio: np.ndarray
    actions: np.ndarray
    images: dict[str, np.ndarray]
    perturbed_variants: list = field(default_factory=list)
    certified: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.proprio.shape[0])


def failure_stage(success: bool, gripper_closed: bool, moved: bool) -> str:
    """A coarse reading of how far an episode got. Not a substitute for watching videos."""
    if success:
        return "success"
    if not gripper_closed:
        return "never_closed"
    return "object_moved" if moved else "closed_no_motion"


def rollout(adapter: SimAdapter, policy: TeacherPolicy, *, state: np.ndarray, suite: str, task: str,
            instruction: str, max_steps: int, noise_scale: float = 1.0, seed: int = 0,
            cameras: Sequence[str] = ("agentview_image", "robot0_eye_in_hand_image"),
            record_images: bool = True, obs=None) -> Attempt:
    """Run the teacher from ``state`` with the evaluation client's chunked, open-loop query."""
    if obs is None:
        obs = adapter.reset_to(state)
    start_objects = adapter.object_positions()
    states, proprio, actions = [], [], []
    frames: list[list[np.ndarray]] = [[] for _ in cameras]
    chunk, gripper_closed, done = None, False, False
    for step in range(int(max_steps)):
        images, current = adapter.policy_input(obs)
        if chunk is None or step % len(chunk) == 0:
            chunk = np.asarray(policy.act(images, current, instruction, noise_scale=noise_scale))
        raw = np.asarray(chunk[step % len(chunk)], dtype=np.float64)
        command = np.concatenate([raw[:6], [policy_gripper_to_sim(raw[6])]])
        gripper_closed = gripper_closed or command[6] > 0

        states.append(adapter.get_state())
        proprio.append(current)
        actions.append(command)
        if record_images:
            for store, image in zip(frames, images):
                store.append(image)
        obs, done = adapter.step(command)
        if done:
            break

    success = bool(done or adapter.is_success())
    end_objects = adapter.object_positions()
    moved = bool(end_objects.size and np.linalg.norm(end_objects - start_objects, axis=1).max() > OBJECT_MOVED)
    return Attempt(
        suite=suite,
        task=task,
        source="teacher_rollout",
        seed=int(seed),
        success=success,
        stage=failure_stage(success, gripper_closed, moved),
        states=np.stack(states),
        proprio=np.stack(proprio),
        actions=np.stack(actions),
        images={key: np.stack(store) for key, store in zip(cameras, frames)} if record_images else {},
    )


def attempt_instance(adapter: SimAdapter, policy: TeacherPolicy, *, state: np.ndarray, suite: str, task: str,
                     instruction: str, max_steps: int, repeats: int, taus: Sequence[float],
                     seed: int = 0, record_images: bool = True, exhaustive: bool = False,
                     on_success=None) -> list[Attempt]:
    """All attempts at one start: ``repeats`` tries per noise scale, escalating only on failure.

    A noise scale above the first is reached only when the previous one succeeded nowhere,
    because its point is to reach starts the unmodified teacher cannot. ``exhaustive`` runs
    every scale regardless, which is what the measurement mode wants.

    ``on_success`` runs right after a successful rollout, before anything resets the
    environment. Re-rendering has to happen there: LIBERO's ``reset()`` rebuilds the MuJoCo
    model, so a later render would use a different model from the one that ran the episode.
    """
    attempts: list[Attempt] = []
    for tau in taus:
        batch = []
        for trial in range(int(repeats)):
            item = rollout(adapter, policy, state=state, suite=suite, task=task, instruction=instruction,
                           max_steps=max_steps, noise_scale=float(tau), seed=seed + trial,
                           record_images=record_images)
            if item.success and on_success is not None:
                on_success(item)
            batch.append(item)
        wins = sum(item.success for item in batch)
        for item in batch:
            item.certified = {"tau": float(tau), "wins": int(wins), "repeats": int(repeats)}
        attempts.extend(batch)
        if wins and not exhaustive:
            break
    return attempts


@dataclass
class Bucket:
    task_index: int
    sigma: float
    radius: float
    quota: int
    attempt_cap: int
    successes: int = 0
    attempts: int = 0
    instances: int = 0
    rejected: int = 0

    @property
    def open(self) -> bool:
        return self.successes < self.quota and self.attempts < self.attempt_cap


class BucketPlanner:
    """Fill one bucket per task and magnitude evenly, so easy starts cannot crowd out hard ones.

    A bucket perturbs the arm (``sigma``) or the objects (``radius``), not both: the two axes
    are separate benchmark tracks, and a cross product would multiply the data for no track.
    ``radii`` maps a task to the layout radii it may use.
    """

    def __init__(self, task_indices: Sequence[int], sigmas: Sequence[float], *, quota: int, cap_factor: float,
                 radii: Mapping[int, Sequence[float]] | None = None):
        cap = int(round(quota * cap_factor))
        self.buckets = [Bucket(int(task), float(sigma), 0.0, int(quota), cap)
                        for task in task_indices for sigma in sigmas]
        self.buckets += [Bucket(int(task), 0.0, float(radius), int(quota), cap)
                         for task in task_indices for radius in (radii or {}).get(int(task), ())]

    def next(self) -> Bucket | None:
        """The open bucket furthest from its quota, or ``None`` when all are done or capped."""
        candidates = [bucket for bucket in self.buckets if bucket.open]
        if not candidates:
            return None
        return min(candidates, key=lambda b: (b.successes / max(b.quota, 1), b.attempts))

    def report(self, bucket: Bucket, *, successes: int, attempts: int) -> None:
        bucket.successes += int(successes)
        bucket.attempts += int(attempts)
        bucket.instances += 1

    def summary(self) -> list[dict]:
        return [{"task_index": b.task_index, "sigma": b.sigma, "radius": b.radius, "successes": b.successes,
                 "attempts": b.attempts, "instances": b.instances, "quota": b.quota} for b in self.buckets]
