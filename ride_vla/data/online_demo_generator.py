"""Execute perturbed LIBERO states in MuJoCo and keep only the ones that succeed.

Level 1 of docs/PAIRED_FLOW_SD.md. A perturbed initial state (robot joints or an object's
pose) is only a *training problem* once something solves it: the action labels have to come
from a rollout that actually accomplished the task. So every candidate is executed, checked
with the task's own predicate, and thrown away otherwise -- a failed rollout is never turned
into supervision.

Tracking instead of replaying: the reference end-effector path comes from the original
episode's ``observation.state`` (absolute position + axis-angle), and each step commands the
OSC delta that closes the gap to it. Replaying the recorded delta actions from a *different*
start would diverge immediately; tracking keeps the demonstration's intent while the new
initial state is honoured.

The pool is filled by a background thread. MuJoCo and EGL are not thread safe, so the
producer thread owns the environments and the consumer only ever sees finished numpy
arrays -- a rollout takes tens to hundreds of simulator steps and must never sit inside a
training step.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ride_vla.data.trajectory_retargeter import ReferenceTrajectory

LOG = logging.getLogger(__name__)

DEFAULT_CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")

#: No motion, gripper open: LIBERO's own "wait for the objects to fall" action.
DUMMY_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])


@dataclass
class GeneratedDemo:
    """One successful rollout: a new physical trajectory with its own labels."""

    suite: str
    task: str
    source: str                    # "robot_init" | "object_layout"
    states: np.ndarray             # (T, state_dim) flattened MuJoCo states
    actions: np.ndarray            # (T, 7) commands actually sent to the controller
    proprio: np.ndarray            # (T, 8) eef pos + axis-angle + gripper qpos
    images: dict[str, np.ndarray]  # camera key -> (T, H, W, 3) uint8
    success: bool
    seed: int
    moved: tuple[str, ...] = ()
    steps: int = 0

    @property
    def length(self) -> int:
        return int(self.states.shape[0])


def orientation_delta(current_quat: np.ndarray, goal_axisangle: np.ndarray) -> np.ndarray:
    """World-frame axis-angle taking the current eef orientation to ``goal_axisangle``.

    robosuite's OSC applies the orientation command as a rotation of the *current* matrix
    (``set_goal_orientation(scaled_delta[3:], self.ee_ori_mat, ...)``), not as a subtraction
    of two axis-angle vectors -- and axis-angle is discontinuous near pi, which LIBERO's
    wrist sits right next to (measured |aa| = 3.14). Subtracting them directly makes the
    orientation error explode and drags the position loop with it: measured tracking error
    0.128 m mean / 0.417 m max, every rollout failing while a verbatim delta replay from the
    same state succeeds.
    """
    from robosuite.utils import transform_utils as T

    current = T.quat2mat(np.asarray(current_quat, dtype=np.float64))
    goal = T.quat2mat(T.axisangle2quat(np.asarray(goal_axisangle, dtype=np.float64)))
    return T.quat2axisangle(T.mat2quat(goal @ current.T))


def proprio_from_observation(obs: dict) -> np.ndarray:
    """The 8-dim ``observation.state`` the policy was trained on."""
    from ride_vla.data.trajectory_retargeter import _quat2axisangle

    return np.concatenate([
        np.asarray(obs["robot0_eef_pos"], dtype=np.float64),
        _quat2axisangle(np.asarray(obs["robot0_eef_quat"], dtype=np.float64)),
        np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64),
    ])


class LiberoRolloutWorker:
    """Owns one LIBERO environment and executes reference trajectories in it."""

    def __init__(
        self,
        bddl_file: Path,
        *,
        resolution: int = 256,
        cameras: Sequence[str] = DEFAULT_CAMERAS,
        pos_max: float = 0.05,
        ori_max: float = 0.5,
        seed: int = 0,
        approach_steps: int = 25,
        approach_tol: float = 0.005,
        settle_steps: int = 10,
    ):
        from libero.libero.envs import OffScreenRenderEnv

        self.cameras = tuple(cameras)
        self.pos_max = float(pos_max)
        self.ori_max = float(ori_max)
        # A perturbed initial arm is not on the reference path. docs/PAIRED_FLOW_SD.md
        # §2.3: connect the new state to the reference trajectory *first*, then track it.
        # Without this phase the arm spends the whole episode catching up and the grasp
        # never happens (measured: 0/8 robot-init rollouts succeeded).
        self.approach_steps = int(approach_steps)
        self.approach_tol = float(approach_tol)
        # LIBERO's `init_files` states are recorded *before* the scene settles, while a
        # reference trajectory starts after it. LIBERO's own eval harness waits
        # (`num_steps_wait`) "because the simulator drops objects and we need to wait for
        # them to fall"; without that, tracking a post-settle path from a pre-settle state
        # misses the grasp every time (measured 0/6).
        self.settle_steps = int(settle_steps)
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_file),
            camera_heights=resolution,
            camera_widths=resolution,
        )
        self.env.seed(int(seed))

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:  # noqa: BLE001 - close is best effort
            pass

    def rollout(
        self,
        init_state: np.ndarray,
        reference: ReferenceTrajectory,
        *,
        suite: str,
        task: str,
        source: str,
        seed: int = 0,
        moved: Sequence[str] = (),
        record_images: bool = True,
    ) -> GeneratedDemo:
        """Track ``reference`` from ``init_state``; return what actually happened."""
        self.env.reset()
        obs = self.env.regenerate_obs_from_state(np.asarray(init_state, dtype=np.float64))

        states, actions, proprio = [], [], []
        images: dict[str, list] = {key: [] for key in self.cameras}
        last = len(reference) - 1

        def track(position, axisangle, gripper) -> None:
            current = proprio_from_observation(obs)
            return np.concatenate([
                np.clip((position - current[0:3]) / self.pos_max, -1.0, 1.0),
                np.clip(orientation_delta(obs["robot0_eef_quat"], axisangle) / self.ori_max, -1.0, 1.0),
                [np.clip(gripper, -1.0, 1.0)],
            ])

        # 0) let the scene settle, exactly as the eval harness does
        for _ in range(self.settle_steps):
            obs, _, done, _ = self.env.step(DUMMY_ACTION)
            if done:
                break

        # 1) connect: drive the end effector onto the reference start, no reference advance
        for _ in range(self.approach_steps):
            current = proprio_from_observation(obs)
            if np.linalg.norm(reference.position[0] - current[0:3]) <= self.approach_tol:
                break
            obs, _, done, _ = self.env.step(
                track(reference.position[0], reference.axisangle[0], reference.gripper[0])
            )
            if done:
                break
        for step in range(len(reference)):
            current = proprio_from_observation(obs)
            # Aim at the NEXT reference pose: the recorded command at t is what produces
            # the pose at t+1, so tracking ref[t] from a pose that already sits at ref[t]
            # commands ~0 and the arm never moves. Measured: that lag alone turns every
            # rollout into a failure while a verbatim delta replay succeeds.
            goal = min(step + 1, last)
            delta = track(reference.position[goal], reference.axisangle[goal], reference.gripper[step])
            states.append(np.asarray(self.env.get_sim_state(), dtype=np.float64))
            proprio.append(current)
            actions.append(delta)
            if record_images:
                for key in self.cameras:
                    images[key].append(np.asarray(obs[key], dtype=np.uint8))
            obs, _, done, _ = self.env.step(delta)
            if done:
                break

        success = bool(self.env.check_success())
        return GeneratedDemo(
            suite=suite,
            task=task,
            source=source,
            states=np.stack(states),
            actions=np.stack(actions),
            proprio=np.stack(proprio),
            images={key: np.stack(value) for key, value in images.items()} if record_images else {},
            success=success,
            seed=int(seed),
            moved=tuple(moved),
            steps=len(states),
        )


# --------------------------------------------------------------------- the pool
@dataclass
class PoolStats:
    produced: int = 0
    success: int = 0
    failed: int = 0
    errors: int = 0
    last_error: str = ""

    @property
    def success_rate(self) -> float:
        return self.success / self.produced if self.produced else 0.0

    def as_dict(self) -> dict:
        return {"produced": self.produced, "success": self.success, "failed": self.failed,
                "errors": self.errors, "success_rate": round(self.success_rate, 4),
                "last_error": self.last_error[:200]}


class OnlineDemoPool:
    """Bounded pool of successful generated demos, refilled by a background thread.

    ``spec_factory`` returns one candidate ``(init_state, reference, source, moved)`` per
    call; the pool executes it, keeps it if the task succeeded, and otherwise counts the
    failure. Failures are *not* silently dropped from the statistics: a pool that cannot
    produce is the difference between "the state axis is trained" and "the config says it
    is", and that difference has burned this project before.
    """

    def __init__(
        self,
        spec_factory: Callable[[np.random.Generator], tuple],
        worker_factory: Callable[[], LiberoRolloutWorker],
        *,
        suite: str,
        task: str,
        capacity: int = 32,
        seed: int = 0,
        record_images: bool = True,
    ):
        self.spec_factory = spec_factory
        self.worker_factory = worker_factory
        self.suite = suite
        self.task = task
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(seed)
        self.record_images = record_images
        self.stats = PoolStats()
        self._queue: queue.Queue[GeneratedDemo] = queue.Queue(maxsize=self.capacity)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: str = ""

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> "OnlineDemoPool":
        if self._thread is not None:
            return self
        self._thread = threading.Thread(target=self._run, name=f"pool-{self.task[:20]}", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # -- producer ----------------------------------------------------------
    def _run(self) -> None:
        worker = None
        try:
            worker = self.worker_factory()
            while not self._stop.is_set():
                if self._queue.full():
                    time.sleep(0.05)
                    continue
                try:
                    init_state, reference, source, moved = self.spec_factory(self.rng)
                except Exception as exc:  # noqa: BLE001 - a bad spec must not kill the pool
                    self.stats.errors += 1
                    self.stats.last_error = f"spec: {type(exc).__name__}: {exc}"
                    time.sleep(0.2)
                    continue
                self.stats.produced += 1
                try:
                    demo = worker.rollout(
                        init_state, reference,
                        suite=self.suite, task=self.task, source=source,
                        seed=int(self.rng.integers(0, 2**31 - 1)),
                        moved=moved, record_images=self.record_images,
                    )
                except Exception as exc:  # noqa: BLE001
                    self.stats.errors += 1
                    self.stats.last_error = f"rollout: {type(exc).__name__}: {exc}"
                    continue
                if demo.success:
                    self.stats.success += 1
                    try:
                        self._queue.put(demo, timeout=1.0)
                    except queue.Full:
                        pass
                else:
                    self.stats.failed += 1
        except Exception as exc:  # noqa: BLE001 - worker construction (EGL, bddl, ...)
            self._error = f"{type(exc).__name__}: {exc}"
            self.stats.errors += 1
            self.stats.last_error = self._error
        finally:
            if worker is not None:
                worker.close()

    # -- consumer ----------------------------------------------------------
    def sample(self, rng: np.random.Generator | None = None) -> GeneratedDemo | None:
        """One successful demo, or ``None`` when the pool is empty right now."""
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    @property
    def available(self) -> int:
        return self._queue.qsize()

    def stats_dict(self) -> dict:
        out = self.stats.as_dict()
        out["available"] = self.available
        out["capacity"] = self.capacity
        if self._error:
            out["fatal"] = self._error
        return out
