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
    #: The same T frames re-rendered from the same states under Level-2 perturbations
    #: (camera / light / scene material). One entry per variant: ``{"images", "perturbation"}``.
    #: A pair of one of these and ``images`` is the invariant of the method -- one physical
    #: state, one action chunk, two observations -- and several variants exist because a
    #: resident episode is resampled many times (§12.4 of the doc): one perturbation per
    #: accepted episode would give the camera axis ~100 distinct draws per rank instead of
    #: ~100 per variant.
    perturbed_variants: list[dict] = field(default_factory=list)
    perturbation: dict | None = None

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


def forward_kinematics_eef(env, states: np.ndarray) -> np.ndarray:
    """``(N, 3)`` end-effector positions for flattened MuJoCo states, without rendering.

    Used to answer "which of the 50 shipped init states is the one this demonstration
    started from?". ``regenerate_obs_from_state`` would answer it too, at the price of two
    camera renders per candidate; this only advances the kinematic tree.
    """
    site = int(env.env.robots[0].eef_site_id)
    out = []
    for state in np.asarray(states, dtype=np.float64):
        env.sim.set_state_from_flattened(state)
        env.sim.forward()
        out.append(np.asarray(env.sim.data.site_xpos[site], dtype=np.float64).copy())
    return np.stack(out)


def pair_init_states_with_references(
    eef: np.ndarray,
    references: Sequence["ReferenceTrajectory"],
    *,
    max_distance: float = 0.06,
) -> list[tuple[int, int]]:
    """Greedy nearest-``eef`` pairing of init states to reference trajectories.

    Every reference is matched to the init state whose end-effector position is closest to
    the reference's first row; a pair further apart than ``max_distance`` is dropped,
    because that demonstration did not start from any state LIBERO ships and no amount of
    tracking will reproduce it. Each init state is used at most once, closest pairs first.

    This replaces drawing the two indices independently. The independent draw is not
    wrong in principle -- the success predicate still filters -- but it spends simulator
    time on pairs that cannot work: measured on ``put the cream cheese in the bowl``, the
    matched init state is 0.6 cm from the reference start and a verbatim replay from it
    succeeds, while the same replay from an arbitrary draw does not.
    """
    if not references or len(eef) == 0:
        return []
    candidates = []
    for ref_index, reference in enumerate(references):
        target = np.asarray(reference.position[0], dtype=np.float64)
        distances = np.linalg.norm(np.asarray(eef, dtype=np.float64) - target[None, :], axis=1)
        for init_index in np.argsort(distances):
            distance = float(distances[init_index])
            if distance > max_distance:
                break
            candidates.append((distance, int(init_index), int(ref_index)))
    candidates.sort()
    pairs: list[tuple[int, int]] = []
    used_init: set[int] = set()
    used_ref: set[int] = set()
    for _distance, init_index, ref_index in candidates:
        if init_index in used_init or ref_index in used_ref:
            continue
        used_init.add(init_index)
        used_ref.add(ref_index)
        pairs.append((init_index, ref_index))
    return pairs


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
        # The position loop is proportional with gain 1 by construction (error / pos_max).
        # Measured on ``put the cream cheese in the bowl``: at gain 1.0 the arm trails the
        # reference by 2.95 cm mean and every rollout misses the grasp; at gain 2.0 the
        # residual is 1.70 cm and the same rollout succeeds. A demo is recorded at ~1.9 cm
        # per step, so an un-gained loop can never catch up to it.
        pos_gain: float = 2.0,
        seed: int = 0,
        approach_steps: int = 25,
        approach_tol: float = 0.005,
        settle_steps: int = 10,
        renderer: object | None = None,
    ):
        from libero.libero.envs import OffScreenRenderEnv

        self.cameras = tuple(cameras)
        self.pos_max = float(pos_max)
        self.ori_max = float(ori_max)
        self.pos_gain = float(pos_gain)
        if self.pos_gain <= 0:
            raise ValueError(f"pos_gain must be > 0, got {pos_gain}")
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
        self.renderer = renderer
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
                np.clip(self.pos_gain * (position - current[0:3]) / self.pos_max, -1.0, 1.0),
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

    def render_pair(self, demo: GeneratedDemo, perturbation) -> dict[str, np.ndarray]:
        """Re-render every recorded frame of ``demo`` under ``perturbation``.

        Runs *after* the episode, from the recorded states: ``regenerate_obs_from_state``
        writes the simulator state, so calling it mid-episode would change where the next
        ``env.step`` starts from. Rendering afterwards cannot — the rollout is over and its
        labels are fixed. Cost is one extra render per frame (2.5 ms for two 256² cameras),
        against the ~5 s the rollout itself takes.
        """
        renderer = getattr(self, "renderer", None)
        if renderer is None:
            raise RuntimeError("render_pair needs a scene renderer; pass renderer= to the worker")
        renderer.apply(perturbation)
        try:
            frames: dict[str, list] = {key: [] for key in renderer.camera_keys}
            for state in demo.states:
                for key, image in renderer.render(state).items():
                    frames.setdefault(key, []).append(image)
        finally:
            renderer.restore()
        return {key: np.stack(value) for key, value in frames.items() if value}


# --------------------------------------------------------------------- the pool
@dataclass
class PoolStats:
    produced: int = 0
    success: int = 0
    failed: int = 0
    errors: int = 0
    last_error: str = ""
    render_pairs: int = 0
    render_errors: int = 0
    refreshed: int = 0
    parked: bool = False
    #: ``source -> [produced, success]``. Per-source yield is the number that decides
    #: whether ``object_layout`` may keep its share of the mix: a source that produces
    #: nothing while the mix claims 10% is a silent fallback to recorded data.
    by_source: dict[str, list[int]] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        return self.success / self.produced if self.produced else 0.0

    def record(self, source: str, success: bool) -> None:
        entry = self.by_source.setdefault(source, [0, 0])
        entry[0] += 1
        if success:
            entry[1] += 1

    def as_dict(self) -> dict:
        return {"produced": self.produced, "success": self.success, "failed": self.failed,
                "errors": self.errors, "success_rate": round(self.success_rate, 4),
                "render_pairs": self.render_pairs, "render_errors": self.render_errors,
                "refreshed": self.refreshed, "parked": self.parked,
                "last_error": self.last_error[:200],
                "by_source": {k: {"produced": v[0], "success": v[1],
                                  "rate": round(v[1] / v[0], 4) if v[0] else 0.0}
                              for k, v in self.by_source.items()}}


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
        perturbation_config: dict | None = None,
        renderer_factory: Callable[[object], object] | None = None,
        resident: int | None = None,
        render_variants: int = 1,
        give_up_after: int = 20,
    ):
        self.spec_factory = spec_factory
        self.worker_factory = worker_factory
        self.suite = suite
        self.task = task
        self.capacity = int(capacity)
        # Successful episodes kept resident and resampled. A rollout costs 1-2 s and yields
        # ~100 frames; handing it out once and dropping it is what made the first
        # physical-state run cost 8.5 s/step instead of 0.75 (measured). Resampling frames
        # from one accepted episode is what §2.5 of the doc describes, and it turns the
        # marginal cost of a generated sample into ~0 once the pool is warm.
        self.resident_capacity = int(resident) if resident else int(capacity)
        self.render_variants = max(1, int(render_variants))
        self.give_up_after = max(1, int(give_up_after))
        self._parked = False
        self._resident: list[GeneratedDemo] = []
        self._replace_cursor = 0
        self.rng = np.random.default_rng(seed)
        self.record_images = record_images
        # A Level-2 re-render (`scene_renderer`) turns each successful episode into a
        # same-state / different-observation pair. Off unless asked for: it costs one extra
        # render per frame and needs the renderer to be built on this process's env.
        self.perturbation_config = perturbation_config
        self.renderer_factory = renderer_factory
        self.stats = PoolStats()
        # Small queue on purpose: it is only a hand-off buffer between the producer and the
        # resident set. A queue as large as the resident set would let the producer hold
        # 2x capacity episodes in memory and keep rolling out long after the pool is
        # satisfied, which is exactly the CPU load that made the first arm 11x slower.
        self._queue: queue.Queue[GeneratedDemo] = queue.Queue(maxsize=max(2, min(self.capacity, 4)))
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
                    self.stats.record(source, False)
                    self.stats.last_error = f"rollout: {type(exc).__name__}: {exc}"
                    continue
                self.stats.record(source, demo.success)
                if demo.success:
                    self.stats.success += 1
                    if self.perturbation_config:
                        self._attach_render_pairs(worker, demo)
                    try:
                        self._queue.put(demo, timeout=1.0)
                    except queue.Full:
                        pass
                else:
                    self.stats.failed += 1
                    # A task whose demonstrations this controller cannot reproduce produces
                    # nothing at all (measured: 0/3 on the articulated-drawer and the long
                    # LIBERO-10 compositions). Left alone it would roll out — and render on
                    # the training GPU's EGL context — for the whole arm while contributing
                    # no samples. Park it and say so.
                    if self.stats.success == 0 and self.stats.produced >= self.give_up_after:
                        self._parked = True
                        self.stats.parked = True
                        LOG.warning(
                            "[state] %s/%s: %d rollouts, 0 accepted -- parking this task. "
                            "The share it was meant to fill falls back to recorded data; "
                            "check tools/check_level1_yield.py for this task.",
                            self.suite, self.task, self.stats.produced,
                        )
                        return
        except Exception as exc:  # noqa: BLE001 - worker construction (EGL, bddl, ...)
            self._error = f"{type(exc).__name__}: {exc}"
            self.stats.errors += 1
            self.stats.last_error = self._error
        finally:
            if worker is not None:
                worker.close()

    # -- consumer ----------------------------------------------------------
    def _attach_render_pairs(self, worker, demo: GeneratedDemo) -> None:
        """Give a successful episode ``render_variants`` perturbed-observation twins.

        A failure here must not cost the episode: an unpaired demo is still valid Level-1
        supervision, and dropping it would turn a rendering problem into a silent loss of the
        whole physical-state share. Variants that did render are kept, so a partial failure
        degrades to fewer variants rather than to none.
        """
        try:
            from ride_vla.data.scene_renderer import sample_perturbation

            if getattr(worker, "renderer", None) is None:
                if self.renderer_factory is None:
                    raise RuntimeError("no renderer_factory; cannot build a render pair")
                worker.renderer = self.renderer_factory(worker)
            for _ in range(max(1, int(self.render_variants))):
                perturbation = sample_perturbation(self.rng, self.perturbation_config)
                images = worker.render_pair(demo, perturbation)
                demo.perturbed_variants.append(
                    {"images": images, "perturbation": perturbation.as_dict()}
                )
                self.stats.render_pairs += 1
            if demo.perturbed_variants:
                demo.perturbation = demo.perturbed_variants[0]["perturbation"]
        except Exception as exc:  # noqa: BLE001 - never lose a good episode over a render
            self.stats.render_errors += 1
            self.stats.last_error = f"render: {type(exc).__name__}: {exc}"

    def _drain(self, *, replace: bool = False) -> None:
        """Move finished episodes from the producer queue into the resident set.

        With ``replace=False`` a full resident set stops the drain, which leaves the queue
        full and the producer blocked: that is the backpressure that keeps the simulators
        from burning CPU next to the training step. Turnover is then driven deliberately by
        :meth:`refresh_one`, once every ``refresh_every`` training steps.
        """
        while True:
            if not replace and len(self._resident) >= self.resident_capacity:
                return
            try:
                demo = self._queue.get_nowait()
            except queue.Empty:
                return
            if len(self._resident) < self.resident_capacity:
                self._resident.append(demo)
            else:
                self._resident[self._replace_cursor % len(self._resident)] = demo
                self._replace_cursor += 1

    def refresh_one(self) -> bool:
        """Replace one resident episode with a newly accepted one, if one is waiting."""
        self._drain(replace=False)
        if len(self._resident) < self.resident_capacity:
            return False
        try:
            demo = self._queue.get_nowait()
        except queue.Empty:
            return False
        self._resident[self._replace_cursor % len(self._resident)] = demo
        self._replace_cursor += 1
        self.stats.refreshed += 1
        return True

    def sample(self, rng: np.random.Generator | None = None) -> GeneratedDemo | None:
        """One successful episode, which may be handed out again and again.

        ``None`` means nothing has been accepted yet, not that the pool is spent: the
        consumer draws a different frame (and, with Level 2 on, a different perturbation
        variant) from the same rollout each time.
        """
        self._drain(replace=False)
        if not self._resident:
            return None
        chooser = rng if rng is not None else self.rng
        return self._resident[int(chooser.integers(0, len(self._resident)))]

    @property
    def available(self) -> int:
        return len(self._resident) + self._queue.qsize()

    def stats_dict(self) -> dict:
        out = self.stats.as_dict()
        out["available"] = self.available
        out["resident"] = len(self._resident)
        out["capacity"] = self.capacity
        if self._error:
            out["fatal"] = self._error
        return out
