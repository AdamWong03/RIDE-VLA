"""LIBERO episodes exactly as openpi's ``examples/libero/main.py`` runs them, plus recording.

Kept identical to the official client wherever the official client defines behaviour:
180-degree rotation, ``resize_with_pad`` to 224, 10 settle steps of the dummy action, the
per-suite step budgets, state = eef pos + axis-angle + gripper qpos, replan every 5 steps,
the raw action (gripper +-1) sent to ``env.step`` unchanged. A checkpoint evaluated here and
with the official client sees the same inputs.

numpy, ``libero`` and ``openpi_client`` only: this runs in LIBERO's environment.
"""
from __future__ import annotations

import collections
import math
import pathlib
from dataclasses import dataclass, field
from typing import Callable, Tuple

import numpy as np

DUMMY_ACTION = [0.0] * 6 + [-1.0]
ENV_RESOLUTION = 256
RESIZE = 224
NUM_STEPS_WAIT = 10
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


def max_steps_for(suite: str) -> int:
    for name, steps in MAX_STEPS.items():
        if suite == name or suite.startswith(name):
            return steps
    raise ValueError(f"no step budget for suite {suite!r}")


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """robosuite's ``quat2axisangle``, as copied by openpi."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = float(np.clip(quat[3], -1.0, 1.0))
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def robot_state(obs: dict) -> np.ndarray:
    return np.concatenate(
        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
    ).astype(np.float32)


def policy_images(obs: dict) -> tuple[np.ndarray, np.ndarray]:
    from openpi_client import image_tools

    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, RESIZE, RESIZE))
    wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, RESIZE, RESIZE))
    return img, wrist


def make_env(task, seed: int):
    """``OffScreenRenderEnv`` for one LIBERO task, seeded like the official client."""
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=ENV_RESOLUTION, camera_widths=ENV_RESOLUTION)
    env.seed(seed)  # the official client notes this affects object positions even with a fixed init state
    return env


def suite_tasks(suite: str):
    """``(task_suite, n_tasks)`` from LIBERO's (or LIBERO-plus's) benchmark registry."""
    from libero.libero import benchmark

    task_suite = benchmark.get_benchmark_dict()[suite]()
    return task_suite, task_suite.n_tasks


@dataclass
class EpisodeRecord:
    """What one episode produced. Arrays are per policy query."""

    success: bool = False
    steps: int = 0
    base: list = field(default_factory=list)
    wrist: list = field(default_factory=list)
    state: list = field(default_factory=list)
    step: list = field(default_factory=list)
    sim: list = field(default_factory=list)
    noise: list = field(default_factory=list)
    path: list = field(default_factory=list)
    chunk: list = field(default_factory=list)
    executed: list = field(default_factory=list)
    ref_index: list = field(default_factory=list)
    times: np.ndarray | None = None

    def arrays(self) -> dict[str, np.ndarray]:
        out = {
            "base": np.stack(self.base).astype(np.uint8),
            "wrist": np.stack(self.wrist).astype(np.uint8),
            "state": np.stack(self.state).astype(np.float32),
            "step": np.asarray(self.step, dtype=np.int32),
            "sim": np.stack(self.sim).astype(np.float64),
            "executed": np.stack(self.executed).astype(np.float32),
            "ref_index": np.asarray(self.ref_index, dtype=np.int32),
        }
        if self.path:
            out["noise"] = np.stack(self.noise).astype(np.float32)
            out["path"] = np.stack(self.path).astype(np.float16)
            out["chunk"] = np.stack(self.chunk).astype(np.float32)
            out["times"] = np.asarray(self.times, dtype=np.float32)
        return out


ReferenceFn = Callable[[np.ndarray, int], Tuple[np.ndarray, int]]


def run_episode(env, client, *, prompt: str, init_state: np.ndarray | None = None, max_steps: int,
                replan_steps: int = 5, record: bool = False, record_path: bool = False,
                reference: ReferenceFn | None = None, start_step: int = 0, settle: bool = True,
                seed: int | None = None) -> EpisodeRecord:
    """One closed-loop episode.

    ``init_state`` is a flattened MuJoCo state. For a fresh episode it is one of LIBERO's
    initial states and ``settle`` runs the official 10-step wait; for a continuation (the
    rescue probe) it is a state saved mid-episode, ``settle=False`` and ``start_step`` is the
    step it was saved at, so the remaining budget matches the original episode's.
    ``reference(state, step)`` returns the teacher's privileged frame; ``None`` is the student.
    """
    env.reset()
    obs = env.set_init_state(init_state) if init_state is not None else env.reset()
    if settle:
        for _ in range(NUM_STEPS_WAIT):
            obs, _, _, _ = env.step(DUMMY_ACTION)

    rng = np.random.default_rng(seed)
    out = EpisodeRecord()
    plan: collections.deque = collections.deque()
    t = int(start_step)
    done = False
    while t < max_steps:
        if not plan:
            img, wrist = policy_images(obs)
            state = robot_state(obs)
            element = {"observation/image": img, "observation/wrist_image": wrist,
                       "observation/state": state, "prompt": str(prompt)}
            ref_index = -1
            if reference is not None:
                frame, ref_index = reference(state, t)
                element["observation/reference"] = np.asarray(frame, dtype=np.uint8)
            if record_path:
                element["record_path"] = True
                if seed is not None:
                    element["noise_seed"] = int(rng.integers(2**31 - 1))
            result = client.infer(element)
            chunk = np.asarray(result["actions"])
            if len(chunk) < replan_steps:
                raise RuntimeError(f"policy returned {len(chunk)} actions, need {replan_steps}")
            executed = chunk[:replan_steps]
            plan.extend(executed)
            if record:
                out.base.append(img)
                out.wrist.append(wrist)
                out.state.append(state)
                out.step.append(t)
                out.sim.append(np.asarray(env.sim.get_state().flatten()))
                out.executed.append(np.asarray(executed, dtype=np.float32))
                out.ref_index.append(ref_index)
                if record_path:
                    out.noise.append(result["noise"])
                    out.path.append(result["path"])
                    out.chunk.append(result["chunk"])
                    out.times = np.asarray(result["times"])
        action = plan.popleft()
        obs, _, done, _ = env.step(np.asarray(action).tolist())
        t += 1
        if done:
            break
    out.success = bool(done)
    out.steps = t
    return out
