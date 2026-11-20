"""LIBERO episodes exactly as openpi's ``examples/libero/main.py`` runs them.

Kept identical to the official client wherever the official client defines behaviour: the
180-degree rotation, ``resize_with_pad`` to 224, 10 settle steps of the dummy action, the per-suite
step budgets, ``state = eef pos + axis-angle + gripper qpos``, the model's own chunk executed
open-loop, and the raw action sent to ``env.step`` unchanged. A checkpoint evaluated here sees the
same inputs it would see through the official client, which is what makes a number comparable.

Trimmed from the version this project already ran: no episode recording, no reference frames, no
mid-episode continuation. Those belonged to a different method.
"""

from __future__ import annotations

import math
import pathlib

import numpy as np

#: The evaluation stack is frozen at the versions LIBERO-plus pins, because the numbers this
#: project compares against -- the published table and our own 84.66% baseline -- were produced on
#: them. It is not a preference. robosuite 1.4.0's ``MujocoEnv.step`` runs ``sim.forward()`` inside
#: the 25-substep loop (``environments/base.py:388-392``); robosuite 1.5 removes that by default
#: via ``lite_physics=True``, which is a *different physics trajectory* and therefore different
#: scores. A 1.5.2 upgrade also moves mujoco to >=3.3, whose solver numerics differ from 2.3.7.
#: Speed here comes from processes, which are bit-identical, never from a version bump.
FROZEN_STACK = {"robosuite": "1.4.0", "mujoco": "2.3.7"}

DUMMY_ACTION = [0.0] * 6 + [-1.0]
#: The official client's seed (openpi ``examples/libero/main.py``).
SEED = 7

ENV_RESOLUTION = 256
RESIZE = 224
NUM_STEPS_WAIT = 10

#: Per-suite step budgets, from openpi's LIBERO client.
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300,
             "libero_10": 520, "libero_90": 400}


def max_steps_for(suite: str) -> int:
    return MAX_STEPS[suite]


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """robosuite's ``quat2axisangle``, as copied by openpi."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = float(np.clip(quat[3], -1.0, 1.0))
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def robot_state(obs: dict) -> np.ndarray:
    """The 8 numbers pi05_libero was trained on, from a LIBERO observation."""
    return np.concatenate(
        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
    ).astype(np.float32)


def policy_images(obs: dict) -> np.ndarray:
    """``(2, 3, 224, 224)`` uint8, the §6 camera order and the 180-degree rotation."""
    from openpi_client import image_tools

    frames = []
    for key in ("agentview_image", "robot0_eye_in_hand_image"):
        rotated = np.ascontiguousarray(obs[key][::-1, ::-1])
        resized = image_tools.convert_to_uint8(image_tools.resize_with_pad(rotated, RESIZE, RESIZE))
        frames.append(np.transpose(resized, (2, 0, 1)))
    return np.stack(frames)


def check_stack() -> None:
    """Refuse to score on a stack whose numbers would not be comparable. Called before any episode."""
    import importlib.metadata

    for package, wanted in FROZEN_STACK.items():
        installed = importlib.metadata.version(package)
        if installed != wanted:
            raise RuntimeError(
                f"{package} {installed} != {wanted}. The evaluation stack is frozen to the versions "
                "LIBERO-plus pins: robosuite 1.4.0 forwards inside its substep loop and 1.5 removes "
                "that by default, and mujoco 3.x changes the solver numerics, so either upgrade "
                "produces scores that are not comparable to the published table or to this "
                "project's own baseline. Use processes for speed; do not bump the stack."
            )


def make_env(bddl_file: str | pathlib.Path, seed: int = 7):
    """``OffScreenRenderEnv`` for one task file, seeded like the official client."""
    check_stack()

    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(bddl_file_name=str(bddl_file),
                             camera_heights=ENV_RESOLUTION, camera_widths=ENV_RESOLUTION)
    env.seed(seed)
    return env


def run_episode(env, policy, *, prompt: str, max_steps: int, replan_steps: int = 5,
                init_state: np.ndarray | None = None, settle: bool = True) -> tuple[bool, int]:
    """One closed-loop episode: ``(success, steps)``.

    ``init_state`` is a flattened MuJoCo state. ``settle`` runs the official 10-step wait after it.
    ``policy(images, state, prompt)`` returns a chunk of un-normalised actions; the whole chunk is
    executed open-loop before the policy is asked again, which is the official behaviour and also
    what the chunk-length caveat in docs/ECSD.md §7 refers to.
    """
    env.reset()
    obs = env.set_init_state(init_state) if init_state is not None else env.reset()
    if settle:
        for _ in range(NUM_STEPS_WAIT):
            obs, _, _, _ = env.step(DUMMY_ACTION)

    plan: list[np.ndarray] = []
    steps = 0
    done = False
    while steps < max_steps:
        if not plan:
            chunk = policy(policy_images(obs), robot_state(obs), str(prompt))
            actions = np.asarray(chunk)
            if len(actions) < replan_steps:
                raise RuntimeError(f"policy returned {len(actions)} actions, need {replan_steps}")
            plan = [np.asarray(action) for action in actions[:replan_steps]]
        obs, _, done, _ = env.step(plan.pop(0).tolist())
        steps += 1
        if done:
            break
    return bool(done), steps
