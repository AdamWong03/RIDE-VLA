"""LIBERO environment helpers and the current AEFD evaluation settings.

Image preprocessing, robot-state extraction and step budgets follow the OpenPI
LIBERO client. LIBERO-plus init-state handling still needs reference validation;
sharing these utilities alone does not establish benchmark equivalence.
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

#: Steps per episode, counted *after* the settle steps; the environment is built with
#: ``STEP_BUDGET + NUM_STEPS_WAIT`` so its own horizon cannot expire first.
#:
#: One number for every suite, and it is the simulator's own scale:
#: ``OffScreenRenderEnv`` is constructed with ``horizon=1000``
#: (``LIBERO-plus/libero/libero/envs/env_wrapper.py:192``), so the environment ends the episode
#: itself at 1000 and a smaller cap only decides how much of the episode to throw away.
#:
#: This used to be openpi's per-suite table (220/280/300/520/400), which is tuned for standard
#: LIBERO where a policy finishes in 100-200 steps. LIBERO-plus makes every task harder, and the cap
#: was the single largest error in this client: on one suite, the released checkpoint went from
#: 66.4% to 86.7% on the same instances and the same seed by raising the budget from 300 to 750,
#: with the share of failures that ended exactly at the cap dropping from 34% to 13%. The paper's
#: per-track numbers are only reachable with the larger budget, which is what the simulator horizon
#: implies in the first place.
STEP_BUDGET = 1000


#: Plain LIBERO's published protocol caps an episode per suite. These are the budgets its headline
#: numbers are quoted under, so the anchor run uses them: raising them would make this client's
#: standard-LIBERO number incomparable to the table it exists to check.
STANDARD_BUDGET = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300,
                   "libero_10": 520, "libero_90": 400}


def standard_budget(suite: str) -> int:
    return STANDARD_BUDGET[suite]


def max_steps_for(suite: str) -> int:
    """Steps per episode. ``suite`` is accepted for call sites; the budget does not vary by suite."""
    del suite
    return STEP_BUDGET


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


def make_env(bddl_file: str | pathlib.Path, seed: int = 7, horizon: int | None = None):
    """``OffScreenRenderEnv`` for one task file, seeded like the official client.

    ``horizon`` is the episode length the environment enforces on itself -- it counts from
    ``reset()``, so it has to cover the settle steps as well (see :data:`STEP_BUDGET`). It is set
    here rather than left at the library's 1000 so the two budgets cannot disagree: when they
    did, an episode that ended on the environment's clock was still one step short on ours, and
    ``env.step`` raised ``executing action in terminated episode`` instead of returning ``done``.
    """
    check_stack()

    from libero.libero.envs import OffScreenRenderEnv

    kwargs = {} if horizon is None else {"horizon": horizon}
    env = OffScreenRenderEnv(bddl_file_name=str(bddl_file),
                             camera_heights=ENV_RESOLUTION, camera_widths=ENV_RESOLUTION, **kwargs)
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
