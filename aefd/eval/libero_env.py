"""LIBERO environment helpers and the current AEFD evaluation settings.

Image preprocessing, robot-state extraction and step budgets follow the OpenPI
LIBERO client. LIBERO-plus init-state handling still needs reference validation;
sharing these utilities alone does not establish benchmark equivalence.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import math
import pathlib

import numpy as np

from aefd.eval.sensors import advance_noise

#: The evaluation stack is pinned so that one variable stays fixed across runs. It is *not* what
#: makes the numbers comparable to the published tables: openpi's own LIBERO client pins
#: robosuite 1.4.1 with mujoco 3.2.3, and replaying one bddl, one init state and 110 identical
#: actions through both stacks diverges by 2.6e-4 in the flattened state and 3/255 in one pixel --
#: i.e. the solver numerics are not the explanation for any score difference. (Measured, after a
#: version of this comment claimed the opposite.) Speed here comes from processes, never a bump.
FROZEN_STACK = {"robosuite": "1.4.0", "mujoco": "2.3.7"}

DUMMY_ACTION = [0.0] * 6 + [-1.0]
#: The official client's seed (openpi ``examples/libero/main.py``).
SEED = 7

ENV_RESOLUTION = 256
RESIZE = 224
NUM_STEPS_WAIT = 10

#: Steps per episode, per suite, counted *after* the settle steps; the environment is built with
#: ``max_steps_for(suite) + NUM_STEPS_WAIT`` so its own horizon cannot expire first.
#:
#: These are the caps openpi's LIBERO client uses and that every published LIBERO number is quoted
#: under (``examples/libero/main.py``: "longest training demo has N steps"). LIBERO-plus is that
#: same client with one trial per instance instead of fifty, so the same table applies: its
#: ``README.md`` states that the only required modification is ``num_trials_per_task`` 50 -> 1, and
#: the hosted harness documents the benchmark as "280 to 520" steps per episode.
#:
#: Raising these is not a neutral change. An episode that runs past the cap is one the reference
#: scores as a failure, so a larger budget makes this client's rates incomparable to the table it
#: exists to check -- in the generous direction, which hides exactly the slowness a policy has.
STEP_BUDGET = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300,
               "libero_10": 520, "libero_90": 400}


def max_steps_for(suite: str) -> int:
    """Steps per episode for one suite, from the benchmark's own table."""
    return STEP_BUDGET[suite]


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
                f"{package} {installed} != {wanted}. The stack is pinned so that a score is "
                "reproducible by this client; changing it silently would make two runs differ for a "
                "reason nobody recorded. It is not needed for comparability with the published "
                "tables -- replaying one state and one action sequence through this stack and "
                "openpi's (robosuite 1.4.1 + mujoco 3.2.3) diverges by 2.6e-4. If you change it, "
                "record the change in protocol.json instead of bypassing this check."
            )


def patch_robosuite_render_context(render_context_cls=None) -> None:
    """Bind each render context's own GL context before every GL operation.

    robosuite 1.4.0 creates an unshared EGL context per environment (``EGL_NO_CONTEXT``), binds it
    only in ``MjRenderContext.__init__`` and ``upload_texture``, and never calls ``make_current``
    in ``render``, ``read_pixels``, ``update_offscreen_size``, ``_set_mujoco_context_and_buffers``,
    or ``__del__``. When multiple environments coexist in one process (``--envs-per-shard > 1``),
    every earlier environment renders through the last environment's EGL context, corrupting frames
    (blank skyboxes, missing fixtures, swapped meshes/textures) whenever environments differ.
    """
    if render_context_cls is None:
        from robosuite.utils.binding_utils import MjRenderContext

        render_context_cls = MjRenderContext
    if getattr(render_context_cls, "_aefd_gl_context_patched", False):
        return

    for method_name in ("render", "read_pixels", "update_offscreen_size",
                        "_set_mujoco_context_and_buffers"):
        original = getattr(render_context_cls, method_name, None)
        if original is None:
            continue

        @functools.wraps(original)
        def bound(self, *args, _orig=original, **kwargs):
            self.gl_ctx.make_current()
            return _orig(self, *args, **kwargs)

        setattr(render_context_cls, method_name, bound)

    original_del = getattr(render_context_cls, "__del__", None)
    if original_del is not None:

        @functools.wraps(original_del)
        def bound_del(self):
            gl_ctx = getattr(self, "gl_ctx", None)
            if gl_ctx is not None and getattr(gl_ctx, "_context", True):
                with contextlib.suppress(Exception):
                    gl_ctx.make_current()
            return original_del(self)

        render_context_cls.__del__ = bound_del

    render_context_cls._aefd_gl_context_patched = True


def can_hold_rgb(env) -> bool:
    """Standard LIBERO and the five LIBERO-plus sensor transforms."""
    return 0 <= getattr(env, "noise", 0) <= 50


@contextlib.contextmanager
def hold_rgb(env):
    """Retain only the unconsumed RGB between decisions. Keep the native sensor clock."""
    sensors = [env.env._observables[k] for k in ("agentview_image", "robot0_eye_in_hand_image")]
    saved = [(s, s._sensor) for s in sensors]
    noise = getattr(env, "noise", 0)
    try:
        if noise:
            env.noise = 0
        for s, original in saved:
            s._sensor = functools.wraps(original)(lambda cache, previous=s._current_observed_value: previous)
        yield
        if noise:
            advance_noise(noise, ENV_RESOLUTION)
    finally:
        if noise:
            env.noise = noise
        for s, original in saved:
            s._sensor = original


@contextlib.contextmanager
def fast_simulation():
    """Reuse compiled XML and accelerate glass blur within a single-threaded shard.

    Both construction and hard reset call MjSim.from_xml_string. The reset must
    rebuild the scene and draw its random values. Only the compiled, pristine
    CPU model is reusable, and each simulator needs its own mutable copy.
    """
    import mujoco
    from libero.libero.envs import env_wrapper
    from robosuite.environments import base

    from aefd.eval.sensors import glass_blur

    original = base.MjSim
    native_glass = getattr(env_wrapper, "glass_blur", None)
    compile_model = functools.lru_cache(maxsize=1)(mujoco.MjModel.from_xml_string)

    class SceneSim(original):
        @classmethod
        def from_xml_string(cls, xml):
            return cls(copy.copy(compile_model(xml)))

    base.MjSim = SceneSim
    try:
        if native_glass is not None:
            env_wrapper.glass_blur = glass_blur
        yield
    finally:
        if native_glass is not None:
            env_wrapper.glass_blur = native_glass
        base.MjSim = original
        compile_model.cache_clear()


def make_env(bddl_file: str | pathlib.Path, seed: int = 7, horizon: int | None = None):
    """``OffScreenRenderEnv`` for one task file, seeded like the official client.

    ``horizon`` is the episode length the environment enforces on itself -- it counts from
    ``reset()``, so it has to cover the settle steps as well (see :data:`STEP_BUDGET`). It is set
    here rather than left at the library's 1000 so the two budgets cannot disagree: when they
    did, an episode that ended on the environment's clock was still one step short on ours, and
    ``env.step`` raised ``executing action in terminated episode`` instead of returning ``done``.

    ``seed`` is the reference client's single seed for every environment
    (``env.seed(args.seed)``); robosuite's ``seed`` is a global ``np.random.seed``, so a per-env
    value is a different random stream for the Sensor-Noise track rather than a different scene.
    """
    check_stack()

    import libero.libero
    from libero.libero.envs import OffScreenRenderEnv

    # Both checkouts provide a top-level ``libero`` package, so the one that gets imported is
    # whichever comes first on PYTHONPATH, while the data directories come from
    # LIBERO_CONFIG_PATH. Point those at different checkouts and nothing complains until an episode
    # asks for a bddl only one of them has -- at which point every shard dies with a
    # FileNotFoundError inside LIBERO's own task map, after the job was queued and the cards
    # allocated. Compare the two roots here, where the answer is still cheap and loud.
    package_root = pathlib.Path(libero.libero.__file__).resolve().parents[2]
    if package_root not in pathlib.Path(bddl_file).resolve().parents:
        raise RuntimeError(
            f"the imported libero package is {package_root} but the bddl is {bddl_file}. "
            "PYTHONPATH and LIBERO_CONFIG_PATH name different checkouts; put the one whose files "
            "this run reads first on PYTHONPATH.")

    patch_robosuite_render_context()
    kwargs = {} if horizon is None else {"horizon": horizon}
    env = OffScreenRenderEnv(bddl_file_name=str(bddl_file),
                             camera_heights=ENV_RESOLUTION, camera_widths=ENV_RESOLUTION, **kwargs)
    env.seed(seed)
    return env


def run_episode(env, policy, *, prompt: str, max_steps: int, replan_steps: int = 5,
                init_state: np.ndarray | None = None, settle: bool = True,
                seed: int | None = SEED) -> tuple[bool, int]:
    """One closed-loop episode: ``(success, steps)``.

    ``init_state`` is a flattened MuJoCo state. ``settle`` runs the official 10-step wait after it.
    ``policy(images, state, prompt)`` returns a chunk of un-normalised actions; the whole chunk is
    executed open-loop before the policy is asked again, which is the official behaviour and also
    what the chunk-length caveat in docs/AEFD.md §7 refers to.
    """
    if seed is not None and hasattr(env, "seed"):
        env.seed(seed)
    obs = env.reset()
    if init_state is not None:
        obs = env.set_init_state(init_state)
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
