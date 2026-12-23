"""LIBERO environment construction, camera transforms and the fixed rollout protocol."""

from __future__ import annotations

import contextlib
import copy
import functools
import os
import pathlib

import numpy as np

from aefd.eval.sensors import advance_noise

FROZEN_STACK = {"robosuite": "1.4.0", "mujoco": "2.3.7"}

DUMMY_ACTION = [0.0] * 6 + [-1.0]
#: The official client's seed (openpi ``examples/libero/main.py``).
SEED = 7

ENV_RESOLUTION = 256
RESIZE = 224
NUM_STEPS_WAIT = 10

# The environment horizon also includes the ten settle actions.
STEP_BUDGET = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def environment(root: pathlib.Path, config_dir: pathlib.Path, pythonpath: str) -> dict:
    """Bind the registry, assets and Python package to the same checkout before LIBERO imports."""
    config_dir.mkdir(parents=True, exist_ok=True)
    inner = root / "libero" / "libero"
    (config_dir / "config.yaml").write_text(
        f"benchmark_root: {inner}\n"
        f"bddl_files: {inner / 'bddl_files'}\n"
        f"init_states: {inner / 'init_files'}\n"
        f"datasets: {inner / 'datasets'}\n"
        f"assets: {inner / 'assets'}\n"
    )
    return {
        "LIBERO_HOME": str(root),
        "LIBERO_CONFIG_PATH": str(config_dir),
        "PYTHONPATH": os.pathsep.join([str(root), pythonpath]).strip(os.pathsep),
    }


def policy_images(obs: dict) -> np.ndarray:
    """Rotate and resize the external and wrist cameras."""
    from openpi_client import image_tools

    frames = []
    keys = ("agentview_image", "robot0_eye_in_hand_image")
    for key in keys:
        rotated = np.ascontiguousarray(obs[key][::-1, ::-1])
        resized = image_tools.convert_to_uint8(image_tools.resize_with_pad(rotated, RESIZE, RESIZE))
        frames.append(np.transpose(resized, (2, 0, 1)))
    return np.stack(frames)


def check_stack() -> None:
    """Keep simulation versions fixed across training data and evaluation."""
    import importlib.metadata

    for package, wanted in FROZEN_STACK.items():
        installed = importlib.metadata.version(package)
        if installed != wanted:
            raise RuntimeError(f"simulation stack is pinned to {package} {wanted}, found {installed}")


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

    for method_name in ("render", "read_pixels", "update_offscreen_size", "_set_mujoco_context_and_buffers"):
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
    observables = getattr(getattr(env, "env", None), "_observables", {})
    return "agentview_image" in observables and 0 <= getattr(env, "noise", 0) <= 50


@contextlib.contextmanager
def hold_rgb(env):
    """Retain only the unconsumed RGB between decisions. Keep the native sensor clock."""
    observables = env.env._observables
    sensors = [observables["agentview_image"]]
    if "robot0_eye_in_hand_image" in observables:
        sensors.append(observables["robot0_eye_in_hand_image"])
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


def make_env(bddl_file: pathlib.Path, *, horizon: int):
    """Each benchmark must load its own Python package and BDDL files from the same checkout."""
    import libero.libero
    from libero.libero.envs import OffScreenRenderEnv

    check_stack()
    package_root = pathlib.Path(libero.libero.__file__).resolve().parents[2]
    if package_root not in bddl_file.resolve().parents:
        raise RuntimeError(f"LIBERO package {package_root} does not own {bddl_file}")
    patch_robosuite_render_context()
    return OffScreenRenderEnv(
        bddl_file_name=str(bddl_file), camera_heights=ENV_RESOLUTION, camera_widths=ENV_RESOLUTION, horizon=horizon
    )
