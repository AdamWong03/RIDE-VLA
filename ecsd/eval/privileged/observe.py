"""Pair agent-view pixels on a live state. No second simulator is involved at evaluation time."""

from __future__ import annotations

import contextlib
import functools
import gc
import hashlib
import io
import json
import os
import random
from pathlib import Path

import numpy as np

from ecsd.eval import actors, libero_env
from ecsd.eval.privileged.geometry import camera_pose
from ecsd.eval.privileged.manifest import TEXT_STUDIES, seed_for
from ecsd.eval.privileged.sensors import sensor
from ecsd.eval.privileged.setup import camera, digest, open_scene


class ReplayPixelsError(RuntimeError):
    """Only a render differs. No physical, controller, clock or RNG divergence is retried."""


def check_restored(env, before, native, live, render, uid, j, *, limit=1024):
    """Check the original live frame. Validation renders never become policy inputs."""

    def check():
        changed = [
            name for name, a, b in zip(("physics", "controller", "rng"), before, state_keys(env), strict=True) if a != b
        ]
        if camera(env) != native:
            changed.append("camera")
        if changed:
            raise RuntimeError(f"Paired rendering changed {changed} at {uid} replan {j}")

    check()
    repeated = render()
    check()
    if not np.array_equal(repeated, live):
        diff = np.abs(live.astype(np.int16) - repeated)
        changed, maximum = np.count_nonzero(diff), diff.max()
        original, variant = digest(live), digest(repeated)
        for attempt in range(1, limit + 1):
            candidate = render()
            check()
            if np.array_equal(candidate, live):
                msg = f"matched front {uid} {j} {attempt} {changed} {maximum} {variant} {original}\n"
                os.write(1, msg.encode())
                return
        raise ReplayPixelsError(
            f"Restored front RGB mismatch {uid} replan {j} channels={changed} "
            f"max={maximum} live={original} restored={variant}"
        )


def state_keys(env) -> tuple[str, str, str]:
    """Physics (including the object poses), control, and RNG fingerprints for exact-prefix replay."""
    data = env.sim.data._data
    physics = hashlib.sha256()
    for key in (
        "time",
        "qpos",
        "qvel",
        "act",
        "ctrl",
        "qacc_warmstart",
        "mocap_pos",
        "mocap_quat",
        "xpos",
        "xquat",
    ):
        physics.update(np.asarray(getattr(data, key)).tobytes())
    robot = env.robots[0]
    ctrl = hashlib.sha256()
    for obj in (robot.controller, robot.gripper):
        for key, value in sorted(vars(obj).items()):
            if isinstance(value, np.ndarray) and not value.dtype.hasobject:
                ctrl.update(key.encode() + value.tobytes())
            elif isinstance(value, int | float | bool):
                ctrl.update(repr((key, value)).encode())
    rng = np.random.get_state()
    rng_mark = hashlib.sha256(rng[1].tobytes() + repr((rng[2:], random.getstate())).encode()).hexdigest()
    return physics.hexdigest(), ctrl.hexdigest(), rng_mark


def render_nominal(env, reference: dict, render) -> np.ndarray:
    """Only swap the world-fixed camera's *derived* pose for mjv_updateScene.

    Calling sim.forward(), even in a restore block, can renormalise quaternions or affect
    solver history. Use the exact current render state and restore both buffers instead.
    """
    sim = env.sim
    ix = sim.model.camera_name2id("agentview")
    pos = sim.data._data.cam_xpos[ix]
    mat = sim.data._data.cam_xmat[ix]
    old_pos, old_mat = pos.copy(), mat.copy()
    try:
        pos[:] = reference["xpos"]
        mat[:] = reference["xmat"]
        frame = render().copy()
    finally:
        pos[:] = old_pos
        mat[:] = old_mat
    return frame


@contextlib.contextmanager
def hold_rgb(env):
    """Retain only the unconsumed RGB between decisions. Keep the native sensor clock."""
    sensors = [env.env._observables[k] for k in ("agentview_image", "robot0_eye_in_hand_image")]
    saved = [(s, s._sensor) for s in sensors]
    try:
        for s, original in saved:
            s._sensor = functools.wraps(original)(lambda cache, previous=s._current_observed_value: previous)
        yield
    finally:
        for s, original in saved:
            s._sensor = original


def repeat_wrist(env, render, target, uid, j, *, limit=1024):
    """Replay a known raw wrist hash at the original sensor instant without advancing the simulator."""
    first = render()
    observed = digest(first)
    if observed == target:
        return first
    initial = first.copy()
    before = state_keys(env)
    for attempt in range(1, limit + 1):
        frame = render()
        if digest(frame) == target:
            if state_keys(env) != before:
                raise RuntimeError("Wrist rerender changed simulator state")
            d = np.abs(initial.astype(np.int16) - frame)
            msg = f"matched wrist {uid} {j} {attempt} {np.count_nonzero(d)} {d.max()} {observed} {target}\n"
            os.write(1, msg.encode())
            return frame
    # Never approximate a target or substitute saved pixels. The prefix verifier
    # rejects this frame and the usual whole-episode retry limit still applies.
    if state_keys(env) != before:
        raise RuntimeError("Wrist rerender changed simulator state")
    return initial


@contextlib.contextmanager
def capture(env, reference: dict, camera_track: bool, *, uid, extra_view=None, query_rgb=False, wrist_replay=None):
    """Observe at the native camera's substep. The cached RGB predates the end of env.step."""
    saved = {}
    step = env.step
    count = 0

    def paired_step(action):
        nonlocal count
        count += 1
        index = count - libero_env.NUM_STEPS_WAIT
        if query_rgb and index > 0 and index % 5:
            with hold_rgb(env):
                return step(action)
        if index < 0 or index % 5:
            return step(action)
        saved.clear()
        observable = env.env._observables["agentview_image"]
        original = observable._sensor

        @functools.wraps(original)
        def paired_sensor(cache):
            live = original(cache)
            saved.update(step=index, time=float(env.sim.data.time), live=digest(live))
            if camera_track:
                before = state_keys(env)
                native = camera(env)
                saved["clean"] = render_nominal(env, reference, lambda: original(cache.copy()))
                if extra_view:
                    pose = camera_pose(native, reference, extra_view)
                    saved["extra"] = render_nominal(env, pose, lambda: original(cache.copy()))
                check_restored(env, before, native, live, lambda: original(cache.copy()), uid, j)
            return live

        j = index // 5
        wrist = None
        if wrist_replay is not None and j < len(wrist_replay):
            wrist = env.env._observables["robot0_eye_in_hand_image"]
            native_wrist = wrist._sensor

            @functools.wraps(native_wrist)
            def known_wrist(cache):
                return repeat_wrist(env, lambda: native_wrist(cache.copy()), wrist_replay[j], uid, j)

            wrist._sensor = known_wrist
        observable._sensor = paired_sensor
        try:
            return step(action)
        finally:
            observable._sensor = original
            if wrist is not None:
                wrist._sensor = native_wrist

    env.step = paired_step
    try:
        yield saved
    finally:
        del env.step


@contextlib.contextmanager
def episode(
    root: Path, plus: Path, row: dict, metadata: dict, seed: int, *, extra_view=None, query_rgb=False, wrist_hashes=None
):
    suite = row["suite"]
    env_seed = seed_for(seed, row["uid"], "env")
    t = metadata[row["uid"]]
    src = plus / "libero/libero/bddl_files" / suite / t["bddl"]
    ref = json.loads((root / "calibration" / suite / (row["task"] + ".json")).read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        env = open_scene(src, env_seed, suite)
    try:
        if env.noise != row["noise"]:
            raise ValueError((row, env.noise))
        # The wrapper corrupts every step including unqueried images. Take its raw RGB and
        # apply the identical transform only when queried, with its own per-replan seed.
        env.noise = 0
        actor = actors.Actor(env, t["prompt"], libero_env.max_steps_for(suite), np.array(t["state"]), env_seed)
        with capture(
            env,
            ref,
            row["track"] == "camera",
            uid=row["uid"],
            extra_view=extra_view,
            query_rgb=query_rgb,
            wrist_replay=wrist_hashes,
        ) as saved:
            with contextlib.redirect_stdout(io.StringIO()):
                actor.start()
            native = camera(env)
            if native["fovy"] != ref["fovy"] or native["resolution"] != ref["resolution"]:
                raise ValueError("Intrinsics differ")
            moved = native["xpos"] != ref["xpos"] or native["xmat"] != ref["xmat"]
            if moved != (row["track"] == "camera"):
                raise ValueError(("No isolated camera intervention", row, native, ref))
            yield Pair(actor, row, seed, native, ref, saved)
    finally:
        env.close()
        gc.collect()


class Pair:
    def __init__(self, actor, row, seed, native, ref, saved):
        self.actor = actor
        self.row = row
        self.seed = seed
        self.native = native
        self.ref = ref
        self.saved = saved

    def extra_pixels(self, normal):
        """Only the extra camera interventions enter this path."""
        obs = dict(self.actor.observation, agentview_image=self.saved["extra"])
        result = libero_env.policy_images(obs)
        if self.saved["step"] != self.actor.steps or not np.array_equal(result[1], normal[1]):
            raise RuntimeError("Camera intervention changed the wrist or timestamp")
        return result

    def views(self) -> tuple[np.ndarray, np.ndarray, dict]:
        """Return normal and intervened inputs with evidence of isolation, before any new action."""
        actor = self.actor
        env = actor.env
        obs = actor.observation
        wrist = obs["robot0_eye_in_hand_image"]
        live = obs["agentview_image"]
        if self.saved["step"] != actor.steps or digest(live) != self.saved["live"]:
            raise RuntimeError("Unexpected camera sampling time or RGB")
        before = state_keys(env)
        wrist_hash = digest(wrist)
        j = actor.steps // 5
        sensor_seed = seed_for(self.seed, self.row["uid"], "sensor", j)
        if self.row["track"] == "sensor":
            clean = live
            noisy = sensor(live, self.row["noise"], sensor_seed)
        elif self.row["track"] in TEXT_STUDIES:
            noisy = clean = live
        else:
            noisy = live
            clean = self.saved["clean"]
        if state_keys(env) != before or digest(wrist) != wrist_hash or camera(env) != self.native:
            raise RuntimeError("Observation intervention changed the environment")
        perturbed_pixels = libero_env.policy_images(dict(obs, agentview_image=noisy))
        clean_pixels = libero_env.policy_images(dict(obs, agentview_image=clean))
        if not np.array_equal(perturbed_pixels[1], clean_pixels[1]):
            raise RuntimeError("Wrist changed")
        info = {
            "step": actor.steps,
            "time": float(env.sim.data.time),
            "camera_time": self.saved["time"],
            "state": env.get_sim_state().copy(),
            "robot": libero_env.robot_state(obs),
            "physics": before[0],
            "controller": before[1],
            "rng": before[2],
            "clean": digest(clean_pixels),
            "perturbed": digest(perturbed_pixels),
            "wrist": wrist_hash,
            "raw_clean": digest(clean),
            "sensor_seed": sensor_seed,
            "action_seed": seed_for(self.seed, self.row["uid"], "action", j),
        }
        return perturbed_pixels, clean_pixels, info
