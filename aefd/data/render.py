"""Non-physical perturbations of the MuJoCo model. Restore all edits after each render."""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScenePerturbation:
    category: str
    severity: str
    parameters: dict


def sample_lighting(rng: np.random.Generator, severity: str) -> ScenePerturbation:
    mild = severity == "mild"
    if rng.random() < 0.25:
        intensity = rng.uniform(1.45, 1.8) if mild else rng.uniform(1.8, 2.4)
    else:
        intensity = rng.uniform(0.75, 0.88) if mild else rng.uniform(0.45, 0.75)
    shift = rng.uniform(*(0.05, 0.15) if mild else (0.15, 0.35), size=3) * rng.choice([-1, 1], 3)
    return ScenePerturbation("lighting", severity, {"intensity": intensity, "shift": shift.tolist()})


def sample_background(rng: np.random.Generator, severity: str) -> ScenePerturbation:
    mild = severity == "mild"
    return ScenePerturbation(
        "background",
        severity,
        {
            "gain": rng.uniform(0.65, 0.80) if mild else rng.uniform(0.35, 0.65),
            "hue_delta": float(rng.choice([-1, 1])) * (rng.uniform(0.05, 0.15) if mild else rng.uniform(0.15, 0.35)),
            "flatten_texture": rng.random() < 0.5,
        },
    )


def background_materials(env) -> np.ndarray:
    """Do not recolor a material used by any task object, fixture or robot body."""
    model = env.sim.model
    names = [obj.name for obj in (*env.env.objects, *env.env.fixtures)]
    prefixes = tuple(f"{name}_" for name in [*names, "robot0", "gripper0", "mount0"])
    protected = set()
    for geom, material in enumerate(model.geom_matid):
        body = model.body_id2name(model.geom_bodyid[geom]) or ""
        name = model.geom_id2name(geom) or ""
        if body.startswith(prefixes) or name.startswith(prefixes):
            protected.add(material)
    return np.array(sorted(set(model.geom_matid) - protected - {-1}), dtype=np.int32)


@contextmanager
def changed(sim, camera: int, materials: np.ndarray, change: ScenePerturbation):
    model, args = sim.model, change.parameters
    if change.category == "camera":
        pos, quat = model.cam_pos[camera], model.cam_quat[camera]
        before = pos.copy(), quat.copy()
        try:
            pos[:] += args["translation"]
            quat[:] = rotate_local(quat, args["rotation"])
            sim.forward()
            yield
        finally:
            pos[:], quat[:] = before
            sim.forward()
    elif change.category == "lighting":
        diffuse, origin = model.light_diffuse.copy(), model.light_pos[0].copy()
        try:
            model.light_diffuse[:] = np.clip(diffuse * args["intensity"], 0, 1)
            model.light_pos[0] += args["shift"]
            sim.forward()
            yield
        finally:
            model.light_diffuse[:], model.light_pos[0] = diffuse, origin
            sim.forward()
    elif change.category == "background":
        rgb = model.mat_rgba[materials, :3]
        textures = model.mat_texid[materials]
        try:
            if args["flatten_texture"]:
                model.mat_texid[materials] = -1
            model.mat_rgba[materials, :3] = hue_shift(rgb * args["gain"], args["hue_delta"])
            yield
        finally:
            model.mat_rgba[materials, :3] = rgb
            model.mat_texid[materials] = textures
    else:
        raise ValueError(f"unknown scene change {change.category}")


def rotate_local(quat: np.ndarray, axis_angle: np.ndarray) -> np.ndarray:
    """Post-multiply a MuJoCo (w, x, y, z) quaternion by a small local rotation."""
    angle = float(np.linalg.norm(axis_angle))
    if angle < 1e-12:
        return np.array(quat, dtype=np.float64, copy=True)
    axis = np.asarray(axis_angle, dtype=np.float64) / angle
    half = angle / 2.0
    delta = np.concatenate([[np.cos(half)], axis * np.sin(half)])
    return quat_mul(np.asarray(quat, dtype=np.float64), delta)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    out = np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )
    return out / max(np.linalg.norm(out), 1e-12)


def hue_shift(rgb: np.ndarray, delta: float) -> np.ndarray:
    """Cheap hue rotation in RGB, used instead of an HSV round trip per material."""
    if abs(delta) < 1e-9:
        return np.asarray(rgb, dtype=np.float64)
    matrix = np.array(
        [
            [np.cos(delta), -np.sin(delta), 0.0],
            [np.sin(delta), np.cos(delta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return np.clip(np.asarray(rgb, dtype=np.float64) @ matrix.T, 0.0, 1.0)
