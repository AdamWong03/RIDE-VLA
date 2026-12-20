"""Re-render one physical state under a changed camera, light or scene material.

The re-render half of a same-state pair (docs/AEFD.md §2). Every perturbation here keeps
the physical state fixed and changes only how it is imaged, so the pair it produces shares
one state and one action chunk by construction — which is the invariant the whole method
rests on (docs/AEFD.md §1: actions are never distilled across different physical states).

Measured on this stack (`libre`/MuJoCo 3.6, 2x256² cameras, one frame each, MAE vs the
unperturbed render on a 0-255 scale). These are 256² numbers; the 224² set the training
pipeline actually renders is in docs/AEFD.md §2 and is the one to quote for a pair:

===================  ==========================  =======
perturbation         knob                         MAE
===================  ==========================  =======
camera +3 cm         ``cam_pos``                 11.7
light intensity x0.6 ``light_diffuse``           16.2
table colour         ``mat_rgba``                34.5
table colour (dark)  ``mat_rgba``                52.7
===================  ==========================  =======

and a full re-render of both cameras costs **2.5 ms**, against a 0.77 s training step.
At 224² one frame is 2.1 ms (docs/AEFD.md §2); both numbers are per step, not per sample.

What is deliberately *not* here: changing a task-relevant object's appearance, or the
region the gripper is about to touch. "Protect the task-relevant region" is not a magnitude
cap — it is knowing which geoms belong to the task, which the environment exposes for free
(`env.env.objects`), so the scene-level knobs below skip them by construction.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

LOG = logging.getLogger(__name__)

#: Categories whose whole point is that they do *not* move anything physical.
#: LIBERO keeps appearance in a handful of shared materials and textures, so "background"
#: and "texture" are the same two knobs (`mat_rgba`, `mat_texid`) -- LIBERO-plus' own
#: taxonomy merges them into one "Background Textures" track, and so does this.
RENDER_CATEGORIES = ("camera", "lighting", "background")

DEFAULT_CONFIG: dict[str, Any] = {
    # Probabilities are over the render categories only; the sampler that mixes these with
    # the image-domain perturbations lives in ride_perturbation.py.
    "category_probs": {"camera": 0.45, "lighting": 0.30, "background": 0.25},
    "severity_probs": {"mild": 0.70, "moderate": 0.30},
    # Camera: metres of translation, radians of rotation applied to the camera's own frame,
    # with an independent random sign on each axis. Wrist camera stays fixed by default
    # because it is rigidly mounted on the gripper and LIBERO-plus only perturbs agentview.
    "camera": {"translation": {"mild": [0.015, 0.04], "moderate": [0.04, 0.08]},
               "rotation": {"mild": [0.015, 0.04], "moderate": [0.04, 0.09]}},
    # Lighting is expressed as a *relative change with a floor*, not as a multiplier range:
    # dimming is the stronger direction (8-24 MAE), while brightening adds gentle exposure
    # variation (~4 MAE) so lighting is not strictly one-sided. Position shift is signed.
    "lighting": {"intensity": {"mild": [0.75, 0.88], "moderate": [0.45, 0.75]},
                 "brighten": {"mild": [1.45, 1.80], "moderate": [1.80, 2.40]},
                 "brighten_prob": 0.25,
                 "shift": {"mild": [0.05, 0.15], "moderate": [0.15, 0.35]}},
    # Background colour modulates material rgba (with signed hue shift) and mixes flattened
    # solid backgrounds with recoloured textured backgrounds (measured ~31-48 MAE).
    "background": {"gain": {"mild": [0.65, 0.80], "moderate": [0.35, 0.65]},
                   "hue_delta": {"mild": [0.05, 0.15], "moderate": [0.15, 0.35]},
                   "flatten_texture_prob": 0.50},
    "seed": None,
}


def choose(rng: np.random.Generator, weights: Mapping[str, float]) -> str:
    labels = list(weights)
    return str(rng.choice(labels, p=np.array([float(weights[x]) for x in labels])))


def uniform(rng, bounds) -> float:
    return float(rng.uniform(float(bounds[0]), float(bounds[1])))


def signed_uniform(rng: np.random.Generator, bounds) -> float:
    sign = -1.0 if rng.random() < 0.5 else 1.0
    return sign * uniform(rng, bounds)


@dataclass
class ScenePerturbation:
    """What to change, and by how much. Applied and reverted around one render."""

    category: str
    severity: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"category": self.category, "severity": self.severity,
                "parameters": self.parameters}


def sample_perturbation(rng: np.random.Generator,
                        config: Mapping[str, Any] | None = None,
                        *,
                        category: str | None = None,
                        severity: str | None = None) -> ScenePerturbation:
    """Draw one Level-2 re-render perturbation (no simulator needed).

    ``category`` / ``severity`` force a draw instead of sampling them, so a caller that has
    already decided (``aefd.data.pairs``) does not have to overwrite ``category_probs`` --
    overriding a probability table merges it, which is how a one-category draw ended up
    summing to 1.55.
    """
    def _merge(dst: dict[str, Any], updates: Mapping[str, Any]) -> None:
        for key, value in updates.items():
            if key in dst and isinstance(dst[key], dict) and isinstance(value, Mapping):
                _merge(dst[key], value)
            elif key in dst:
                dst[key] = value

    cfg = deepcopy(DEFAULT_CONFIG)
    _merge(cfg, config or {})
    category = str(category) if category is not None else choose(rng, cfg["category_probs"])
    severity = str(severity) if severity is not None else choose(rng, cfg["severity_probs"])
    parameters: dict[str, Any] = {}
    if category == "camera":
        parameters = {
            "translation": [signed_uniform(rng, cfg["camera"]["translation"][severity]) for _ in range(3)],
            "rotation": [signed_uniform(rng, cfg["camera"]["rotation"][severity]) for _ in range(3)],
            "jitter_wrist": False,
        }
    elif category == "lighting":
        brighten = rng.random() < float(cfg["lighting"]["brighten_prob"])
        key = "brighten" if brighten else "intensity"
        parameters = {
            "intensity": uniform(rng, cfg["lighting"][key][severity]),
            "shift": [signed_uniform(rng, cfg["lighting"]["shift"][severity]) for _ in range(3)],
        }
    elif category == "background":
        parameters = {
            "gain": uniform(rng, cfg["background"]["gain"][severity]),
            "hue_delta": signed_uniform(rng, cfg["background"]["hue_delta"][severity]),
            "flatten_texture": rng.random() < float(cfg["background"]["flatten_texture_prob"]),
        }
    else:
        raise ValueError(f"unknown render category: {category}")
    return ScenePerturbation(category=category, severity=severity, parameters=parameters)


class LiberoSceneRenderer:
    """Owns one environment and re-renders states with a scene perturbation applied.

    One instance per worker process: MuJoCo and EGL are not thread safe, and the renderer
    mutates ``sim.model``, so the same environment must not be stepped while a
    perturbation is applied.
    """

    def __init__(self, env, *, camera_keys: Sequence[str] = ("agentview", "robot0_eye_in_hand"),
                 protected_objects: Sequence[str] = ()):
        import mujoco

        self.env = env
        self.model = env.sim.model
        self.mujoco = mujoco
        self.camera_keys = tuple(camera_keys)
        self.saved: list[tuple[str, np.ndarray]] = []
        self.camera_ids = {
            camera: index
            for index in range(self.model.ncam)
            for camera in [mujoco.mj_id2name(self.raw, int(mujoco.mjtObj.mjOBJ_CAMERA), index) or ""]
            if camera in camera_keys
        }
        # Geoms of the task's own objects must not change appearance: the instruction names
        # them ("the red mug"), and a colour-shifted mug turns the label into a lie.
        self.protected_geom_ids = self.geoms_of(protected_objects)
        self.background_mat_ids = self.background_materials()
        self.applied: ScenePerturbation | None = None

    # -- introspection -----------------------------------------------------
    @property
    def raw(self):
        return getattr(self.model, "_model", self.model)

    def name(self, obj, index: int) -> str:
        return self.mujoco.mj_id2name(self.raw, int(obj), int(index)) or ""

    def geoms_of(self, objects: Sequence[str]) -> set[int]:
        if not objects:
            return set()
        geoms: set[int] = set()
        for geom in range(self.model.ngeom):
            geom_name = self.name(self.mujoco.mjtObj.mjOBJ_GEOM, geom)
            if any(geom_name == obj or geom_name.startswith(f"{obj}_") for obj in objects):
                geoms.add(geom)
        return geoms

    def background_materials(self) -> list[int]:
        """Material ids used only by geoms that do not belong to a task object."""
        counts: dict[int, int] = {}
        for geom in range(self.model.ngeom):
            material = int(self.model.geom_matid[geom])
            if material < 0 or geom in self.protected_geom_ids:
                continue
            counts[material] = counts.get(material, 0) + 1
        return sorted(counts)

    def describe(self) -> dict:
        return {
            "cameras": sorted(self.camera_ids),
            "protected_geoms": len(self.protected_geom_ids),
            "background_materials": len(self.background_mat_ids),
            "lights": int(self.model.nlight),
        }

    # -- apply / restore ---------------------------------------------------
    def save(self, attribute: str) -> None:
        self.saved.append((attribute, np.array(getattr(self.model, attribute), copy=True)))

    def apply(self, perturbation: ScenePerturbation) -> ScenePerturbation:
        if self.applied is not None:
            raise RuntimeError("a perturbation is already applied; call restore() first")
        self._apply_one(perturbation)
        self.env.sim.forward()
        self.applied = perturbation
        return perturbation

    def apply_scene(self, perturbations: Sequence[ScenePerturbation]) -> list[ScenePerturbation]:
        """Apply several scene perturbations at once (the paired protocol's joint plan).

        Each perturbation saves only its own attributes, so ``restore`` undoes the stack in
        reverse order.  The robot and task objects are still protected: only the shared
        background materials, lights and the agent-view camera are touched.
        """
        if self.applied is not None:
            raise RuntimeError("a perturbation is already applied; call restore() first")
        applied = list(perturbations)
        for perturbation in applied:
            self._apply_one(perturbation)
        self.env.sim.forward()
        self.applied = applied[-1] if applied else None
        return applied

    def apply_camera_pose(self, position: np.ndarray, quaternion: np.ndarray,
                          *, camera: str = "agentview") -> None:
        """Set one camera's absolute world pose and restore it with :meth:`restore`.

        The v3 paired-camera builder computes an absolute target pose from the demo's
        nominal pose; this writes it into the same saved model arrays the relative
        ``camera`` perturbation uses, so one restore path covers both protocols.
        """
        if self.applied is not None:
            raise RuntimeError("a perturbation is already applied; call restore() first")
        cam_id = self.camera_ids.get(camera)
        if cam_id is None:
            raise KeyError(f"camera {camera!r} not in renderer cameras {sorted(self.camera_ids)}")
        position = np.asarray(position, dtype=np.float64)
        quaternion = np.asarray(quaternion, dtype=np.float64)
        if position.shape != (3,) or quaternion.shape != (4,) or not np.isfinite(position).all():
            raise ValueError(f"invalid absolute camera pose: {position} / {quaternion}")
        norm = float(np.linalg.norm(quaternion))
        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError(f"invalid camera quaternion: {quaternion}")
        self.save("cam_pos")
        self.save("cam_quat")
        self.model.cam_pos[cam_id] = position
        self.model.cam_quat[cam_id] = quaternion / norm
        self.env.sim.forward()
        self.applied = ScenePerturbation(
            category="camera", severity="absolute",
            parameters={"camera": camera, "position": position.tolist(),
                        "quat": (quaternion / norm).tolist()},
        )

    set_camera_pose = apply_camera_pose

    def _apply_one(self, perturbation: ScenePerturbation) -> None:
        params = perturbation.parameters
        if perturbation.category == "camera":
            self.save("cam_pos")
            self.save("cam_quat")
            translation = np.asarray(params["translation"], dtype=np.float64)
            rotation = np.asarray(params["rotation"], dtype=np.float64)
            for name, cam_id in self.camera_ids.items():
                if name != "agentview":
                    continue
                self.model.cam_pos[cam_id] = self.model.cam_pos[cam_id] + translation
                self.model.cam_quat[cam_id] = rotate_local(
                    self.model.cam_quat[cam_id], rotation)
        elif perturbation.category == "lighting":
            self.save("light_diffuse")
            self.save("light_pos")
            intensity = float(params["intensity"])
            shift = np.asarray(params["shift"], dtype=np.float64)
            for light in range(self.model.nlight):
                self.model.light_diffuse[light] = np.clip(
                    self.model.light_diffuse[light] * intensity, 0.0, 1.0)
                if light == 0:
                    self.model.light_pos[light] = self.model.light_pos[light] + shift
        elif perturbation.category == "background":
            self.save("mat_rgba")
            gain = float(params["gain"])
            hue_delta = float(params["hue_delta"])
            if params.get("flatten_texture"):
                # A textured material ignores most of its rgba; dropping the texture is what
                # makes the colour change visible at all (measured: MAE 0.4 -> 34.5).
                self.save("mat_texid")
                for material in self.background_mat_ids:
                    self.model.mat_texid[material] = -1
            for material in self.background_mat_ids:
                rgba = np.array(self.model.mat_rgba[material], dtype=np.float64)
                rgb = hue_shift(np.clip(rgba[:3] * gain, 0.0, 1.0), hue_delta)
                self.model.mat_rgba[material] = np.concatenate([rgb, rgba[3:4]])
        else:
            raise ValueError(f"unknown render category: {perturbation.category}")

    def restore(self) -> None:
        for attribute, value in reversed(self.saved):
            setattr(self.model, attribute, value)
        self.saved.clear()
        self.applied = None
        self.env.sim.forward()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.restore()

    # -- render ------------------------------------------------------------
    def observation(self, state: np.ndarray) -> dict:
        """Regenerate camera and robot readings at the same simulator instant."""
        return self.env.regenerate_obs_from_state(np.asarray(state, dtype=np.float64))

    def render(self, state: np.ndarray) -> dict[str, np.ndarray]:
        """Both camera views of ``state`` under whatever perturbation is applied.

        Keys match ``LiberoRolloutWorker.cameras`` (``agentview_image``, ...), i.e. the
        observation keys the recorded frames are stored under -- a pair is only usable if
        the two image sets are addressable by the same key.
        """
        obs = self.observation(state)
        out = {}
        for name in self.camera_keys:
            key = f"{name}_image"
            if key in obs:
                out[key] = np.asarray(obs[key], dtype=np.uint8)
        return out


def rotate_local(quat: np.ndarray, axis_angle: np.ndarray) -> np.ndarray:
    """Left-multiply a MuJoCo (w, x, y, z) quaternion by a small local rotation."""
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
    out = np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])
    return out / max(np.linalg.norm(out), 1e-12)


def hue_shift(rgb: np.ndarray, delta: float) -> np.ndarray:
    """Cheap hue rotation in RGB, used instead of an HSV round trip per material."""
    if abs(delta) < 1e-9:
        return np.asarray(rgb, dtype=np.float64)
    matrix = np.array([
        [np.cos(delta), -np.sin(delta), 0.0],
        [np.sin(delta), np.cos(delta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    return np.clip(np.asarray(rgb, dtype=np.float64) @ matrix.T, 0.0, 1.0)
