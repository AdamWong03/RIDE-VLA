"""The few things certified self-distillation needs from an interactive environment.

Data generation only asks an environment to restore a state, nudge the robot, step, report
success and re-render a state. ``SimAdapter`` is that contract, so another benchmark means
another adapter and nothing else.

``LiberoAdapter`` must match the evaluation client exactly, because the policy is trained on
what this module produces and judged on what the client sends:

* frames are rotated 180 degrees, then resized (bilinear) to the policy's input size. The
  LeRobot training frames are the rotated renders and ``eval_libero.py`` rotates too;
* proprioception is ``eef_pos + axis-angle + gripper_qpos``;
* the policy's gripper output ``{1 open, 0 closed}`` becomes the OSC ``{-1 open, +1 close}``;
* the scene settles for 10 no-op steps first, with the gripper open.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
from PIL import Image

from ride_vla.data.online_demo_generator import DEFAULT_CAMERAS, DUMMY_ACTION, proprio_from_observation
from ride_vla.data.trajectory_retargeter import JointSlot, discover_joint_slots

#: What the evaluation client renders at, before resizing to the policy's input.
RENDER_RESOLUTION = 256
POLICY_RESOLUTION = 224
SETTLE_STEPS = 10
#: Geoms that belong to the robot in robosuite's naming.
ROBOT_GEOM_PREFIXES = ("robot0_", "gripper0_", "mount0_")
#: ``sim.get_state().flatten()`` is ``[time, qpos..., qvel...]``, so a ``qposadr`` or a
#: ``JointSlot.qveladr`` addresses the flattened row one place too early.
FLAT_STATE_OFFSET = 1
#: An object that ends this far from where it was put did not stay there (metres).
OBJECT_SETTLE_TOLERANCE = 0.02


class SimAdapter(Protocol):
    def reset_to(self, state: np.ndarray): ...
    def perturb_robot(self, state: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray: ...
    def perturb_objects(self, state: np.ndarray, rng: np.random.Generator, radius: float) -> np.ndarray: ...
    def step(self, action: np.ndarray): ...
    def is_success(self) -> bool: ...
    def policy_input(self, obs) -> tuple[list[np.ndarray], np.ndarray]: ...
    def get_state(self) -> np.ndarray: ...
    def robot_contacts(self) -> set: ...
    def object_positions(self) -> np.ndarray: ...


def offset_arm_joints(state: np.ndarray, slots: Sequence[JointSlot], rng: np.random.Generator,
                      sigma: float) -> np.ndarray:
    """Add ``U(-sigma, sigma)`` to every arm joint of a flattened state, at rest and within limits."""
    out = np.array(state, dtype=np.float64, copy=True)
    for slot in slots:
        if not (slot.is_robot and slot.kind == "hinge"):
            continue
        address = slot.qposadr + FLAT_STATE_OFFSET
        value = out[address] + rng.uniform(-float(sigma), float(sigma))
        out[address] = np.clip(value, slot.low, slot.high) if slot.high > slot.low else value
        out[slot.qveladr + FLAT_STATE_OFFSET] = 0.0
    return out


def shift_objects(state: np.ndarray, slots: Sequence[JointSlot], rng: np.random.Generator,
                  radius: float) -> np.ndarray:
    """Move every free object horizontally by an independent draw from a disk of ``radius``.

    Drawing the distance uniformly in ``[radius/2, radius]`` keeps a bucket's magnitude
    meaningful: a uniform disk would put many draws close to the original layout.
    """
    out = np.array(state, dtype=np.float64, copy=True)
    for slot in slots:
        if not slot.is_object:
            continue
        angle = rng.uniform(0.0, 2.0 * np.pi)
        distance = rng.uniform(0.5 * float(radius), float(radius))
        address = slot.qposadr + FLAT_STATE_OFFSET
        out[address:address + 2] += distance * np.array([np.cos(angle), np.sin(angle)])
        if slot.qveladr >= 0:
            out[slot.qveladr + FLAT_STATE_OFFSET: slot.qveladr + FLAT_STATE_OFFSET + 6] = 0.0
    return out


def object_positions_in(state: np.ndarray, slots: Sequence[JointSlot]) -> np.ndarray:
    """``(N, 3)`` object positions recorded in a flattened state."""
    rows = [state[slot.qposadr + FLAT_STATE_OFFSET: slot.qposadr + FLAT_STATE_OFFSET + 3]
            for slot in slots if slot.is_object]
    return np.stack(rows) if rows else np.zeros((0, 3))


def to_policy_frame(frame: np.ndarray, size: int = POLICY_RESOLUTION) -> np.ndarray:
    """A raw render -> the image the policy is fed (180 degree rotation, then resize)."""
    # Named axes: `frame[::-1, ::-1]` has been a source of channel flips on batched arrays.
    rotated = np.ascontiguousarray(np.flip(np.asarray(frame, dtype=np.uint8), axis=(0, 1)))
    if rotated.shape[:2] == (size, size):
        return rotated
    return np.asarray(Image.fromarray(rotated).resize((size, size), Image.BILINEAR), dtype=np.uint8)


def policy_gripper_to_sim(value: float) -> float:
    """``{1 open, 0 closed}`` -> OSC ``{-1 open, +1 close}``, thresholded like the eval client."""
    return 1.0 - 2.0 * float(value > 0.5)


class LiberoAdapter:
    """One LIBERO environment, driven the way the evaluation client drives it."""

    def __init__(self, bddl_file: Path, *, seed: int = 0, cameras: Sequence[str] = DEFAULT_CAMERAS,
                 render_resolution: int = RENDER_RESOLUTION, policy_resolution: int = POLICY_RESOLUTION):
        from libero.libero.envs import OffScreenRenderEnv

        self.cameras = tuple(cameras)
        self.policy_resolution = int(policy_resolution)
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_file),
            camera_heights=int(render_resolution),
            camera_widths=int(render_resolution),
        )
        self.env.seed(int(seed))
        self.slots = discover_joint_slots(self.env.sim.model)

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:  # noqa: BLE001 - close is best effort
            pass

    # -- SimAdapter --------------------------------------------------------
    def reset_to(self, state: np.ndarray):
        self.env.reset()
        obs = self.env.set_init_state(np.asarray(state, dtype=np.float64))
        for _ in range(SETTLE_STEPS):
            obs, _, _, _ = self.env.step(DUMMY_ACTION.tolist())
        return obs

    def perturb_robot(self, state: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
        if sigma <= 0:
            return np.array(state, dtype=np.float64, copy=True)
        return offset_arm_joints(state, self.slots, rng, sigma)

    def perturb_objects(self, state: np.ndarray, rng: np.random.Generator, radius: float) -> np.ndarray:
        if radius <= 0:
            return np.array(state, dtype=np.float64, copy=True)
        return shift_objects(state, self.slots, rng, radius)

    def objects_stayed(self, state: np.ndarray, reference: np.ndarray) -> bool:
        """Did the objects come to rest about where ``state`` put them, after settling?

        ``reference`` is the settled position of the unmoved layout: settling always moves
        things a little, and only what goes beyond that means an object collided or fell.
        """
        placed = object_positions_in(state, self.slots)
        current = self.object_positions()
        if not placed.size:
            return True
        natural = reference - object_positions_in(self._base_state, self.slots)
        return bool(np.linalg.norm(current - (placed + natural), axis=1).max() <= OBJECT_SETTLE_TOLERANCE)

    def remember_base(self, state: np.ndarray) -> None:
        self._base_state = np.array(state, dtype=np.float64, copy=True)

    def step(self, action: np.ndarray):
        obs, _, done, _ = self.env.step(np.asarray(action, dtype=np.float64).tolist())
        return obs, bool(done)

    def is_success(self) -> bool:
        return bool(self.env.check_success())

    def policy_input(self, obs) -> tuple[list[np.ndarray], np.ndarray]:
        images = [to_policy_frame(obs[key], self.policy_resolution) for key in self.cameras]
        return images, proprio_from_observation(obs)

    def get_state(self) -> np.ndarray:
        return np.asarray(self.env.get_sim_state(), dtype=np.float64)

    def robot_contacts(self) -> set:
        """Name pairs of every current contact that involves the robot."""
        model, data = self.env.sim.model, self.env.sim.data
        pairs = set()
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            first = str(model.geom_id2name(int(contact.geom1)) or contact.geom1)
            second = str(model.geom_id2name(int(contact.geom2)) or contact.geom2)
            if first.startswith(ROBOT_GEOM_PREFIXES) or second.startswith(ROBOT_GEOM_PREFIXES):
                pairs.add(frozenset((first, second)))
        return pairs

    def object_positions(self) -> np.ndarray:
        """``(N, 3)`` world positions of the free objects, for a coarse failure stage."""
        qpos = np.asarray(self.env.sim.data.qpos, dtype=np.float64)
        rows = [qpos[slot.qposadr: slot.qposadr + 3] for slot in self.slots if slot.is_object]
        return np.stack(rows) if rows else np.zeros((0, 3))

    # -- what re-rendering needs -------------------------------------------
    def scene_camera_pose(self, name: str = "agentview") -> tuple[np.ndarray, np.ndarray]:
        model = self.env.sim.model
        camera = model.camera_name2id(name)
        if int(model.cam_bodyid[camera]) != 0:
            raise ValueError(f"camera {name!r} is not fixed to the world; its pose is not a world pose")
        return np.array(model.cam_pos[camera], dtype=np.float64), np.array(model.cam_quat[camera], dtype=np.float64)

    def workspace_height(self) -> float:
        """Height of the objects, used as the plane the camera orbits around."""
        positions = self.object_positions()
        return float(np.median(positions[:, 2])) if positions.size else 0.9

    def protected_objects(self) -> list[str]:
        names = [getattr(obj, "name", "") for obj in (getattr(self.env.env, "objects", None) or [])]
        return [name for name in names if name]
