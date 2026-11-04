"""Turn a recorded LIBERO episode into new, *valid* physical states and eef targets.

Level 1 of docs/PAIRED_FLOW_SD.md. Two perturbations, both of which change the physics and
therefore need new action labels:

* **robot_init** - move the robot's initial joint configuration inside its limits.
* **object_layout** - move an object's free-joint pose.

Neither needs the original HDF5. What they need is:

* the 79-dim initial state, which LIBERO ships in ``init_files/<suite>/<task>.pruned_init``
  (50 per task, already local, no download);
* the object -> qpos slot mapping, which the MuJoCo model gives by name
  (``cream_cheese_1_joint0`` at ``qposadr=16``, a free joint, so 7 dof);
* the reference end-effector trajectory, which the LeRobot dataset carries as
  ``observation.state[:3]`` (position) and ``[3:6]`` (axis-angle), plus the gripper
  command in ``action[6]``.

What is deliberately *not* here: any claim that replaying a perturbed state reproduces the
original frames. It does not -- the recording it comes from was itself a replay, and it
already diverged from ``init_files`` (``max|init[0] - states[0]|`` measured at 0.25).
A perturbed rollout is a **new** episode, so it has to pass the task's own success check
before it may become a training sample.

Everything in this module is pure numpy and testable without MuJoCo; the model-dependent
part is the thin :func:`discover_joint_slots` adapter.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from ride_vla.data.dataset_space import dataset_gripper_to_sim

#: MuJoCo joint type ids (``mjtJoint``).
JNT_FREE, JNT_BALL, JNT_SLIDE, JNT_HINGE = 0, 1, 2, 3

#: ``observation.state`` layout in the LeRobot LIBERO datasets.
EEF_POS = slice(0, 3)
EEF_AXISANGLE = slice(3, 6)
GRIPPER_QPOS = slice(6, 8)


@dataclass(frozen=True)
class JointSlot:
    """One movable quantity of the scene, addressed inside the flattened state."""

    name: str
    qposadr: int
    kind: str          # "free" | "slide" | "hinge" | "ball"
    low: float = 0.0
    high: float = 0.0
    dof: int = 1
    #: Index of this joint's first velocity inside the flattened state, i.e.
    #: ``nq + jnt_dofadr``. ``-1`` when unknown (a hand-built slot list).
    qveladr: int = -1

    @property
    def is_robot(self) -> bool:
        return self.name.startswith("robot0_joint")

    @property
    def is_object(self) -> bool:
        return self.kind == "free" and not self.is_robot


def discover_joint_slots(model) -> list[JointSlot]:
    """``[JointSlot]`` from a live ``mujoco.MjModel`` (``env.sim.model``)."""
    kinds = {JNT_FREE: "free", JNT_BALL: "ball", JNT_SLIDE: "slide", JNT_HINGE: "hinge"}
    dofs = {JNT_FREE: 7, JNT_BALL: 4, JNT_SLIDE: 1, JNT_HINGE: 1}
    slots = []
    for index in range(model.njnt):
        joint_type = int(model.jnt_type[index])
        low, high = (float(v) for v in model.jnt_range[index])
        slots.append(JointSlot(
            name=str(model.joint_id2name(index)),
            qposadr=int(model.jnt_qposadr[index]),
            kind=kinds[joint_type],
            low=low,
            high=high,
            dof=dofs[joint_type],
            qveladr=int(model.nq) + int(model.jnt_dofadr[index]),
        ))
    return slots


def read_init_states(suite: str, task: str, libero_root: Path) -> np.ndarray:
    """``(N, 79)`` initial states shipped with LIBERO for one task.

    ``init_files`` is in LIBERO's config as ``init_states``; the files are torch pickles
    named ``<task>.pruned_init``. ``libero_10`` prefixes the room and scene number
    (``KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.pruned_init``), so an
    exact-name lookup drops that whole suite; a suffix match resolves both layouts.
    """
    import torch

    directory = Path(libero_root) / "libero" / "libero" / "init_files" / suite
    stem = task.strip().replace(" ", "_")
    path = directory / f"{stem}.pruned_init"
    if not path.is_file() and directory.is_dir():
        matches = sorted(directory.glob(f"*_{stem}.pruned_init"))
        path = matches[0] if matches else path
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing (LIBERO ships one per task)")
    states = torch.load(str(path), weights_only=False)
    array = np.asarray(states, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{path}: expected (N, state_dim), got {array.shape}")
    return array


# ------------------------------------------------------------------ robot init
def robot_init_variants(
    state: np.ndarray,
    slots: Sequence[JointSlot],
    rng: np.random.Generator,
    count: int,
    scale: float = 0.15,
    zero_velocity: bool = True,
) -> np.ndarray:
    """``(count, state_dim)`` states with the robot's arm joints nudged by up to ``scale`` rad.

    Joint limits are respected, and so is the fact that the *rest* of the state (object
    poses, velocities) stays exactly as recorded -- this perturbation changes where the
    arm starts, not what the scene contains.
    """
    robot = [slot for slot in slots if slot.is_robot and slot.kind in ("hinge", "slide")]
    if not robot:
        raise ValueError("no robot joints found in the slot list")
    variants = np.repeat(np.asarray(state, dtype=np.float64)[None], count, axis=0)
    for row in variants:
        for slot in robot:
            value = row[slot.qposadr] + rng.uniform(-scale, scale)
            if slot.kind == "hinge" and slot.high > slot.low:
                value = float(np.clip(value, slot.low, slot.high))
            row[slot.qposadr] = value
            if zero_velocity and 0 <= slot.qveladr < row.shape[0]:
                # A displaced arm still carrying the recorded velocities is a state the
                # simulator never produced; start the rollout from rest.
                row[slot.qveladr] = 0.0
    return variants


# --------------------------------------------------------------- object layout
def object_layout_variants(
    state: np.ndarray,
    slots: Sequence[JointSlot],
    rng: np.random.Generator,
    count: int,
    radius: float = 0.06,
    objects: Iterable[str] | None = None,
    per_variant: int = 1,
) -> list[tuple[np.ndarray, list[str], np.ndarray]]:
    """``[(state, [object names moved])]`` with object free-joint positions displaced.

    Returns ``(state, [object names], total translation)``. The translation is what a
    caller retargets the reference end-effector path by (``T'_ee = T'_O T_O^-1 T_ee``,
    applied to the translation only -- :meth:`ReferenceTrajectory.translated`). Whether
    that is enough is not assumed: the rollout has to succeed.
    """
    wanted = list(objects) if objects is not None else None
    pool = [slot for slot in slots if slot.is_object and (wanted is None or slot.name in wanted)]
    if not pool:
        raise ValueError("no object free joints to move")
    base = np.asarray(state, dtype=np.float64)
    out: list[tuple[np.ndarray, list[str], np.ndarray]] = []
    for _ in range(count):
        variant = base.copy()
        moved = []
        total = np.zeros(3)
        for slot in rng.choice(pool, size=min(per_variant, len(pool)), replace=False):
            direction = rng.normal(size=3)
            norm = np.linalg.norm(direction)
            if norm < 1e-9:
                continue
            offset = direction / norm * rng.uniform(0.0, radius)
            variant[slot.qposadr:slot.qposadr + 3] += offset
            total = total + offset
            moved.append(slot.name)
        out.append((variant, moved, total))
    return out


def object_position(state: np.ndarray, slots: Sequence[JointSlot], name: str) -> np.ndarray:
    for slot in slots:
        if slot.name == name:
            return np.asarray(state[slot.qposadr:slot.qposadr + 3], dtype=np.float64)
    raise KeyError(f"{name} is not a free joint in this scene")


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Quaternion (w, x, y, z) -> axis-angle, as robosuite and the eval harness do it."""
    quat = np.asarray(quat, dtype=np.float64).copy()
    quat[3] = float(np.clip(quat[3], -1.0, 1.0))
    denominator = np.sqrt(max(0.0, 1.0 - quat[3] * quat[3]))
    if np.isclose(denominator, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * np.arccos(quat[3])) / denominator


# ------------------------------------------------------- reference eef targets
@dataclass(frozen=True)
class ReferenceTrajectory:
    """Absolute end-effector targets to track, one row per recorded frame.

    ``gripper`` is in the **simulator** convention (``-1`` open, ``+1`` close), because
    that is what the controller consumes; :func:`reference_trajectory` converts from the
    dataset's ``{0 closed, 1 open}``. A hand-built reference must use the same space --
    passing dataset values straight through commands the fingers closed from the first
    step and no grasp can happen (measured: 0 successes either way round).
    """

    position: np.ndarray      # (T, 3)
    axisangle: np.ndarray     # (T, 3)
    gripper: np.ndarray       # (T,), simulator space: -1 open, +1 close

    def __len__(self) -> int:
        return int(self.position.shape[0])

    def translated(self, delta: np.ndarray) -> "ReferenceTrajectory":
        return ReferenceTrajectory(
            position=self.position + np.asarray(delta, dtype=np.float64)[None, :],
            axisangle=self.axisangle,
            gripper=self.gripper,
        )


def reference_trajectory(observation_state: np.ndarray, action: np.ndarray) -> ReferenceTrajectory:
    """Build the tracking targets from one LeRobot episode.

    ``observation.state`` is the *measured* absolute eef pose (position + axis-angle), which
    is what a controller can be asked to follow; ``action`` is the recorded OSC **delta**
    command (verified: ``action[0]`` is ~1e-2, not a pose), so only its gripper channel is
    used. Using ``action[:3]`` as a position target would command the arm to ~0.05 m.

    The gripper channel is converted from the dataset's ``{0, 1}`` to the controller's
    ``{-1, +1}``. The dataset stores ``1 = open``; OSC_POSE takes ``-1 = open``.
    """
    state = np.asarray(observation_state, dtype=np.float64)
    action = np.asarray(action, dtype=np.float64)
    if state.ndim != 2 or state.shape[1] < 7:
        raise ValueError(f"observation.state must be (T, >=7), got {state.shape}")
    if len(action) != len(state):
        raise ValueError(f"state/action length mismatch: {len(state)} vs {len(action)}")
    gripper = action[:, 6] if action.shape[1] >= 7 else np.zeros(len(state))
    return ReferenceTrajectory(
        position=state[:, EEF_POS],
        axisangle=state[:, EEF_AXISANGLE],
        gripper=np.asarray(dataset_gripper_to_sim(gripper), dtype=np.float64),
    )


def translate_reference(trajectory: ReferenceTrajectory, delta: np.ndarray) -> ReferenceTrajectory:
    return trajectory.translated(delta)
