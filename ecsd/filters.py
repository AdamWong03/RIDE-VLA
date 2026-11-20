"""Acceptance filter for sampled teacher action chunks (docs/ECSD.md §6 interface, §8 Gate B).

The filter answers one question per (state, noise seed): *could this chunk be a sample of the
demonstration's conditional action distribution at this state?* It is the thing that makes the
Gate B numbers mean something -- a teacher that emits ten variations of the same demo and a
teacher that emits one plausible variation plus garbage are indistinguishable in a variance
and identical in a yield report, so the yield and the diversity are reported **after** this
filter and each check's pass count is reported separately.

Teacher chunks are ``(B, K, H, A)`` and the demo chunk is ``(B, H, A)``, both in the q99
normalised space of ``ecsd/data/space.py`` (``A = 7``). Every check is a standalone ``(B, K)``
boolean mask, evaluated over all ``(B, K)`` independently:

======================  ==========================================================================
``check_finite``        every element is a real number
``check_action_range``  the chunk maps into the OSC_POSE command range, unnormalised
``check_demo_compat``   every step's *continuous* command is within a distance threshold of the demo's
``check_phase``         no grasp/release flip that the demo's gripper phase contradicts
======================  ==========================================================================

The first three checks treat the action chunk as what it mostly is, a continuous trajectory; the
fourth treats the gripper as what it is, a binary phase. The distance check therefore measures the
six continuous channels only (``DEMO_DISTANCE_CHANNELS``): the gripper's legitimate motion is a
jump of a full unit, so folding it into the same L2 would make the calibrated threshold a function
of how often the demonstrations grasp rather than of how far a command strayed -- in the Gate B
data it moves the 0.95 quantile by more than an order of magnitude. Its semantics are the phase
check's, and the two together cover all seven channels without double-counting either.

``accept`` returns the conjunction. A non-finite sample can pass ``check_phase`` (``nan > 0.5``
is ``False``, which reads as "closed", a legitimate phase), which is why the counts are per
check and not a funnel: the conjunction rejects it through ``check_finite`` and the phase count
is not allowed to hide that.

No fallbacks, per §6: a missing demo chunk, a wrong shape or an uncalibrated threshold raises at
the caller. There is no default threshold, because a threshold without its measurement is a
magic number.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ecsd.data.space import ACTION_LAYOUT, BINARY_THRESHOLD, DatasetSpace

#: Index of the gripper command in the action layout: ``1.0`` = open in q99 space.
GRIPPER_CHANNEL = ACTION_LAYOUT.index("gripper")

#: Channels the demo-distance check and its calibration measure: the continuous translate and
#: rotate commands. See the module docstring for why the gripper is not one of them.
DEMO_DISTANCE_CHANNELS = np.array([name != "gripper" for name in ACTION_LAYOUT])

#: Unnormalised OSC_POSE command range per channel group. Translation and rotation deltas are
#: commanded as normalised control inputs in ``[-1, 1]``; the gripper is ``-1`` open / ``+1``
#: close with the magnitude ignored by the gripper controller, so ``+/-1`` is its whole legal
#: range too. Measured against the demo distribution: the franka ``action`` block of
#: ``dataset_statistics.json`` holds translate q01/q99 = -0.88/0.94 and rotate q01/q99 =
#: -0.27/0.37, i.e. the demonstrations live inside ``+/-1`` with room to spare, so the bound
#: below rejects a sample that left the command convention rather than a sample that is merely
#: rare.
TRANSLATE_BOUND = 1.0
ROTATE_BOUND = 1.0
GRIPPER_BOUND = 1.0

#: Per-channel bound in the unnormalised convention, broadcast against a ``(..., A)`` action.
ACTION_BOUNDS = np.array(
    [
        TRANSLATE_BOUND if name in ("x", "y", "z")
        else ROTATE_BOUND if name in ("roll", "pitch", "yaw")
        else GRIPPER_BOUND
        for name in ACTION_LAYOUT
    ]
)

#: Which quantile of the demonstration's own consecutive-action step distance becomes the
#: threshold. ``0.95`` keeps the calibration at the tail of the demo distribution rather than at
#: its bulk, so the filter rejects what the demonstrations themselves never do more than 5% of
#: the time; the value travels with the calibration (``DemoCalibration.quantile``) into the
#: report, and ``calibrate_from_demos`` accepts another one.
DEFAULT_DEMO_QUANTILE = 0.95

@dataclass(frozen=True)
class FilterMeta:
    """The batch metadata the filter is allowed to trust.

    ``space`` is the q01/q99 (and gripper convention) block the chunk was normalised with; the
    range check cannot be written without it. The per-row ``meta`` of docs §6 (suite, task,
    episode, frame) is deliberately not part of the filter: row provenance never changes whether
    a chunk is a sample of the state's distribution, and a check that consults it would let a
    dataset detail decide a statistical question.
    """

    space: DatasetSpace


@dataclass(frozen=True)
class DemoCalibration:
    """The demo-compatibility threshold and everything needed to say where it came from.

    ``step_distance_threshold`` is a per-step L2 distance over the six continuous channels in the
    q99 normalised space, measured on the demonstration data itself: ``population`` states exactly
    what was measured, and ``quantile`` / ``steps`` / ``episodes`` / ``median`` make the number
    reproducible instead of magic. A chunk is compatible when its **worst** step is within it,
    i.e. no single step of the chunk is further from the demo's command at that step than the
    demo's own consecutive steps are from each other.
    """

    step_distance_threshold: float
    quantile: float
    episodes: int
    steps: int
    median: float
    population: str
    #: Window length the threshold was measured over; it must equal the horizon the check applies.
    horizon: int = 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "step_distance_threshold": self.step_distance_threshold,
            "quantile": self.quantile,
            "episodes": self.episodes,
            "steps": self.steps,
            "median": self.median,
            "population": self.population,
        }


@dataclass(frozen=True)
class FilterStats:
    """Per-check pass counts over one ``(B, K)`` teacher batch, plus the conjunction."""

    total: int
    finite: int
    action_range: int
    demo_compatibility: int
    phase: int
    accepted: int
    #: Failed range checks per action channel. The aggregate rate says a sample was too wide; this
    #: says which channel, which is the difference between "the teacher is wild" and "the gripper sits
    #: on the controller's bound and any excursion there is one pixel past it".
    out_of_range_by_channel: dict[str, int] = field(default_factory=dict)

    def rates(self) -> dict[str, float]:
        if self.total <= 0:
            raise ValueError("FilterStats.rates on an empty batch")
        return {
            "finite": self.finite / self.total,
            "action_range": self.action_range / self.total,
            "demo_compatibility": self.demo_compatibility / self.total,
            "phase": self.phase / self.total,
            "accepted": self.accepted / self.total,
        }

    def as_dict(self) -> dict[str, Any]:
        return {"total": self.total,
                **{name: getattr(self, name) for name in ("finite", "action_range", "demo_compatibility",
                                                          "phase", "accepted")},
                "rates": self.rates(),
                "out_of_range_by_channel": dict(self.out_of_range_by_channel)}


# --------------------------------------------------------------------------- calibration
def calibrate_from_demos(
    demonstrations: Sequence[np.ndarray], *, quantile: float = DEFAULT_DEMO_QUANTILE, horizon: int = 1
) -> DemoCalibration:
    """Measure the demo-compatibility threshold on the demonstration data itself.

    ``demonstrations`` are the demonstrations' action sequences in the normalised space, one
    ``(T, A)`` array per episode. The measured population is the L2 distance between *consecutive
    demonstrated actions* over the continuous channels, ``||a[t+1] - a[t]||_2``: two chunks one
    control step apart are the only "same state, different legitimate continuation" pair the data
    contains, and their per-step distance is exactly ``||a[t+s+1] - a[t+s]||_2`` for every step
    ``s`` of the horizon. The threshold is the requested quantile of that population.

    ``horizon`` has to be the length the check will be applied over, because
    :func:`check_demo_compat` decides a chunk by its **worst** step. Reading a per-step quantile off
    the per-step distribution and then applying it to a max over ``h`` steps compares two different
    random variables: with ``h = 8`` the chunk-level pass rate is roughly the per-step rate to the
    eighth power, which is how a 0.95-quantile threshold accepted only 16.8% of the teacher's chunks.
    With ``horizon = h`` the population is "the worst step within an h-step chunk" and the quantile
    means what the check means.

    There is no fallback for an empty or too-short population: without demonstrations there is
    nothing to calibrate against, and a threshold invented here would be a magic number wearing
    a dataclass.
    """
    if not 0.0 < float(quantile) < 1.0:
        raise ValueError(f"quantile must be in (0, 1), got {quantile!r}")
    population: list[np.ndarray] = []
    for index, sequence in enumerate(demonstrations):
        values = np.asarray(sequence, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(ACTION_LAYOUT):
            raise ValueError(f"demonstration {index}: expected (T, {len(ACTION_LAYOUT)}), got {values.shape}")
        if values.shape[0] < 2:
            raise ValueError(f"demonstration {index}: needs at least 2 steps to measure a step distance")
        if not np.isfinite(values).all():
            raise ValueError(f"demonstration {index}: non-finite action values")
        per_step = np.linalg.norm(np.diff(values[:, DEMO_DISTANCE_CHANNELS], axis=0), axis=-1)
        if horizon > 1:
            if per_step.size < horizon:
                raise ValueError(f"demonstration {index}: {per_step.size} steps cannot hold a {horizon}-step window")
            per_step = np.lib.stride_tricks.sliding_window_view(per_step, horizon).max(axis=-1)
        population.append(per_step)
    if not population:
        raise ValueError("no demonstrations given: the demo-compatibility threshold cannot be calibrated")
    pooled = np.concatenate(population)
    measured = ("per-step" if horizon == 1 else f"max over {horizon}-step windows")
    return DemoCalibration(
        step_distance_threshold=float(np.quantile(pooled, float(quantile))),
        quantile=float(quantile),
        episodes=len(population),
        steps=int(pooled.size),
        median=float(np.median(pooled)),
        population=(
            f"{measured} L2 between consecutive normalised demonstration actions over the six "
            "continuous channels, ||a[t+1] - a[t]||_2, over every consecutive pair of the "
            "demonstration episodes"
        ),
        horizon=int(horizon),
    )


# --------------------------------------------------------------------------- shapes
@dataclass(frozen=True)
class Shapes:
    """The §6 contract as named fields, so a caller reads ``shapes.horizon`` instead of
    unpacking four values and renaming the ones it does not use."""

    batch: int
    seeds: int
    horizon: int
    width: int


def check_shapes(teacher: np.ndarray, demo: np.ndarray) -> Shapes:
    """Validate the §6 contract. Never repairs a shape."""
    teacher = np.asarray(teacher)
    demo = np.asarray(demo)
    if teacher.ndim != 4:
        raise ValueError(f"teacher chunks must be (B, K, H, A), got {teacher.shape}")
    batch, seeds, horizon, width = teacher.shape
    if width != len(ACTION_LAYOUT):
        raise ValueError(f"teacher actions must be {len(ACTION_LAYOUT)}-wide, got {width}")
    if demo.shape != (batch, horizon, width):
        raise ValueError(f"demo chunks must be {(batch, horizon, width)} for this teacher, got {demo.shape}")
    return Shapes(batch=batch, seeds=seeds, horizon=horizon, width=width)


# --------------------------------------------------------------------------- checks
def check_finite(teacher: np.ndarray) -> np.ndarray:
    """``(B, K)``: every element of the chunk is a real number."""
    value = np.asarray(teacher)
    if value.ndim != 4:
        raise ValueError(f"teacher chunks must be (B, K, H, A), got {value.shape}")
    return np.isfinite(value).all(axis=(-2, -1))


def unnormalise_actions(dataset_actions: np.ndarray, space: DatasetSpace) -> np.ndarray:
    """Inverse of :meth:`DatasetSpace.action`, in openpi's ``Unnormalize`` form.

    ``tests/test_filters.py`` pins the agreement with ``DatasetSpace.action_to_sim``.
    """
    value = np.asarray(dataset_actions, dtype=np.float64)
    if value.shape[-1] != len(ACTION_LAYOUT):
        raise ValueError(f"actions must be {len(ACTION_LAYOUT)}-wide, got {value.shape[-1]}")
    q01 = np.asarray(space.action_q01, dtype=np.float64)
    q99 = np.asarray(space.action_q99, dtype=np.float64)
    channels = q01 != q99
    out = np.array(value, dtype=np.float64, copy=True)
    out[..., channels] = (value[..., channels] + 1.0) / 2.0 * (q99 - q01)[channels] + q01[channels]
    return out


def check_action_range(teacher: np.ndarray, meta: FilterMeta) -> np.ndarray:
    """``(B, K)``: the six continuous channels, unnormalised, are commands the controller can express.

    The gripper is not range-checked, and that is a measured decision rather than a convenience. On
    the 64-state audit every out-of-range rejection was the gripper (233 of 512 samples; the six
    continuous channels 0 of 512): its demonstration sits at the controller's own bound, so the
    teacher's gripper excursions land one step past it. ``OSC_POSE`` clips those to +-1 and behaves
    correctly -- the same checkpoint scores 20/20 through that clip -- so rejecting them threw away
    45% of the teacher's samples, and therefore most of the distillation signal, over a channel
    deployment handles. The gripper is still constrained, by :func:`check_phase`, which is the check
    whose semantics it actually has.
    """
    value = np.asarray(teacher)
    if value.ndim != 4:
        raise ValueError(f"teacher chunks must be (B, K, H, A), got {value.shape}")
    if ACTION_BOUNDS.shape != (value.shape[-1],):
        raise ValueError(f"controller bounds are {ACTION_BOUNDS.shape}-wide, actions are {value.shape[-1]}")
    continuous = np.arange(len(ACTION_LAYOUT)) != GRIPPER_CHANNEL
    sim = unnormalise_actions(value, meta.space)
    return (np.abs(sim[..., continuous]) <= ACTION_BOUNDS[continuous]).all(axis=(-2, -1))


def step_distance(teacher: np.ndarray, demo: np.ndarray) -> np.ndarray:
    """``(B, K, H)`` per-step L2 distance to the demo chunk over the continuous channels."""
    shapes = check_shapes(teacher, demo)
    channels = DEMO_DISTANCE_CHANNELS
    if channels.shape != (shapes.width,):
        raise ValueError(f"the distance channels are {channels.shape}-wide, actions are {shapes.width}")
    delta = np.asarray(teacher, dtype=np.float64) - np.asarray(demo, dtype=np.float64)[:, None]
    distance = np.linalg.norm(delta[..., channels], axis=-1)
    if distance.shape != (shapes.batch, shapes.seeds, shapes.horizon):
        raise ValueError(f"internal: step distance has shape {distance.shape}")
    return distance


def check_demo_compat(teacher: np.ndarray, demo: np.ndarray, calibration: DemoCalibration) -> np.ndarray:
    """``(B, K)``: no step is further from the demo's continuous command than the threshold."""
    if not np.isfinite(calibration.step_distance_threshold) or calibration.step_distance_threshold <= 0.0:
        raise ValueError(
            f"calibration threshold must be finite and positive, got {calibration.step_distance_threshold!r}"
        )
    return step_distance(teacher, demo).max(axis=-1) <= calibration.step_distance_threshold


def gripper_open(actions: np.ndarray) -> np.ndarray:
    """Gripper phase of a chunk: ``True`` where the command opens. Uses the loader's own threshold."""
    value = np.asarray(actions)
    if value.shape[-1] != len(ACTION_LAYOUT):
        raise ValueError(f"actions must be {len(ACTION_LAYOUT)}-wide, got {value.shape[-1]}")
    return value[..., GRIPPER_CHANNEL] > BINARY_THRESHOLD


def check_phase(teacher: np.ndarray, demo: np.ndarray) -> np.ndarray:
    """``(B, K)``: the chunk's gripper phase neither starts nor flips against the demo's.

    The gripper is a phase, not a magnitude, so it is checked as one. The chunk starts in the demo's
    phase -- the two share the physical state, so a chunk whose first command already disagrees is
    not a sample of this state's distribution -- and every flip of the chunk is a flip the demo
    makes on the same transition in the same direction, so a grasp the demonstration performs at
    step 5 cannot appear at step 2 and a release cannot appear where the demo still holds. A
    *missing* flip is deliberately accepted: a chunk that holds longer than the demonstration is a
    later grasp or release, which is a timing difference rather than a contradiction of the demo's
    phase, and rejecting it would reject the whole approach half of every grasp.
    """
    shapes = check_shapes(teacher, demo)
    if shapes.horizon < 2:
        raise ValueError(f"a phase check needs at least 2 steps per chunk, got {shapes.horizon}")
    teacher_open = gripper_open(teacher)
    demo_open = gripper_open(demo)
    teacher_direction = teacher_open[..., 1:].astype(np.int8) - teacher_open[..., :-1].astype(np.int8)
    demo_direction = demo_open[..., 1:].astype(np.int8) - demo_open[..., :-1].astype(np.int8)
    teacher_flip = teacher_direction != 0
    demo_flip = demo_direction != 0
    allowed = demo_flip[:, None, :] & (teacher_direction == demo_direction[:, None, :])
    same_start = teacher_open[..., 0] == demo_open[:, None, 0]
    return same_start & (~teacher_flip | allowed).all(axis=-1)


# --------------------------------------------------------------------------- entry points
def accept_with_stats(
    teacher: np.ndarray, demo: np.ndarray, meta: FilterMeta, *, calibration: DemoCalibration
) -> tuple[np.ndarray, FilterStats]:
    """``(B, K)`` acceptance mask plus the per-check counts that produced it."""
    check_shapes(teacher, demo)
    finite = check_finite(teacher)
    action_range = check_action_range(teacher, meta)
    demo_compatibility = check_demo_compat(teacher, demo, calibration)
    phase = check_phase(teacher, demo)
    accepted = finite & action_range & demo_compatibility & phase
    out_of_range = (np.abs(unnormalise_actions(teacher, meta.space)) > ACTION_BOUNDS).any(axis=-2)
    stats = FilterStats(
        total=int(accepted.size),
        finite=int(finite.sum()),
        action_range=int(action_range.sum()),
        demo_compatibility=int(demo_compatibility.sum()),
        phase=int(phase.sum()),
        accepted=int(accepted.sum()),
        out_of_range_by_channel={
            name: int(out_of_range[..., index].sum()) for index, name in enumerate(ACTION_LAYOUT)
        },
    )
    return accepted, stats


def accept(teacher: np.ndarray, demo: np.ndarray, meta: FilterMeta, *, calibration: DemoCalibration) -> np.ndarray:
    """``(B, K)`` boolean: the conjunction of the four checks of this module."""
    accepted, _ = accept_with_stats(teacher, demo, meta, calibration=calibration)
    return accepted
