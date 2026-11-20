"""Gate B: the teacher action-distribution audit, and the stop rule of docs/ECSD.md §9.

Gate B runs before Gate A because it needs no new data and it has a kill condition (§8). It asks
one question: *is the teacher's conditional action distribution at a state a distribution, or is
it the demonstration plus noise?* If the latter, distilling it transfers nothing and §9 spends no
compute on Stage D.

The protocol (§8):

* K noise seeds per state, sampled in **one** batched forward over ``B*K`` rows (§4.2, §6) --
  never K sequential calls, which would make the seeds differ by batch statistics as well.
* across-seed variance per dimension;
* the variance of the within-chunk temporal structure (jerk), reported separately from the
  across-seed spread -- noise and a different action pattern have the *same* variance and
  different jerk, so variance alone cannot answer the question;
* demo compatibility, post-filter yield and diversity before/after filtering, all through
  ``filters.py``;
* the negative control ``a_noise = a_star + eps`` with the teacher's own per-dimension across-seed
  sigma, then the identical filter;
* clean closed-loop success when a success-rate callback is supplied, otherwise an explicit
  skipped row (this module owns no simulator and no eval client -- docs §5).

The decision (:func:`decide`) is the §9 stop rule as a boolean. It is spelled out in
``DECISION_RULE`` and has to be, because the obvious statistic does not work: the control's
magnitude *is* the teacher's, so level variance and mean pairwise diversity are equal by
construction under either hypothesis. What a control built from iid noise cannot reproduce is the
temporal shape, whose scale-free signature is the jerk gain
``var_across_seeds(third time difference) / var_across_seeds(level)``: iid jitter scores
``JERK_GAIN_IID = 20 = 1 + 9 + 9 + 1`` (the third-difference stencil), while a set of coherent
alternative chunks scores near zero. The test is a one-sided paired sign-flip permutation test
over states, so it needs no distributional assumption and no tuned margin.

Exit codes of the CLI: ``0`` -- the hypothesis survives Gate B, continue; ``1`` -- the §9 stop
condition fired, do not spend compute; ``2`` -- the audit could not run (bad input, missing
checkpoint).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ecsd.data.space import ACTION_LAYOUT, DatasetSpace
from ecsd.filters import (
    DEFAULT_DEMO_QUANTILE,
    DEMO_DISTANCE_CHANNELS,
    DemoCalibration,
    FilterMeta,
    accept_with_stats,
    calibrate_from_demos,
)

#: Third time difference ``a[t] - 3a[t+1] + 3a[t+2] - a[t+3]``. Any sign convention gives the
#: same variance; this one matches the usual backward-looking jerk stencil.
JERK_STENCIL = (1.0, -3.0, 3.0, -1.0)

#: Variance gain of the stencil above on iid samples: ``1^2 + 3^2 + 3^2 + 1^2 = 20``. It is the
#: number that makes "variance cannot separate jitter from pattern, jerk can" quantitative: a
#: teacher whose accepted samples are the demo plus iid jitter of *any* matched magnitude scores
#: 20, and the matched control scores 20 too, so the paired difference is zero.
JERK_GAIN_IID = 20.0

#: One-sided level of the §9 test. A kill condition that fires on a coin flip is not a gate.
ALPHA = 0.05

#: Sign-flip permutations when the exact enumeration is too large (``2**states``).
PERMUTATION_SAMPLES = 20_000

#: ``2**N`` sign patterns are enumerated exactly up to this many states; past it, Monte-Carlo.
EXACT_SIGN_FLIP_MAX_STATES = 16

#: Fewer paired states than this cannot separate a structured teacher from jitter at any alpha
#: that respects ALPHA; the decision then kills, because §9 says no compute is spent on doubt.
MIN_PAIRED_STATES = 4

DECISION_RULE = (
    "docs/ECSD.md §9. The distribution-distillation hypothesis is false unless the post-filter "
    "teacher samples are distinguishable from `a_star + eps`, where eps is iid Gaussian with the "
    "teacher's own per-dimension across-seed sigma and the identical filter is applied. That "
    "control matches the teacher's magnitude by construction, so level variance and mean pairwise "
    "diversity cannot carry the test; the scale-free temporal signature can. Statistic, per state: "
    "jerk gain = var_across_seeds(third time difference) / var_across_seeds(level), where iid "
    "jitter gives JERK_GAIN_IID = 20 and coherent alternative chunks give ~0. Test: one-sided "
    "paired sign-flip permutation test of (control gain - teacher gain) > 0 over states. "
    "continue_distillation = (p_value < alpha). Fewer than MIN_PAIRED_STATES paired states -> kill."
)

#: Cache camera keys (``ecsd/data/render.py`` writes ``LiberoRolloutWorker.cameras`` names) in the
#: order docs §6 fixes: agentview, then the wrist view.
CACHE_CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")

#: The model's three image slots (§6: the third is padded and masked off for LIBERO, and
#: ``ecsd.flow`` trims it).
MODEL_IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")

#: Training config whose architecture the teacher checkpoint was built from.
TEACHER_CONFIG = "pi05_libero"


# --------------------------------------------------------------------------- statistics
def jerk(chunks: np.ndarray) -> np.ndarray:
    """Third difference along the time axis: ``(..., H, A) -> (..., H - 3, A)``."""
    value = np.asarray(chunks, dtype=np.float64)
    width = len(JERK_STENCIL)
    if value.ndim < 2:
        raise ValueError(f"chunks must have (time, action) trailing axes, got {value.shape}")
    if value.shape[-2] < width:
        raise ValueError(f"jerk needs at least {width} steps, got {value.shape[-2]}")
    steps = value.shape[-2] - width + 1
    out = np.zeros((*value.shape[:-2], steps, value.shape[-1]), dtype=np.float64)
    for position, weight in enumerate(JERK_STENCIL):
        out += weight * value[..., position:position + steps, :]
    return out


def require_chunks(chunks: np.ndarray, *, minimum_seeds: int = 2) -> np.ndarray:
    value = np.asarray(chunks, dtype=np.float64)
    if value.ndim != 4:
        raise ValueError(f"chunks must be (B, K, H, A), got {value.shape}")
    if value.shape[1] < minimum_seeds:
        raise ValueError(f"need at least {minimum_seeds} seeds to measure a spread, got {value.shape[1]}")
    return value


def across_seed_variance(chunks: np.ndarray) -> np.ndarray:
    """``(B, H, A)`` variance over the K seeds of each state/step/dimension (``ddof=1``)."""
    return require_chunks(chunks).var(axis=1, ddof=1)


def variance_per_dim(chunks: np.ndarray) -> np.ndarray:
    """``(A,)`` across-seed variance per action dimension, averaged over states and steps."""
    return across_seed_variance(chunks).mean(axis=(0, 1))


def level_variance(chunks: np.ndarray) -> float:
    """Scalar across-seed variance of the chunk level, averaged over states, steps and dims."""
    return float(across_seed_variance(chunks).mean())


def jerk_variance(chunks: np.ndarray) -> float:
    """Scalar across-seed variance of the chunk's third difference (its temporal structure)."""
    value = require_chunks(chunks)
    return float(jerk(value).var(axis=1, ddof=1).mean())


def jerk_within_chunk_variance(chunks: np.ndarray) -> float:
    """How much the jerk itself moves along a chunk, averaged over states, seeds and dims.

    This is the "temporal structure *within* a chunk" number, separate from the across-seed
    spread: a chunk that is one smooth motion has a nearly constant jerk, a chunk that changes
    plan inside the horizon does not.
    """
    value = require_chunks(chunks)
    return float(jerk(value).var(axis=-2, ddof=1).mean())


def jerk_gain(chunks: np.ndarray) -> float | None:
    """``jerk_variance / level_variance``: 20 for iid jitter, ~0 for a coherent pattern.

    ``None`` when the chunk has no across-seed variance at all: a ratio with a zero denominator
    is not a statistic, and returning a sentinel number instead would enter the test.
    """
    level = level_variance(chunks)
    if level <= 0.0:
        return None
    return jerk_variance(chunks) / level


def matched_sigma(chunks: np.ndarray) -> np.ndarray:
    """``(B, A)`` per-dimension across-seed standard deviation of the teacher.

    Variance over seeds at every (state, step, dim), averaged over the horizon, square-rooted --
    so the control's level variance equals the teacher's by construction, which is what "matched
    magnitude" has to mean for the comparison to be about structure rather than spread.
    """
    return np.sqrt(across_seed_variance(chunks).mean(axis=1))


def noise_vectors(shape: tuple[int, ...], count: int, *, base_seed: int = 0) -> np.ndarray:
    """``(B, K, *shape[1:])`` iid standard normal, one reproducible draw per seed.

    Seed ``base_seed + k`` always produces the same ``shape[1:]`` block, and every state of a
    batch sees the same K blocks: the across-seed spread then measures how the model responds to
    a fixed set of noise directions, not how two different noise draws happened to differ.
    """
    if count < 1:
        raise ValueError(f"need at least one seed, got {count}")
    return np.stack(
        [np.random.default_rng(base_seed + index).standard_normal(shape) for index in range(count)], axis=1
    )


def noise_control(demo: np.ndarray, sigma: np.ndarray, *, seed_count: int, base_seed: int) -> np.ndarray:
    """``a_noise = a_star + eps`` on the six continuous channels, ``(B, K, H, A)``.

    The gripper is held at the demonstration's value, for the same reason the compatibility
    distance ignores it (``DEMO_DISTANCE_CHANNELS``): it is a phase, not a continuous dimension. Two
    mechanical consequences decide it. The demonstration's gripper sits at the controller's bound
    (its quantiles are -1.0/0.919), so *any* matched noise added there lands outside the range and
    the control is rejected 100% of the time -- measured, before this changed -- which leaves zero
    paired states and fires the stop condition for the wrong reason. And the statistic the test uses
    is a temporal one: iid jitter on a phase carries no structure to compare against.
    """
    value = np.asarray(demo, dtype=np.float64)
    if value.ndim != 3:
        raise ValueError(f"demo chunks must be (B, H, A), got {value.shape}")
    sigma = np.asarray(sigma, dtype=np.float64)
    if sigma.shape != (value.shape[0], value.shape[-1]):
        raise ValueError(f"matched sigma must be {(value.shape[0], value.shape[-1])}, got {sigma.shape}")
    control = np.repeat(value[:, None], seed_count, axis=1)
    channels = DEMO_DISTANCE_CHANNELS
    control[..., channels] += (
        noise_vectors(value.shape, seed_count, base_seed=base_seed) * sigma[:, None, None, :]
    )[..., channels]
    return control


def mean_pairwise_distance(chunks: np.ndarray, accepted: np.ndarray | None = None) -> np.ndarray:
    """``(B,)`` mean pairwise L2 distance between the accepted seeds of a state.

    ``nan`` for a state with fewer than two accepted seeds: one sample has no pairwise distance,
    and inventing one (zero, or the state's pre-filter value) would put a number of the wrong
    kind into the diversity average.
    """
    value = np.asarray(chunks, dtype=np.float64)
    if value.ndim != 4:
        raise ValueError(f"chunks must be (B, K, H, A), got {value.shape}")
    mask = np.ones(value.shape[:2], dtype=bool) if accepted is None else np.asarray(accepted, dtype=bool)
    if mask.shape != value.shape[:2]:
        raise ValueError(f"acceptance mask must be {value.shape[:2]}, got {mask.shape}")
    out = np.full(value.shape[0], np.nan)
    for index in range(value.shape[0]):
        selected = value[index][mask[index]]
        if selected.shape[0] < 2:
            # A state where the filter accepted nothing (or one sample) has no pairwise distance;
            # reshaping (0, -1) raises, which is how this was found.
            continue
        subset = selected.reshape(selected.shape[0], -1)
        left, right = np.triu_indices(subset.shape[0], k=1)
        out[index] = float(np.linalg.norm(subset[left] - subset[right], axis=-1).mean())
    return out


def per_state_jerk_gain(chunks: np.ndarray, accepted: np.ndarray) -> np.ndarray:
    """``(B,)`` jerk gain of each state's *accepted* seeds; ``nan`` when it is undefined."""
    value = require_chunks(chunks)
    mask = np.asarray(accepted, dtype=bool)
    if mask.shape != value.shape[:2]:
        raise ValueError(f"acceptance mask must be {value.shape[:2]}, got {mask.shape}")
    out = np.full(value.shape[0], np.nan)
    for index in range(value.shape[0]):
        subset = value[index][mask[index]]
        if subset.shape[0] < 2:
            continue
        level = float(subset.var(axis=0, ddof=1).mean())
        if level <= 0.0:
            continue
        out[index] = float(jerk(subset).var(axis=0, ddof=1).mean()) / level
    return out


def finite_mean(values: np.ndarray) -> float:
    finite = np.isfinite(values)
    if not finite.any():
        return float("nan")
    return float(np.asarray(values, dtype=np.float64)[finite].mean())


def finite_count(values: np.ndarray) -> int:
    return int(np.isfinite(values).sum())


# --------------------------------------------------------------------------- decision
def sign_flip_p_value(differences: np.ndarray, *, rng: np.random.Generator,
                     permutations: int = PERMUTATION_SAMPLES) -> float:
    """One-sided paired sign-flip test of ``mean(differences) > 0``.

    Under the null the two members of every pair are exchangeable, so the sign of each difference
    is a fair coin and the exact distribution of the mean is the enumeration of ``2**n`` sign
    patterns. No normality assumption, no tuned margin: the p-value is the fraction of sign
    assignments at least as extreme as the observed one.
    """
    value = np.asarray(differences, dtype=np.float64)
    if value.ndim != 1 or value.size < 2:
        raise ValueError(f"need a 1-D array of at least 2 paired differences, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("paired differences must be finite; drop undefined pairs before the test")
    observed = float(value.mean())
    count = value.size
    if count <= EXACT_SIGN_FLIP_MAX_STATES:
        bits = (np.arange(2 ** count)[:, None] >> np.arange(count)[None, :]) & 1
        statistics = ((1.0 - 2.0 * bits) * value).mean(axis=1)
        return float(np.count_nonzero(statistics >= observed) / statistics.size)
    if permutations < 1:
        raise ValueError(f"permutations must be positive, got {permutations}")
    signs = rng.integers(0, 2, size=(int(permutations), count)) * 2 - 1
    statistics = (signs * value).mean(axis=1)
    return float((np.count_nonzero(statistics >= observed) + 1) / (permutations + 1))


def decide(teacher_jerk_gain: np.ndarray, control_jerk_gain: np.ndarray, *, alpha: float = ALPHA,
           permutations: int = PERMUTATION_SAMPLES, seed: int = 0) -> dict[str, Any]:
    """The docs §9 stop rule: ``continue_distillation`` is the boolean, everything else evidence."""
    teacher = np.asarray(teacher_jerk_gain, dtype=np.float64)
    control = np.asarray(control_jerk_gain, dtype=np.float64)
    if teacher.shape != control.shape or teacher.ndim != 1:
        raise ValueError(f"paired jerk gains must be two (B,) arrays, got {teacher.shape} and {control.shape}")
    paired = np.isfinite(teacher) & np.isfinite(control)
    differences = control[paired] - teacher[paired]  # > 0 means the teacher is not iid jitter
    record: dict[str, Any] = {
        "rule": DECISION_RULE,
        "alpha": float(alpha),
        "permutations": int(permutations),
        "states": int(teacher.size),
        "paired_states": int(paired.sum()),
        "statistic": "mean(control jerk gain - teacher jerk gain), one-sided, paired by state",
        "mean_difference": finite_mean(differences),
        "jerk_gain_iid_reference": JERK_GAIN_IID,
    }
    if int(paired.sum()) < MIN_PAIRED_STATES:
        record.update({
            "p_value": None,
            "p_value_note": f"fewer than MIN_PAIRED_STATES = {MIN_PAIRED_STATES} paired states; "
                            "the test is not powered, so the stop condition fires",
            "continue_distillation": False,
        })
        return record
    p_value = sign_flip_p_value(differences, rng=np.random.default_rng(seed), permutations=permutations)
    record["p_value"] = p_value
    record["continue_distillation"] = bool(p_value < alpha)
    return record


# --------------------------------------------------------------------------- report
def arm_metrics(chunks: np.ndarray, accepted: np.ndarray, stats: dict, *, dim_names: Sequence[str]) -> dict:
    """Everything the audit reports about one arm (the teacher, or the matched noise control)."""
    per_state_diversity = mean_pairwise_distance(chunks, accepted)
    gain = jerk_gain(chunks)
    return {
        "filter": stats,
        "variance_per_dim": {name: float(value) for name, value in zip(dim_names, variance_per_dim(chunks),
                                                                      strict=True)},
        "level_variance": level_variance(chunks),
        "jerk": {
            "across_seed_variance": jerk_variance(chunks),
            "within_chunk_variance": jerk_within_chunk_variance(chunks),
            "gain": gain,
            "gain_iid_reference": JERK_GAIN_IID,
        },
        "diversity_before": finite_mean(mean_pairwise_distance(chunks)),
        "diversity_after": finite_mean(per_state_diversity),
        "states_with_two_accepted": finite_count(per_state_diversity),
        "diversity_after_per_state": [
            None if not np.isfinite(value) else float(value) for value in per_state_diversity
        ],
    }


def closed_loop_row(success_rate: Callable[[], float] | None) -> dict[str, Any]:
    """Clean closed-loop success, or an explicit skipped row.

    The callback is the caller's: a rollout needs a simulator and an eval client, which are not
    written yet (docs §5) and must not be faked here. A missing callback is a *reported* skip and
    never a zero, because a zero would read as "the teacher fails in closed loop".
    """
    if success_rate is None:
        return {
            "status": "skipped",
            "reason": "no success-rate callback supplied; this audit owns no simulator or eval client "
                      "(docs §5), so clean closed-loop success must come from the caller that has one",
        }
    rate = float(success_rate())
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"success rate must be in [0, 1], got {rate}")
    return {"status": "measured", "rate": rate, "trials": "per the caller's clean closed-loop evaluation"}


def run_gate_b(
    teacher: np.ndarray,
    demo: np.ndarray,
    meta: FilterMeta,
    calibration: DemoCalibration,
    *,
    control_seed: int = 0,
    alpha: float = ALPHA,
    permutations: int = PERMUTATION_SAMPLES,
    decision_seed: int = 0,
    success_rate: Callable[[], float] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Gate B on already-sampled chunks and return the JSON-able report.

    ``teacher`` is ``(B, K, H, A)`` in the normalised space, ``demo`` the matching ``(B, H, A)``
    demonstration chunks -- one per state, mandatory (a state without a demo chunk is a caller
    error, not a skipped row). ``calibration`` is the demo-distance threshold measured on the
    demonstration data, passed in so the report can say what it was measured on.
    """
    teacher = require_chunks(teacher)
    demo = np.asarray(demo, dtype=np.float64)
    if demo.shape != (teacher.shape[0], teacher.shape[2], teacher.shape[3]):
        raise ValueError(f"demo chunks must be {(teacher.shape[0], teacher.shape[2], teacher.shape[3])}, "
                         f"got {demo.shape}")
    states, seeds, horizon, width = teacher.shape
    if horizon < len(JERK_STENCIL):
        raise ValueError(f"the audit measures jerk, which needs at least {len(JERK_STENCIL)} steps, got {horizon}")

    accepted_teacher, teacher_stats = accept_with_stats(teacher, demo, meta, calibration=calibration)
    sigma = matched_sigma(teacher)
    control = noise_control(demo, sigma, seed_count=seeds, base_seed=control_seed)
    accepted_control, control_stats = accept_with_stats(control, demo, meta, calibration=calibration)

    names = list(ACTION_LAYOUT)
    decision = decide(
        per_state_jerk_gain(teacher, accepted_teacher),
        per_state_jerk_gain(control, accepted_control),
        alpha=alpha,
        permutations=permutations,
        seed=decision_seed,
    )
    return {
        "gate": "B",
        "documents": "docs/ECSD.md §8 (Gate B), §9 (stop condition)",
        "protocol": {
            "states": states,
            "seeds": seeds,
            "horizon": horizon,
            "action_dim": width,
            "control_seed": int(control_seed),
            "alpha": float(alpha),
            "permutations": int(permutations),
            "sampling": "one batched forward over B*K rows (docs §4.2, §6)",
        },
        "provenance": provenance or {},
        "calibration": calibration.as_dict(),
        "teacher": arm_metrics(teacher, accepted_teacher, teacher_stats.as_dict(), dim_names=names),
        "noise_control": {
            **arm_metrics(control, accepted_control, control_stats.as_dict(), dim_names=names),
            "construction": "a_noise = a_star + eps, eps ~ N(0, sigma^2) per state and dimension, "
                            "sigma = the teacher's own across-seed standard deviation",
            "sigma_per_dim": {name: float(value) for name, value in zip(
                names, np.sqrt((sigma ** 2).mean(axis=0)), strict=True)},
        },
        "closed_loop_success": closed_loop_row(success_rate),
        "decision": decision,
    }


# --------------------------------------------------------------------------- teacher plumbing
@dataclass(frozen=True)
class StateBatch:
    """The audit's input rows: one state each, with its observation and its demo chunk.

    ``images`` is ``(B, 2, 3, H, W)`` uint8 in the docs §6 camera order and already rotated 180
    degrees (§7); the resize-with-pad to 224 is openpi's own preprocessing and is not repeated
    here. ``demo`` is ``(B, H, A)`` in the normalised space -- the ``a_star`` of the control.
    """

    images: np.ndarray
    state: np.ndarray
    prompt: list[str]
    demo: np.ndarray
    meta: list[dict] = field(default_factory=list)


def load_teacher(checkpoint: str | Path, *, action_horizon: int = 8, device: str = "cuda",
                 discrete_state_input: bool = False):
    """Load a ``PI0Pytorch`` teacher from a pytorch checkpoint directory.

    Torch and openpi are imported *here* and nowhere else in this module, so the statistics half
    of the audit is importable and testable with numpy alone. The architecture comes from the
    named openpi training config, not from a guess: a checkpoint restored into a differently
    shaped model fails at ``load_model`` rather than producing a plausible wrong chunk.

    One loader for every checkpoint this repository reads: the trainer's saver keeps both halves of
    pi0.5's tied pairs (a strict loader rejects the file otherwise), so a strict *load* rejects the
    duplicate it just wrote. ``build_model`` assigns the tensors instead of copying them, which also
    keeps a bf16 file from being upcast into float32 parameters.
    """
    from ecsd.model import build_model, model_config

    # The horizon is part of the model the checkpoint was trained as: an 8-action chunk puts 8 rows
    # in the suffix, and running 10 changes the attention and rotary positions, not just the output
    # length. openpi's `pi05_libero` config says 10; every run in this repository says 8 (§6, §7).
    return build_model(model_config(action_horizon=action_horizon,
                             discrete_state_input=discrete_state_input), checkpoint, device)


class FlowTeacherSampler:
    """K chunks per state in one batched forward over ``B*K`` rows (docs §6)."""

    def __init__(self, model, *, config_name: str = TEACHER_CONFIG, device: str = "cuda", num_steps: int = 10):
        self.model = model
        self.device = device
        self.num_steps = int(num_steps)
        self.tokenizer = make_tokenizer(config_name)
        self.model_horizon = int(model.config.action_horizon)

    def sample(self, batch: StateBatch, noise: np.ndarray) -> np.ndarray:
        """``(B, K, H, A)`` normalised chunks; ``noise`` is ``(B, K, model_horizon, A)``."""
        import torch
        from openpi.models.model import Observation

        from ecsd.flow import sample_with_path

        states, seeds = batch.images.shape[0], noise.shape[1]
        if noise.shape[0] != states:
            raise ValueError(f"noise batch {noise.shape[0]} does not match {states} states")
        rows = states * seeds
        flat_noise = np.ascontiguousarray(noise).reshape(rows, noise.shape[2], noise.shape[3])
        # The action expert runs a padded width (32 for LIBERO's 7 real channels); noise and output
        # are zero-extended to it and sliced back, which is what the trainer does on every step.
        expert_width = int(self.model.config.action_dim)
        padded_noise = np.zeros((rows, flat_noise.shape[1], expert_width), dtype=np.float32)
        padded_noise[..., : flat_noise.shape[2]] = flat_noise
        tokens, token_mask = self.prompt_arrays(batch.prompt, seeds)
        # Rows are ``b * K + k`` everywhere, so the K seeds of a state stay together through the
        # single forward over B*K and come back out as ``(B, K, ...)``.
        observation = Observation.from_dict({
            "image": {
                key: torch.from_numpy(np.repeat(value, seeds, axis=0)).to(self.device)
                for key, value in self.views(batch).items()
            },
            "image_mask": {
                key: torch.as_tensor(np.repeat(value, seeds)).to(self.device)
                for key, value in self.masks(batch).items()
            },
            "state": torch.from_numpy(
                np.repeat(np.asarray(batch.state, dtype=np.float32), seeds, axis=0)
            ).to(self.device),
            "tokenized_prompt": torch.from_numpy(tokens).to(self.device),
            "tokenized_prompt_mask": torch.from_numpy(token_mask).to(self.device),
        })
        with torch.no_grad():
            chunks, _, _ = sample_with_path(
                self.model, observation, torch.from_numpy(padded_noise).to(self.device),
                num_steps=self.num_steps
            )
        value = chunks.detach().to("cpu", torch.float32).numpy()[..., : flat_noise.shape[-1]]
        value = value.reshape(states, seeds, -1, flat_noise.shape[-1])
        if value.shape[2] < batch.demo.shape[1]:
            raise ValueError(f"model horizon {value.shape[2]} cannot cover a {batch.demo.shape[1]}-step demo chunk")
        return value[:, :, : batch.demo.shape[1], :]

    def views(self, batch: StateBatch) -> dict[str, np.ndarray]:
        """Model image slots, ``(B, H, W, 3)`` uint8, from the §6 camera order.

        One row per state; :meth:`sample` repeats each ``K`` times, because the single forward runs
        ``B*K`` rows and the model requires every input to agree on the batch dimension.
        """
        if batch.images.ndim != 5 or batch.images.shape[1] != len(CACHE_CAMERAS) or batch.images.shape[2] != 3:
            raise ValueError(f"images must be (B, {len(CACHE_CAMERAS)}, 3, H, W), got {batch.images.shape}")
        out = {
            MODEL_IMAGE_KEYS[index]: np.ascontiguousarray(batch.images[:, index].transpose(0, 2, 3, 1))
            for index in range(len(CACHE_CAMERAS))
        }
        # §6: LIBERO pads the third slot with a zero image and mask=False.
        out[MODEL_IMAGE_KEYS[2]] = np.zeros_like(next(iter(out.values())))
        return out

    @staticmethod
    def masks(batch: StateBatch) -> dict[str, np.ndarray]:
        rows = batch.images.shape[0]
        return {MODEL_IMAGE_KEYS[0]: np.ones(rows, dtype=bool),
                MODEL_IMAGE_KEYS[1]: np.ones(rows, dtype=bool),
                MODEL_IMAGE_KEYS[2]: np.zeros(rows, dtype=bool)}

    def prompt_arrays(self, prompts: Sequence[str], seeds: int) -> tuple[np.ndarray, np.ndarray]:
        encoded = [self.tokenizer.tokenize(prompt, None) for prompt in prompts]
        tokens = np.repeat(np.asarray([value[0] for value in encoded], dtype=np.int32), seeds, axis=0)
        mask = np.repeat(np.asarray([value[1] for value in encoded], dtype=bool), seeds, axis=0)
        return tokens, mask


def make_tokenizer(config_name: str):
    import openpi.training.config as openpi_config
    from openpi.models.tokenizer import PaligemmaTokenizer

    model_config = openpi_config.get_config(config_name).model
    if getattr(model_config, "discrete_state_input", False):
        raise ValueError("this audit tokenises the prompt only; a discrete-state-input config is a different input")
    return PaligemmaTokenizer(model_config.max_token_len)


def rotate_180(frame: Any) -> np.ndarray:
    """The §7 preprocessing that cannot be delegated: both branches are rotated 180 degrees."""
    value = np.asarray(frame, dtype=np.uint8)
    if value.ndim != 3:
        raise ValueError(f"a frame must be (H, W, 3), got {value.shape}")
    return np.ascontiguousarray(value[::-1, ::-1])


def load_audit_inputs(
    cache_root: str | Path,
    space: DatasetSpace,
    *,
    n_states: int,
    horizon: int,
    seed: int = 0,
    quantile: float = DEFAULT_DEMO_QUANTILE,
) -> tuple[StateBatch, DemoCalibration]:
    """Read ``n_states`` states plus their demo chunks from the episode cache, and calibrate.

    Every state's demo chunk comes from the same episode and frame as its observation, so the
    compatibility check is against the demonstration *of that state*. A cache entry that cannot
    supply one -- too few steps, a missing camera -- raises: docs §6 has no fallback branch, and a
    silently dropped state would turn "no data" into a flattering yield.
    """
    from ecsd.data.cache import EpisodeCache

    if n_states < 1:
        raise ValueError(f"n_states must be positive, got {n_states}")
    cache = EpisodeCache(Path(cache_root))
    calibration = calibrate_from_demos(
        [np.asarray(space.action(episode.actions), dtype=np.float64) for episode in cache],
        quantile=quantile,
        horizon=horizon,
    )
    rng = np.random.default_rng(seed)
    images, states, prompts, demos, meta = [], [], [], [], []
    for _ in range(n_states):
        episode = cache.sample(rng)
        if episode.length < horizon:
            raise ValueError(f"{episode.path.name}: {episode.length} steps cannot hold a {horizon}-step demo chunk")
        frame = int(rng.integers(0, episode.length - horizon + 1))
        views = []
        for camera in CACHE_CAMERAS:
            if camera not in episode.images:
                raise KeyError(f"{episode.path.name}: no '{camera}' frames (cache holds {sorted(episode.images)})")
            views.append(rotate_180(episode.images[camera].frame(frame)))
        images.append(np.stack(views))
        states.append(np.asarray(space.state(episode.proprio[frame]), dtype=np.float32))
        prompts.append(episode.task)
        demos.append(np.asarray(space.action(episode.actions[frame:frame + horizon]), dtype=np.float32))
        meta.append({"suite": episode.suite, "task": episode.task, "episode": episode.path.name,
                     "frame": frame, "source": episode.source})
    return (
        StateBatch(
            images=np.stack(images).transpose(0, 1, 4, 2, 3),
            state=np.stack(states),
            prompt=prompts,
            demo=np.stack(demos),
            meta=meta,
        ),
        calibration,
    )


def load_audit_inputs_from_lerobot(
    root: str | Path,
    space: DatasetSpace,
    *,
    n_states: int,
    horizon: int,
    seed: int = 0,
    quantile: float = DEFAULT_DEMO_QUANTILE,
) -> tuple[StateBatch, DemoCalibration]:
    """Audit inputs from the LeRobot dataset openpi trained on, one demo chunk per state.

    The claims Gate B has to settle are about *the teacher's* action distribution, and its input
    distribution is its training data -- a fresh simulator reset is a different state, drawn from
    something else. So states come from here.

    The resize is `openpi_client.image_tools`, not `openpi.shared.image_tools`: the latter is
    jax-jitted and aborts in a process that has loaded pyarrow, and the numpy one is what the
    evaluation client uses anyway, so the audit sees the same preprocessing as inference.

    No 180-degree rotation: this is the training data, already in the orientation the model was
    fitted on. The flip exists for raw MuJoCo renders. The resize-with-pad to 224 *is* applied,
    because that is part of the training preprocessing the model actually saw.
    """
    import io

    import pandas as pd
    from openpi_client.image_tools import convert_to_uint8, resize_with_pad
    from PIL import Image

    root = Path(root)
    if n_states < 1:
        raise ValueError(f"n_states must be positive, got {n_states}")
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet episodes under {root / 'data'}")
    tasks = [json.loads(line)["task"] for line in (root / "meta" / "tasks.jsonl").read_text().splitlines()]

    columns = ["state", "actions", "task_index"]
    small = {path: pd.read_parquet(path, columns=columns) for path in files}
    usable = [path for path in files if len(small[path]) >= horizon]
    if not usable:
        raise ValueError(f"no episode under {root} holds a {horizon}-step chunk")
    calibration = calibrate_from_demos(
        [np.asarray(space.action(np.vstack(small[path]["actions"].to_numpy())), dtype=np.float64)
         for path in usable],
        quantile=quantile,
        horizon=horizon,
    )

    images_of: dict[Path, Any] = {}

    def frames(path: Path):
        if path not in images_of:
            images_of[path] = pd.read_parquet(path, columns=["image", "wrist_image"])
        return images_of[path]

    def decode(value: Any) -> np.ndarray:
        # LeRobot v2 stores an image as a {"bytes": ..., "path": ...} struct.
        encoded = value["bytes"] if isinstance(value, dict) else value
        rgb = np.asarray(Image.open(io.BytesIO(encoded)).convert("RGB"))
        return convert_to_uint8(resize_with_pad(rgb, 224, 224))

    rng = np.random.default_rng(seed)
    images, states, prompts, demos, meta = [], [], [], [], []
    for _ in range(n_states):
        path = usable[int(rng.integers(0, len(usable)))]
        table = small[path]
        frame = int(rng.integers(0, len(table) - horizon + 1))
        carrying = frames(path)
        views = [decode(carrying["image"].iloc[frame]), decode(carrying["wrist_image"].iloc[frame])]
        images.append(np.stack(views))
        states.append(np.asarray(space.state(table["state"].iloc[frame]), dtype=np.float32))
        task_index = int(table["task_index"].iloc[frame])
        prompts.append(tasks[task_index])
        actions = np.vstack(table["actions"].to_numpy())
        demos.append(np.asarray(space.action(actions[frame:frame + horizon]), dtype=np.float32))
        meta.append({"task": tasks[task_index], "episode": path.name, "frame": frame, "source": "lerobot"})
    return (
        StateBatch(
            images=np.stack(images).transpose(0, 1, 4, 2, 3),
            state=np.stack(states),
            prompt=prompts,
            demo=np.stack(demos),
            meta=meta,
        ),
        calibration,
    )


def slice_batch(batch: StateBatch, start: int, stop: int) -> StateBatch:
    """``batch[start:stop]`` over every per-state field, keeping the meta rows aligned."""
    return StateBatch(
        images=batch.images[start:stop],
        state=batch.state[start:stop],
        prompt=batch.prompt[start:stop],
        demo=batch.demo[start:stop],
        meta=batch.meta[start:stop],
    )


# --------------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gate B: teacher action-distribution audit and the docs §9 stop rule. "
                    "Exit 0 = continue distillation, 1 = stop condition fired, 2 = could not run.",
    )
    parser.add_argument("--checkpoint", required=True, help="pytorch checkpoint directory (model.safetensors)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", help="episode cache built by tools/generate_episodes.py")
    source.add_argument("--lerobot", help="LeRobot dataset directory (the teacher's own training data)")
    parser.add_argument("--stats", required=True,
                        help="dataset_statistics.json defining the q99/gripper normalisation the chunks live in")
    parser.add_argument("--states", type=int, required=True, help="number of states to audit")
    parser.add_argument("--state-batch", type=int, default=0,
                        help="states per forward (0 = all of them); K seeds of a state always travel together")
    parser.add_argument("--seeds", type=int, default=8, help="noise seeds per state (docs §8: 8)")
    parser.add_argument("--out", required=True, help="path of the JSON report")
    parser.add_argument("--horizon", type=int, default=8, help="chunk length compared against the demo (docs §7: 8)")
    parser.add_argument("--config", default=TEACHER_CONFIG, help="openpi training config the checkpoint was built from")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-steps", type=int, default=10, help="Euler steps of the flow sampler")
    parser.add_argument("--seed", type=int, default=0, help="state draw + teacher noise base seed")
    parser.add_argument("--control-seed", type=int, default=1, help="base seed of the negative control's eps")
    parser.add_argument("--decision-seed", type=int, default=0, help="seed of the Monte-Carlo permutations")
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--demo-quantile", type=float, default=DEFAULT_DEMO_QUANTILE)
    args = parser.parse_args(argv)

    space = DatasetSpace.from_statistics(args.stats)
    loader = load_audit_inputs_from_lerobot if args.lerobot else load_audit_inputs
    batch, calibration = loader(
        args.lerobot or args.cache, space,
        n_states=args.states, horizon=args.horizon, seed=args.seed, quantile=args.demo_quantile,
    )
    model = load_teacher(args.checkpoint, action_horizon=args.horizon, device=args.device)
    sampler = FlowTeacherSampler(model, config_name=args.config, device=args.device, num_steps=args.num_steps)
    noise = noise_vectors((batch.images.shape[0], sampler.model_horizon, len(ACTION_LAYOUT)), args.seeds,
                          base_seed=args.seed)
    # States are independent, so the only thing a state chunk changes is the size of one forward.
    # K seeds of a state stay in the same call, which is what makes the across-seed statistics
    # comparable: 64 states x 8 seeds is 512 rows and does not fit beside other work on a 46 GB card.
    chunk = args.state_batch or batch.images.shape[0]
    pieces = [sampler.sample(slice_batch(batch, start, start + chunk), noise[start:start + chunk])
              for start in range(0, batch.images.shape[0], chunk)]
    teacher = np.concatenate(pieces, axis=0)
    report = run_gate_b(
        teacher,
        batch.demo,
        FilterMeta(space=space),
        calibration,
        control_seed=args.control_seed,
        alpha=args.alpha,
        decision_seed=args.decision_seed,
        success_rate=None,
        provenance={
            "checkpoint": str(Path(args.checkpoint)),
            "source": str(Path(args.lerobot or args.cache)),
            "stats": str(Path(args.stats)),
            "config": args.config,
            "num_steps": args.num_steps,
            "seed": args.seed,
            "demo_quantile": args.demo_quantile,
            "states_meta": batch.meta,
        },
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return 0 if report["decision"]["continue_distillation"] else 1


if __name__ == "__main__":
    sys.exit(main())
