"""Loss terms and matched observation views for the training arms.

Historical arms (``aefd``, ``augfm``, ``same_view``) keep their single-student / EMA-teacher
graphs in :func:`direct_step`.  The paired protocol arms of the December 18 design
(``clean_fm``, ``pert_fm``, ``paired_fm``, ``paired_mse``, ``paired_msd``) run both branches
through the *online* model in one batched forward (:func:`paired_step`) and add a
between-branch term on the seven real action channels:

* ``mse``: plain bidirectional ``D_7(c, p)``, gradients through both branches;
* ``msd``: demonstration-guided mutual self-distillation
  (:func:`mutual_sd_terms`), where the expert target decides how much correction each
  branch takes from the other.

Every reduction is done in float32 and contains no host sync or data-dependent Python branch,
so the whole step stays inside ``torch.compile``.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence

import torch

from aefd.arms import MAIN_ARM
from aefd.model import (
    ACTION_DIM_REAL,
    CAMERA_SLOTS,
    CLEAN,
    PERTURBED,
    Inputs,
    device_tensor,
    online_augmentation,
)

#: camera slots AEFD swaps for the same-frame nominal render
AEFD_CAMERAS = CAMERA_SLOTS


def flow_terms(actions: torch.Tensor, noise: torch.Tensor, time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """OpenPI's flow state and target: ``x_t = t*eps + (1-t)*a``, ``u_t = eps - a``."""
    t = time.reshape(-1, 1, 1)
    return t * noise + (1 - t) * actions, noise - actions


def demo_row_loss(velocity_out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-row 32-D flow loss, preserving any leading flow sample dimension."""
    return (velocity_out - target).pow(2).mean(dim=(-2, -1))


def sd_row_loss(velocity_out: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Per-row self-distillation loss on LIBERO's seven real action channels; target detached."""
    if velocity_out.shape != reference.shape or velocity_out.ndim != 3 or velocity_out.shape[-1] < ACTION_DIM_REAL:
        raise ValueError("SD requires matching [B, H, A] tensors with at least seven channels")
    return (velocity_out[..., :ACTION_DIM_REAL] - reference.detach()[..., :ACTION_DIM_REAL]).pow(2).mean(dim=(1, 2))


def total_row_loss(demo_row: torch.Tensor, sd_row: torch.Tensor, weight: float) -> torch.Tensor:
    return demo_row + weight * sd_row


# --------------------------------------------------------------------------- paired objectives

@dataclasses.dataclass(frozen=True)
class MutualSDTerms:
    """Per-row terms of the demonstration-guided alignment loss on the first seven channels.

    ``sd_row`` carries the gradient.  ``weight``, ``gap_row`` and ``active`` are detached:
    the alignment weight and the teachers are constants of the objective by construction.
    ``gap_row`` is the unweighted divergence ``D(c, p)`` -- the auxiliary loss *value* is
    always ``2 * gap_row`` for active rows, independent of the weight, so a training log that
    only reads the loss cannot tell the two endpoint regimes apart.
    """

    sd_row: torch.Tensor
    weight: torch.Tensor
    active: torch.Tensor
    gap_row: torch.Tensor


def _channel_mask(mask: torch.Tensor | None, like: torch.Tensor, channels: int):
    """Float mask broadcastable to ``like`` (``[B, H, channels]``), or ``None``."""
    if mask is None:
        return None
    m = mask
    if m.ndim == like.ndim and m.shape[-1] != channels:
        m = m[..., :channels]
    return m.to(device=like.device, dtype=like.dtype).expand_as(like)


def action_mask(batch: Mapping, device) -> torch.Tensor | None:
    """Valid timesteps of fixed pairs, broadcast across the seven action channels."""
    valid = batch.get("action_mask")
    return None if valid is None else device_tensor(valid, device, torch.bool)


def mutual_sd_terms(
    velocity_c: torch.Tensor,
    velocity_p: torch.Tensor,
    target: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    channels: int = ACTION_DIM_REAL,
    tol: float = 1e-12,
) -> MutualSDTerms:
    """Demonstration-guided mutual self-distillation on one pair of velocity predictions.

    With ``c, p, u`` the clean and perturbed predictions and the expert flow target on the
    first ``channels`` action dimensions and ``d = p - c``::

        alpha = clip(<u - c, d> / <d, d>, 0, 1)
        w     = stopgrad(alpha)
        L_SD  = 2 w D(c, stopgrad(p)) + 2 (1 - w) D(p, stopgrad(c))

    where every ``D`` and inner product is an element mean over the valid ``(H, channels)``
    entries of one sample.  The gradient is ``g_c = 4 w (c - p) / m`` and
    ``g_p = 4 (1 - w) (p - c) / m``: at ``w = 0.5`` it is exactly the gradient of ``D(c, p)``,
    any other weight only re-splits how much each branch moves.  Pairs with a vanishing
    divergence are inactive and contribute zero.

    ``mask`` is a boolean/float tensor broadcastable to ``[B, H, channels]``; ``None`` uses
    every element.  The inner-product form is used for ``alpha`` (no subtraction of two
    squared errors), accumulated in float32.
    """
    c = velocity_c[..., :channels].float()
    p = velocity_p[..., :channels].float()
    u = target[..., :channels].float()
    if c.shape != p.shape or c.shape != u.shape or c.ndim != 3:
        raise ValueError("mutual SD needs matching [B, H, A] tensors with at least seven channels")
    m = _channel_mask(mask, c, channels)
    if m is None:
        def avg(x: torch.Tensor) -> torch.Tensor:
            return x.mean(dim=(1, 2))
        valid = torch.ones(c.shape[0], dtype=torch.bool, device=c.device)
    else:
        n = m.sum(dim=(1, 2))
        def avg(x: torch.Tensor) -> torch.Tensor:
            return (x * m).sum(dim=(1, 2)) / n.clamp_min(1.0)
        valid = n > 0

    with torch.no_grad():
        d = p - c
        gap = avg(d.square())
        active = valid & (gap > tol)
        weight = (avg((u - c) * d) / gap.clamp_min(tol)).clamp_(0.0, 1.0)
        weight = torch.where(active, weight, torch.zeros_like(weight))

    # The value of the auxiliary term is always 2 * gap; only the per-branch coefficients
    # differ.  Keeping the two stop-gradient terms separate is what carries w into the
    # gradient of each branch -- simplifying this to 2 * gap would lose the direction.
    left = avg((c - p.detach()).square())
    right = avg((p - c.detach()).square())
    sd_row = 2.0 * (weight * left + (1.0 - weight) * right)
    sd_row = torch.where(active, sd_row, torch.zeros_like(sd_row))
    return MutualSDTerms(sd_row=sd_row, weight=weight, active=active, gap_row=gap)


def bidirectional_mse_row(
    velocity_c: torch.Tensor,
    velocity_p: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    channels: int = ACTION_DIM_REAL,
) -> torch.Tensor:
    """Per-row plain symmetric consistency ``D(c, p)`` on the first seven channels.

    Both branches receive gradients (no stop-gradient): at a fixed weight 0.5 this is the
    gradient of :func:`mutual_sd_terms`, which is the control the design compares against.
    """
    c = velocity_c[..., :channels].float()
    p = velocity_p[..., :channels].float()
    if c.shape != p.shape or c.ndim != 3:
        raise ValueError("bidirectional MSE needs matching [B, H, A] tensors")
    square = (c - p).square()
    m = _channel_mask(mask, c, channels)
    if m is None:
        return square.mean(dim=(1, 2))
    n = m.sum(dim=(1, 2))
    return (square * m).sum(dim=(1, 2)) / n.clamp_min(1.0)


@dataclasses.dataclass(frozen=True)
class PairedTerms:
    """One microbatch's terms for the paired-protocol arms.

    ``fm_row`` is the mean over the supervised views (one row per *pair*, not per view);
    ``clean_row`` and ``perturbed_row`` are the per-branch FM rows (zero when that view is
    not supervised).  ``views`` records how many model views the pair produced (1 or 2) so
    callers can report supervised-view counts separately from pair counts.
    """

    fm_row: torch.Tensor
    clean_row: torch.Tensor
    perturbed_row: torch.Tensor
    sd_row: torch.Tensor
    weight_row: torch.Tensor
    active_row: torch.Tensor
    gap_row: torch.Tensor
    views: int


# --------------------------------------------------------------------------- v3 paired objective

V3_FLOW_SAMPLES = 2
V3_TIME_BETA = (2.0, 3.0)
V3_WEIGHT_SHRINK = 0.5
V3_WEIGHT_BASE = 0.5
V3_CONSISTENCY_TOL = 1e-12


@dataclasses.dataclass(frozen=True)
class MutualSDV3Terms:
    """Two-flow-sample demonstration-guided self-distillation terms.

    Shapes are ``[K, B, H, A]`` on input and ``[B]`` for the per-pair row
    summaries; ``alpha_k``/``active_k``/``gap_k`` remain ``[K, B]`` for the
    per-sample diagnostics.  ``sd_row`` already averages over K (inactive
    samples contribute zero).  ``weight_row`` is the shrunk weight shared by
    the pair's two samples; ``alpha_row`` is the pre-shrink mean of valid
    projections.  A pair with no active sample has ``weight_row == alpha_row
    == 0.5`` placeholder, ``active_row == False`` and zero auxiliary term.
    """

    sd_row: torch.Tensor
    weight_row: torch.Tensor
    alpha_row: torch.Tensor
    active_row: torch.Tensor
    active_samples: torch.Tensor
    alpha_k: torch.Tensor
    active_k: torch.Tensor
    gap_k: torch.Tensor
    gap_row: torch.Tensor
    both_active_row: torch.Tensor
    direction_agree_row: torch.Tensor


def _v3_mask_stats(mask: torch.Tensor | None, like: torch.Tensor, channels: int,
                   batch: int) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    m = _channel_mask(mask, like, channels)
    if m is None:
        valid = torch.ones(batch, dtype=torch.bool, device=like.device)
        return None, valid, torch.ones(batch, dtype=like.dtype, device=like.device)
    n = m.sum(dim=(1, 2))
    return m, n > 0, n


def _v3_avg(x: torch.Tensor, m: torch.Tensor | None, n: torch.Tensor) -> torch.Tensor:
    """Element mean over the last two dims, averaged over valid masked elements."""
    if m is None:
        return x.mean(dim=(2, 3))
    return (x * m).sum(dim=(2, 3)) / n.clamp_min(1.0)[None, :]


def paired_mse_rows_v3(
    velocity_c: torch.Tensor,
    velocity_p: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    channels: int = ACTION_DIM_REAL,
) -> torch.Tensor:
    """Per-sample symmetric 7-D MSE rows ``[K, B]`` on the real timesteps."""
    c = velocity_c[..., :channels].float()
    p = velocity_p[..., :channels].float()
    if c.shape != p.shape or c.ndim != 4:
        raise ValueError("paired v3 MSE needs matching [K, B, H, A] tensors")
    m, _valid, n = _v3_mask_stats(mask, c[0], channels, c.shape[1])
    return _v3_avg((c - p).square(), m, n)


def symmetric_sd_v3(gap_k: torch.Tensor) -> torch.Tensor:
    """D averages over K with the same inactive-sample rule as E."""
    return torch.where(gap_k > V3_CONSISTENCY_TOL, gap_k, 0.0).mean(dim=0)


def mutual_sd_v3_terms(
    velocity_c: torch.Tensor,
    velocity_p: torch.Tensor,
    target: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    channels: int = ACTION_DIM_REAL,
    shrink: float = V3_WEIGHT_SHRINK,
    tol: float = V3_CONSISTENCY_TOL,
) -> MutualSDV3Terms:
    """Demonstration-guided bidirectional weights over K flow samples of one pair.

    For each sample k on valid ``(H, channels)`` entries::

        alpha_k = clip(<u_k - c_k, p_k - c_k> / ||p_k - c_k||^2, 0, 1)

    Valid projections (active samples) are averaged, then shrunk to
    ``w = 0.5 + shrink * (mean(alpha) - 0.5)``.  Both samples of a pair use the
    same stop-gradient ``w``; clean carries ``w`` and perturbed ``1 - w``.
    Samples with vanishing divergence/no valid step contribute a zero auxiliary
    term and are skipped in the projection average; if every sample is skipped,
    the pair keeps a 0.5 placeholder and zero auxiliary.  ``sd_row`` averages
    over K exactly as the two sample losses do.
    """
    if not 0.0 <= float(shrink) <= 1.0:
        raise ValueError(f"shrink must be in [0, 1], got {shrink}")
    c = velocity_c[..., :channels].float()
    p = velocity_p[..., :channels].float()
    u = target[..., :channels].float()
    if c.shape != p.shape or c.shape != u.shape or c.ndim != 4:
        raise ValueError("mutual v3 SD needs matching [K, B, H, A] tensors")
    k_count, batch = c.shape[:2]
    m, valid, n = _v3_mask_stats(mask, c[0], channels, batch)
    with torch.no_grad():
        c_d, p_d, u_d = c.detach(), p.detach(), u.detach()
        d = p_d - c_d
        gap_k = _v3_avg(d.square(), m, n)
        gap_k = torch.where(valid[None, :], gap_k, torch.zeros_like(gap_k))
        active_k = valid[None, :] & (gap_k > float(tol))
        numerator = _v3_avg((u_d - c_d) * d, m, n)
        alpha_k = (numerator / gap_k.clamp_min(float(tol))).clamp_(0.0, 1.0)
        alpha_k = torch.where(active_k, alpha_k, torch.zeros_like(alpha_k))
        counts = active_k.to(dtype=gap_k.dtype)
        count = counts.sum(dim=0)
        mean_alpha = (alpha_k * counts).sum(dim=0) / count.clamp_min(1.0)
        mean_alpha = torch.where(count > 0, mean_alpha, torch.full_like(mean_alpha, V3_WEIGHT_BASE))
        weight = V3_WEIGHT_BASE + float(shrink) * (mean_alpha - V3_WEIGHT_BASE)
        active_row = count > 0
        both_active = active_k.all(dim=0)
        if k_count == 2:
            agree = both_active & (torch.sign(alpha_k[0] - 0.5) == torch.sign(alpha_k[1] - 0.5))
        else:
            signs = torch.sign(alpha_k - 0.5)
            agree = both_active & (signs == signs[0:1]).all(dim=0)
        direction_agree = agree.to(dtype=gap_k.dtype)
        gap_row = gap_k.mean(dim=0)
        active_samples = count
    left = _v3_avg((c - p.detach()).square(), m, n)
    right = _v3_avg((p - c.detach()).square(), m, n)
    weight_k = weight.unsqueeze(0)
    sd_k = 2.0 * (weight_k * left + (1.0 - weight_k) * right)
    sd_k = torch.where(active_k, sd_k, torch.zeros_like(sd_k))
    sd_row = sd_k.mean(dim=0)
    return MutualSDV3Terms(
        sd_row=sd_row, weight_row=weight, alpha_row=mean_alpha,
        active_row=active_row, active_samples=active_samples,
        alpha_k=alpha_k, active_k=active_k, gap_k=gap_k, gap_row=gap_row,
        both_active_row=both_active, direction_agree_row=direction_agree,
    )


def sample_v3_flow(rows: int, action_shape: tuple[int, ...], model, device, *,
                   samples: int = V3_FLOW_SAMPLES,
                   time_beta: tuple[float, float] = V3_TIME_BETA):
    """Per-pair K noise/time draws: shape ``[K, B, H, A]`` and ``[K, B]``.

    Noise is standard Gaussian; time is ``0.001 + 0.999 * Beta(2, 3)``.  The
    two views of a pair reuse the same row's K draws (same flow coordinates).
    """
    if samples < 1:
        raise ValueError("samples must be positive")
    shape = (int(samples), int(rows), *action_shape)
    if model is not None and hasattr(model, "sample_noise"):
        noise = model.sample_noise(shape, device)
    else:
        noise = torch.randn(shape, dtype=torch.float32, device=device)
    if not isinstance(noise, torch.Tensor) or tuple(noise.shape) != shape:
        raise ValueError(f"noise shape {getattr(noise, 'shape', None)} != expected {shape}")
    # Validate the static configuration on the host. Tensor truth tests and
    # distribution argument validation would block on the CUDA stream here.
    if len(time_beta) != 2 or not all(math.isfinite(x) and x > 0 for x in time_beta):
        raise ValueError(f"invalid Beta time parameters: {time_beta}")
    alpha, beta = (torch.full((), float(x), dtype=torch.float32, device=device) for x in time_beta)
    time = torch.distributions.Beta(alpha, beta, validate_args=False).sample((int(samples), int(rows)))
    time = time.to(dtype=torch.float32) * 0.999 + 0.001
    return noise, time


@dataclasses.dataclass(frozen=True)
class PairedTermsV3:
    """One v3 paired microbatch's terms (K flow samples, two shared-prompt views)."""

    fm_row: torch.Tensor
    clean_row: torch.Tensor
    perturbed_row: torch.Tensor
    sd_row: torch.Tensor
    weight_row: torch.Tensor
    alpha_row: torch.Tensor
    active_row: torch.Tensor
    active_samples: torch.Tensor
    both_active_row: torch.Tensor
    direction_agree_row: torch.Tensor
    gap_row: torch.Tensor
    views: int
    samples: int


def paired_step_v3(
    net,
    model,
    inputs: Inputs,
    batch: Mapping,
    device,
    *,
    views: Sequence[str] = ("clean", "perturbed"),
    paired_loss: str | None = None,
    weight: float = 0.0,
    mask: torch.Tensor | None = None,
    flow: tuple[torch.Tensor, torch.Tensor] | None = None,
    samples: int = V3_FLOW_SAMPLES,
    time_beta: tuple[float, float] = V3_TIME_BETA,
    shrink: float = V3_WEIGHT_SHRINK,
    color_jitter: bool = True,
    dual_prompt: bool = False,
    perturbed_fm_weight: float = 1.0,
    mark=None,
) -> PairedTermsV3:
    """One v3 microbatch: K shared-flow samples over both paired views.

    ``perturbed_fm_weight`` scales the perturbed branch's GT FM loss; the default
    ``1.0`` keeps the historical 50/50 FM average, while ``0.0`` removes the
    perturbed FM gradient (Phase 2B single-side supervision).  ``dual_prompt``
    and ``color_jitter`` opt into the single-factor 4-axis input contract.
    """
    if tuple(views) != ("clean", "perturbed"):
        raise ValueError("v3 paired step requires both clean and perturbed views in that order")
    perturbed_fm_weight = float(perturbed_fm_weight)
    if not (0.0 <= perturbed_fm_weight <= 1.0):
        raise ValueError(f"perturbed_fm_weight must be in [0, 1], got {perturbed_fm_weight}")
    actions = inputs.actions(batch, device)
    rows = actions.shape[0]
    valid = action_mask(batch, device)
    if valid is not None:
        mask = valid if mask is None else mask.to(device=device) * valid
    if flow is None:
        noise, time = sample_v3_flow(rows, tuple(actions.shape[1:]), model, device,
                                     samples=samples, time_beta=time_beta)
    else:
        noise, time = flow
        if noise.ndim != 4 or time.ndim != 2:
            raise ValueError("v3 flow must be [K,B,H,A] noise and [K,B] time")
        if tuple(noise.shape[2:]) != tuple(actions.shape[1:]) or noise.shape[1] != rows:
            raise ValueError(f"v3 flow does not match actions {tuple(actions.shape)}")
        if time.shape != noise.shape[:2]:
            raise ValueError(f"v3 time shape {tuple(time.shape)} != noise pair shape {tuple(noise.shape[:2])}")
    k_count = noise.shape[0]
    t = time[..., None, None].to(dtype=actions.dtype)
    x_t = t * noise.to(dtype=actions.dtype) + (1.0 - t) * actions.unsqueeze(0)
    u_t = noise.to(dtype=actions.dtype) - actions.unsqueeze(0)
    if color_jitter and not dual_prompt:
        observation = inputs.paired_camera_observation(batch, device=device)
    else:
        observation = inputs.paired_camera_observation(
            batch, device=device, color_jitter=color_jitter, dual_prompt=dual_prompt)
    x_views = torch.cat((x_t, x_t), dim=1)
    t_views = torch.cat((time, time), dim=1)
    if mark is not None:
        mark("paired_input")
    outputs = net(observation, x_views, t_views)
    if mark is not None:
        mark("paired_forward")
    if outputs.ndim != 4 or outputs.shape[0] != k_count or outputs.shape[1] != 2 * rows:
        raise ValueError(f"v3 forward must return [K,2B,H,A], got {tuple(outputs.shape)}")
    clean_out = outputs[:, :rows]
    perturbed_out = outputs[:, rows:]
    clean_row = demo_row_loss(clean_out, u_t).mean(dim=0)
    perturbed_row = demo_row_loss(perturbed_out, u_t).mean(dim=0)
    if perturbed_fm_weight == 1.0:
        fm_row = 0.5 * (clean_row + perturbed_row)
    else:
        fm_row = (clean_row + perturbed_fm_weight * perturbed_row) / (1.0 + perturbed_fm_weight)

    zeros = torch.zeros(rows, device=actions.device, dtype=torch.float32)
    weight_row = zeros
    alpha_row = zeros
    gap_row = zeros
    active_row = torch.zeros(rows, dtype=torch.bool, device=actions.device)
    active_samples = zeros
    both_active_row = torch.zeros(rows, dtype=torch.bool, device=actions.device)
    direction_agree_row = zeros
    if paired_loss is None or weight <= 0.0:
        gap_k = paired_mse_rows_v3(clean_out.detach(), perturbed_out.detach(), mask=mask)
        gap_row = gap_k.mean(dim=0)
        sd_row = zeros
    elif paired_loss == "mse":
        gap_k = paired_mse_rows_v3(clean_out, perturbed_out, mask=mask)
        sd_row = symmetric_sd_v3(gap_k)
        gap_row = gap_k.detach().mean(dim=0)
    elif paired_loss == "msd":
        terms = mutual_sd_v3_terms(clean_out, perturbed_out, u_t, mask=mask,
                                   channels=ACTION_DIM_REAL, shrink=shrink)
        sd_row = terms.sd_row
        weight_row = terms.weight_row
        alpha_row = terms.alpha_row
        active_row = terms.active_row
        active_samples = terms.active_samples
        both_active_row = terms.both_active_row
        direction_agree_row = terms.direction_agree_row
        gap_row = terms.gap_row
    else:
        raise ValueError(f"unknown paired loss {paired_loss!r}")
    return PairedTermsV3(
        fm_row=fm_row, clean_row=clean_row, perturbed_row=perturbed_row, sd_row=sd_row,
        weight_row=weight_row, alpha_row=alpha_row, active_row=active_row,
        active_samples=active_samples, both_active_row=both_active_row,
        direction_agree_row=direction_agree_row, gap_row=gap_row,
        views=2, samples=int(k_count),
    )


# --------------------------------------------------------------------------- observations

def _images_from_pixels(pixels: torch.Tensor) -> dict[str, torch.Tensor]:
    images = {slot: pixels[:, index] for index, slot in enumerate(CAMERA_SLOTS)}
    images["right_wrist_0_rgb"] = torch.zeros_like(images[CAMERA_SLOTS[0]])
    return images


def student_observation(inputs: Inputs, batch: Mapping, device, augment) -> object:
    """Build the single student observation: perturbed images, possibly paraphrased prompt."""
    view = dict(batch)
    view["prompt"] = batch["prompt_perturbed"]
    return inputs.observation(view, image_key=PERTURBED, device=device, augment=augment)


def reference_observation(inputs: Inputs, batch: Mapping, student_obs, device, *, arm: str):
    """Teacher observation: the student observation, or both camera slots swapped to nominal."""
    if arm == "same_view":
        return student_obs
    if arm != MAIN_ARM:
        raise ValueError(f"{arm!r} has no paired reference view")
    pixels = device_tensor(batch[CLEAN], device, torch.float32).div_(127.5).sub_(1.0)
    return dataclasses.replace(student_obs, images=_images_from_pixels(pixels))


def view_observation(inputs: Inputs, batch: Mapping, device, view: str) -> object:
    """One branch of the paired protocol: its own images and its own instruction, no augmentation."""
    if view == "clean":
        image_key, prompt_key = CLEAN, "prompt"
    elif view == "perturbed":
        image_key, prompt_key = PERTURBED, "prompt_perturbed"
    else:
        raise ValueError(f"unknown view {view!r}; expected 'clean' or 'perturbed'")
    chosen = dict(batch)
    chosen["prompt"] = batch[prompt_key]
    return inputs.observation(chosen, image_key=image_key, device=device)


# --------------------------------------------------------------------------- steps

def direct_step(net, reference_net, model, inputs: Inputs, batch: Mapping, device, *,
                arm: str, weight: float, online_aug_prob: float,
                flow: tuple[torch.Tensor, torch.Tensor] | None = None, mark=None):
    """One microbatch forward: student FM plus (when active) the EMA reference forward."""
    actions = inputs.actions(batch, device)
    rows = actions.shape[0]
    noise, time = flow if flow is not None else (
        model.sample_noise(actions.shape, device), model.sample_time(rows, device))
    x_t, u_t = flow_terms(actions, noise, time)
    clean = torch.zeros(rows, dtype=torch.bool, device=device)
    augment = online_augmentation(clean, batch["prompt"], online_aug_prob, device)
    student_obs = student_observation(inputs, batch, device, augment)
    if mark is not None:
        mark("student_input")
    student_out = net(student_obs, x_t, time)
    if mark is not None:
        mark("student_forward")
    demo_row = demo_row_loss(student_out, u_t)

    active = weight > 0.0 and arm != "augfm"
    if not active:
        return DirectTerms(demo_row, torch.zeros(rows, device=device), False)
    teacher_obs = reference_observation(inputs, batch, student_obs, device, arm=arm)
    if mark is not None:
        mark("fm_and_teacher_input")
    with torch.inference_mode():
        reference_out = reference_net(teacher_obs, x_t, time)
    if mark is not None:
        mark("teacher_forward")
    return DirectTerms(demo_row, sd_row_loss(student_out, reference_out), True)


def paired_step(
    net,
    model,
    inputs: Inputs,
    batch: Mapping,
    device,
    *,
    views: Sequence[str],
    paired_loss: str | None = None,
    weight: float = 0.0,
    mask: torch.Tensor | None = None,
    flow: tuple[torch.Tensor, torch.Tensor] | None = None,
    mark=None,
) -> PairedTerms:
    """One microbatch of a paired-protocol arm.

    Both branches share the online model, the action chunk, the Gaussian noise and the flow
    time.  With two views they are concatenated into a single ``(2B,)`` observation and run as
    one batched forward -- the same FLOPs as two calls with one compile graph, one DDP
    backward and wider GEMMs.  Neither branch is wrapped in ``inference_mode``: each needs the
    graph for its own FM term and for its own side of the between-branch term; only the
    teacher side and the alignment weight are detached inside the auxiliary loss.
    """
    if len(views) not in (1, 2):
        raise ValueError(f"expected one or two views, got {views}")
    actions = inputs.actions(batch, device)
    rows = actions.shape[0]
    noise, time = flow if flow is not None else (
        model.sample_noise(actions.shape, device), model.sample_time(rows, device))
    x_t, u_t = flow_terms(actions, noise, time)
    if len(views) == 2:
        valid = action_mask(batch, device)
        if valid is not None:
            mask = valid if mask is None else mask.to(device=device) * valid
        observation = inputs.paired_observation(batch, device=device)
        x_in = x_t.repeat(2, 1, 1)
        t_in = time.repeat(2)
    else:
        observation = view_observation(inputs, batch, device, views[0])
        x_in, t_in = x_t, time
    if mark is not None:
        mark("paired_input")
    outputs = net(observation, x_in, t_in)
    if mark is not None:
        mark("paired_forward")
    if len(views) == 2:
        clean_out, perturbed_out = outputs[:rows], outputs[rows:]
    else:
        clean_out, perturbed_out = ((outputs, None) if views[0] == "clean" else (None, outputs))

    zeros = torch.zeros(rows, device=actions.device, dtype=torch.float32)
    clean_row = demo_row_loss(clean_out, u_t) if clean_out is not None else zeros
    perturbed_row = demo_row_loss(perturbed_out, u_t) if perturbed_out is not None else zeros
    fm_row = 0.5 * (clean_row + perturbed_row) if len(views) == 2 else clean_row + perturbed_row

    weight_row, active_row, gap_row = zeros, torch.zeros(rows, dtype=torch.bool, device=zeros.device), zeros
    if len(views) != 2:
        sd_row = zeros
    elif paired_loss is None or weight <= 0.0:
        # C and the FM-only warmup of D/E still have a measurable divergence.
        # This statistic never contributes a gradient or an extra forward.
        gap_row = bidirectional_mse_row(clean_out.detach(), perturbed_out.detach(), mask=mask)
        sd_row = zeros
    elif paired_loss == "mse":
        sd_row = bidirectional_mse_row(clean_out, perturbed_out, mask=mask)
        gap_row = sd_row.detach()
    elif paired_loss == "msd":
        terms = mutual_sd_terms(clean_out, perturbed_out, u_t, mask=mask)
        sd_row, weight_row, active_row, gap_row = (
            terms.sd_row, terms.weight, terms.active, terms.gap_row)
    else:
        raise ValueError(f"unknown paired loss {paired_loss!r}")

    return PairedTerms(fm_row=fm_row, clean_row=clean_row, perturbed_row=perturbed_row,
                       sd_row=sd_row, weight_row=weight_row, active_row=active_row,
                       gap_row=gap_row, views=len(views))


@dataclasses.dataclass(frozen=True)
class DirectTerms:
    """One microbatch's forward terms; ``reference_forward`` records whether the teacher ran."""

    demo_row: torch.Tensor
    sd_row: torch.Tensor
    reference_forward: bool
