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
    """Per-row demonstration flow-matching loss over all 32 action channels."""
    return (velocity_out - target).pow(2).mean(dim=(1, 2))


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
