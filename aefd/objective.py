"""Loss terms and matched observation views for the direct-from-Base objective."""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import torch

from aefd.arms import MAIN_ARM
from aefd.model import (
    ACTION_DIM_REAL,
    CAMERA_SLOTS,
    CLEAN,
    PAD_SLOT,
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
    """Per-row self-distillation loss on the seven real action channels; target detached."""
    if velocity_out.shape != reference.shape or velocity_out.ndim != 3 or velocity_out.shape[-1] < ACTION_DIM_REAL:
        raise ValueError("SD requires matching [B, H, A] tensors with at least seven channels")
    return (velocity_out[..., :ACTION_DIM_REAL] - reference.detach()[..., :ACTION_DIM_REAL]).pow(2).mean(dim=(1, 2))


def total_row_loss(demo_row: torch.Tensor, sd_row: torch.Tensor, weight: float) -> torch.Tensor:
    return demo_row + weight * sd_row


def _images_from_pixels(pixels: torch.Tensor) -> dict[str, torch.Tensor]:
    images = {slot: pixels[:, index] for index, slot in enumerate(CAMERA_SLOTS)}
    images[PAD_SLOT] = torch.zeros_like(images[CAMERA_SLOTS[0]])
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


def direct_step(net, reference_net, model, inputs: Inputs, batch: Mapping, device, *,
                arm: str, weight: float, online_aug_prob: float,
                flow: tuple[torch.Tensor, torch.Tensor] | None = None, mark=None,
                augment_slots: Sequence[bool] | torch.Tensor | None = None):
    """One microbatch forward: student FM plus (when active) the EMA reference forward."""
    actions = inputs.actions(batch, device)
    rows = actions.shape[0]
    noise, time = flow if flow is not None else (
        model.sample_noise(actions.shape, device), model.sample_time(rows, device))
    x_t, u_t = flow_terms(actions, noise, time)
    clean = torch.zeros(rows, dtype=torch.bool, device=device)
    augment = online_augmentation(clean, batch["prompt"], online_aug_prob, device, slot_mask=augment_slots)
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


@dataclasses.dataclass(frozen=True)
class DirectTerms:
    """One microbatch's forward terms; ``reference_forward`` records whether the teacher ran."""

    demo_row: torch.Tensor
    sd_row: torch.Tensor
    reference_forward: bool
