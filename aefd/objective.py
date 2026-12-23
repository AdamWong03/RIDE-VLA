"""Full flow matching, with optional frozen-policy velocity supervision."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional

from aefd.flow import Observation
from aefd.recipe import ACTION_DIM, CONTROL_DIM, RECIPE, Arm


@dataclass(frozen=True)
class Batch:
    student: Observation
    teacher: Observation | None
    actions: torch.Tensor
    clean: torch.Tensor
    augmented: torch.Tensor


def pixels_on(images: torch.Tensor, device) -> torch.Tensor:
    return images.to(device, non_blocking=True).float().div_(127.5).sub_(1.0)


def augment(pixels, apply, protected, generator):
    """Share photometric changes across cameras, add sensor noise only to agentview."""
    n = len(pixels)
    shape = (n, 1, 1, 1, 1)
    u = torch.rand((6, *shape), device=pixels.device, generator=generator)
    brightness = 0.7 + 0.6 * u[0]
    contrast = 0.6 + 0.8 * u[1]
    gamma = 0.8 + 0.45 * u[2]
    saturation = torch.where(protected.view(shape), 1.0, 0.5 + u[3])
    sigma = 0.02 * u[4] * (u[5] < 0.3)

    x = (pixels + 1.0) * 0.5 * brightness
    mean = x.mean(dim=(2, 3, 4), keepdim=True)
    x = ((x - mean) * contrast + mean).clamp_(0, 1).pow_(gamma)
    gray = x.mean(dim=2, keepdim=True)
    x = ((x - gray) * saturation + gray).mul_(2).sub_(1)
    noise = torch.randn(x[:, 0].shape, device=x.device, generator=generator)
    x[:, 0].addcmul_(noise, sigma[:, 0])
    return torch.where(apply.view(shape), x.clamp_(-1, 1), pixels)


def prepare_batch(raw, bank, arm: Arm, generator) -> Batch:
    device = bank.ids.device
    tasks = raw["task"].to(device, non_blocking=True)
    clean = raw["clean"].to(device, non_blocking=True)
    actions = raw["actions"].to(device, non_blocking=True)
    actions = functional.pad(actions, (0, ACTION_DIM - CONTROL_DIM))
    draws = torch.rand(clean.shape, device=device, generator=generator)
    applied = (~clean) & (draws < RECIPE.online_aug_prob)
    pixels = augment(pixels_on(raw["images"], device), applied, bank.protected[tasks], generator)
    student = Observation(pixels, bank.ids[tasks], bank.masks[tasks])
    teacher = None
    if arm is Arm.DIRECT_VEL:
        teacher = student._replace(pixels=pixels_on(raw["reference"], device))
    elif arm is Arm.SAME_VIEW:
        teacher = student
    return Batch(student, teacher, actions, clean, applied)


def flow_terms(actions, noise, time):
    t = time[:, None, None]
    return t * noise + (1 - t) * actions, noise - actions


def sample_flow(actions, generator):
    noise = torch.randn(actions.shape, device=actions.device, generator=generator)
    # Inverse CDF of Beta(1.5, 1) avoids a distribution object and GPU synchronization.
    uniform = torch.rand(len(actions), device=actions.device, generator=generator)
    time = uniform.pow_(2 / 3).mul_(0.999).add_(0.001)
    x_t, target = flow_terms(actions, noise, time)
    return x_t, time, target


def losses(student, teacher, batch: Batch, point) -> tuple[torch.Tensor, torch.Tensor]:
    x_t, time, target = point
    if (teacher is None) != (batch.teacher is None):
        raise ValueError("teacher and reference view must be supplied together")
    # Execute the frozen pass first, before materializing student activations.
    if teacher is not None:
        with torch.no_grad():
            reference = teacher(batch.teacher, x_t, time)
    prediction = student(batch.student, x_t, time)
    fm = functional.mse_loss(prediction, target)
    if teacher is None:
        return fm, fm.new_zeros(())
    error = prediction[..., :CONTROL_DIM] - reference[..., :CONTROL_DIM]
    per_row = error.square().mean(dim=(1, 2))
    sd = (per_row * ~batch.clean).mean() / (1 - RECIPE.clean_fm_prob)
    return fm, sd
