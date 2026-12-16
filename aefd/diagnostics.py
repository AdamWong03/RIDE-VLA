"""Training-distribution diagnostics at SD activation and full weight.

Uses one independent effective batch from the training cache and restores every RNG stream
afterwards.  This is not a held-out validation split.
"""
from __future__ import annotations

import contextlib
import dataclasses
import random

import numpy as np
import torch
import torch.distributed as dist

from aefd.arms import MAIN_ARM
from aefd.model import online_augmentation
from aefd.objective import (
    demo_row_loss,
    flow_terms,
    reference_observation,
    sd_row_loss,
    student_observation,
)


@dataclasses.dataclass(frozen=True)
class PreparedBatch:
    x_t: torch.Tensor
    u_t: torch.Tensor
    time: torch.Tensor
    student_obs: object
    reference_obs: object


@contextlib.contextmanager
def preserved_rng():
    """Snapshot and restore torch, NumPy, Python and local-CUDA RNG streams."""
    device = torch.cuda.current_device() if torch.cuda.is_available() else None
    state = (torch.get_rng_state(), np.random.get_state(), random.getstate(),
             torch.cuda.get_rng_state(device) if device is not None else None)
    try:
        yield
    finally:
        torch.set_rng_state(state[0])
        np.random.set_state(state[1])
        random.setstate(state[2])
        if state[3] is not None:
            torch.cuda.set_rng_state(state[3], device)


def prepare_effective_batch(batches, *, accum: int, model, inputs, device, arm: str,
                            online_aug_prob: float,
                            augment_slots=None) -> list[PreparedBatch]:
    prepared = []
    for _ in range(accum):
        batch = next(batches)
        actions = inputs.actions(batch, device)
        rows = actions.shape[0]
        noise = model.sample_noise(actions.shape, device)
        time = model.sample_time(rows, device)
        x_t, u_t = flow_terms(actions, noise, time)
        clean = torch.zeros(rows, dtype=torch.bool, device=device)
        augment = online_augmentation(clean, batch["prompt"], online_aug_prob, device, slot_mask=augment_slots)
        student_obs = student_observation(inputs, batch, device, augment)
        reference_obs = reference_observation(inputs, batch, student_obs, device, arm=arm)
        prepared.append(PreparedBatch(x_t=x_t, u_t=u_t, time=time,
                                      student_obs=student_obs, reference_obs=reference_obs))
    return prepared


@torch.no_grad()
def teacher_view_errors(student_net, reference_net, prepared: list[PreparedBatch], *, arm: str,
                        device, world: int = 1) -> dict:
    sums = {"student_perturbed": torch.zeros((), device=device),
            "teacher_perturbed": torch.zeros((), device=device),
            "teacher_nominal": torch.zeros((), device=device)}
    elements = 0
    for batch in prepared:
        student = student_net(batch.student_obs, batch.x_t, batch.time)
        teacher_p = reference_net(batch.student_obs, batch.x_t, batch.time)
        teacher_n = (reference_net(batch.reference_obs, batch.x_t, batch.time)
                     if arm == MAIN_ARM else teacher_p)
        target = batch.u_t[..., :7].float()
        for key, value in (("student_perturbed", student), ("teacher_perturbed", teacher_p),
                           ("teacher_nominal", teacher_n)):
            sums[key] += (value[..., :7].float() - target).pow(2).sum()
        elements += target.numel()
    rows = sum(batch.u_t.shape[0] for batch in prepared)
    if world > 1 and dist.is_initialized():
        for value in sums.values():
            dist.all_reduce(value)
        counts = torch.tensor([elements, rows], dtype=torch.float64, device=device)
        dist.all_reduce(counts)
        elements, rows = int(counts[0].item()), int(counts[1].item())
    values = {key: float(value / max(1, elements)) for key, value in sums.items()}
    values |= {
        "teacher_minus_student_perturbed": values["teacher_perturbed"] - values["student_perturbed"],
        "teacher_view_gain": values["teacher_perturbed"] - values["teacher_nominal"],
        "rows": rows,
        "scope": "training_distribution_diagnostic",
        "loss": "mse7_velocity",
    }
    return values


def _average_gradients(parameters, world: int) -> None:
    if world <= 1 or not dist.is_initialized():
        return
    for parameter in parameters:
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad)
            parameter.grad.div_(world)


def _grad_norm(parameters) -> float:
    total = None
    for parameter in parameters:
        if parameter.grad is None:
            continue
        square = parameter.grad.detach().float().pow(2).sum()
        total = square if total is None else total + square
    return float(total.sqrt()) if total is not None else 0.0


def gradient_geometry(student, student_net, reference_net, prepared: list[PreparedBatch], *,
                      device, weight: float, world: int) -> dict:
    """Raw FM and SD gradient norms, ratio and cosine on one effective batch before clipping.

    Each component is backpropagated separately on the same prepared rows and parameters, reduced
    across ranks before any norm or dot product is taken, and then cleared.  The reported cosine is
    between the raw FM and raw SD gradients; the weighted norm multiplies the SD norm by ``weight``
    (the cosine is unchanged by a positive scalar).
    """
    parameters = [parameter for parameter in student.parameters() if parameter.requires_grad]
    microbatches = len(prepared)
    student.zero_grad(set_to_none=True)
    for batch in prepared:
        velocity = student_net(batch.student_obs, batch.x_t, batch.time)
        (demo_row_loss(velocity, batch.u_t).mean() / microbatches).backward()
    _average_gradients(parameters, world)
    fm_norm = _grad_norm(parameters)
    fm_grads = {name: (parameter.grad.detach().to("cpu", copy=True)
                       if parameter.grad is not None else None)
                for name, parameter in student.named_parameters()}
    student.zero_grad(set_to_none=True)

    for batch in prepared:
        velocity = student_net(batch.student_obs, batch.x_t, batch.time)
        with torch.inference_mode():
            reference = reference_net(batch.reference_obs, batch.x_t, batch.time)
        (sd_row_loss(velocity, reference).mean() / microbatches).backward()
    _average_gradients(parameters, world)
    sd_norm = _grad_norm(parameters)
    dot = torch.zeros((), device=device)
    for name, parameter in student.named_parameters():
        fm_grad = fm_grads.get(name)
        if parameter.grad is None or fm_grad is None:
            continue
        dot = dot + torch.dot(fm_grad.to(device=device, dtype=torch.float32).reshape(-1),
                              parameter.grad.detach().float().reshape(-1))
    dot_value = float(dot)
    student.zero_grad(set_to_none=True)

    defined = fm_norm > 0.0 and sd_norm > 0.0
    cosine = dot_value / (fm_norm * sd_norm) if defined else None
    return {
        "multiplier": weight,
        "grad_norm_fm": fm_norm,
        "grad_norm_sd_raw": sd_norm,
        "grad_norm_sd_weighted": weight * sd_norm,
        "ratio_sd_raw_over_fm": sd_norm / fm_norm if fm_norm > 0.0 else None,
        "ratio_sd_weighted_over_fm": weight * sd_norm / fm_norm if fm_norm > 0.0 else None,
        "cosine": cosine,
        "cosine_defined": defined,
        "gradient_scope": "all_trainable_parameters",
        "reduction": "cross_rank_mean_before_norm_and_cosine",
        "scope": "training_distribution_diagnostic",
        "rows": sum(batch.u_t.shape[0] for batch in prepared),
    }


def run_diagnostics(*, student, student_net, reference_net, model, inputs, batches, device, world,
                    accum: int, arm: str, weight: float, online_aug_prob: float,
                    augment_slots=None) -> dict:
    """Measure teacher view errors and SD/FM gradient geometry without touching the training RNG."""
    with preserved_rng():
        try:
            prepared = prepare_effective_batch(batches, accum=accum, model=model, inputs=inputs,
                                               device=device, arm=arm, online_aug_prob=online_aug_prob,
                                               augment_slots=augment_slots)
            teacher = teacher_view_errors(student_net, reference_net, prepared, arm=arm, device=device,
                                          world=world)
            geometry = gradient_geometry(student, student_net, reference_net, prepared,
                                         device=device, weight=weight, world=world)
        finally:
            student.zero_grad(set_to_none=True)
    return {"teacher": teacher, "gradient": geometry}
