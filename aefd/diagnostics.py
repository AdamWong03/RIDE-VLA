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
    action_mask,
    bidirectional_mse_row,
    demo_row_loss,
    flow_terms,
    mutual_sd_terms,
    mutual_sd_v3_terms,
    paired_mse_rows_v3,
    reference_observation,
    sample_v3_flow,
    sd_row_loss,
    student_observation,
    symmetric_sd_v3,
)
from aefd.optim import _partition_parameters

_GRAD_CHUNK = 64 * 2**20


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
                            online_aug_prob: float) -> list[PreparedBatch]:
    prepared = []
    for _ in range(accum):
        batch = next(batches)
        actions = inputs.actions(batch, device)
        rows = actions.shape[0]
        noise = model.sample_noise(actions.shape, device)
        time = model.sample_time(rows, device)
        x_t, u_t = flow_terms(actions, noise, time)
        clean = torch.zeros(rows, dtype=torch.bool, device=device)
        augment = online_augmentation(clean, batch["prompt"], online_aug_prob, device)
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
        # Never square a DDP bucket view in place, or cast a whole embedding.
        for part in parameter.grad.detach().reshape(-1).split(_GRAD_CHUNK):
            square = part.to(dtype=torch.float32, copy=True).square_().sum()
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
                    accum: int, arm: str, weight: float, online_aug_prob: float) -> dict:
    """Measure teacher view errors and SD/FM gradient geometry without touching the training RNG."""
    with preserved_rng():
        try:
            prepared = prepare_effective_batch(batches, accum=accum, model=model, inputs=inputs,
                                               device=device, arm=arm, online_aug_prob=online_aug_prob)
            teacher = teacher_view_errors(student_net, reference_net, prepared, arm=arm, device=device,
                                          world=world)
            geometry = gradient_geometry(student, student_net, reference_net, prepared,
                                         device=device, weight=weight, world=world)
        finally:
            student.zero_grad(set_to_none=True)
    return {"teacher": teacher, "gradient": geometry}


# --------------------------------------------------------------------------- paired arms
#
# The paired-protocol arms have no EMA teacher.  Their diagnostics compare the two online
# branches (clean and perturbed view of the same state), summarise the alignment weight the
# objective chose, measure the sampled-action error of each branch and the raw FM-vs-SD
# gradient geometry.  All of it runs on one independent effective batch under preserved_rng.

@dataclasses.dataclass(frozen=True)
class PreparedPair:
    """One prepared microbatch: flow tensors, target actions, observation and supervised views."""

    x_t: torch.Tensor
    u_t: torch.Tensor
    time: torch.Tensor
    actions: torch.Tensor
    observation: object
    views: tuple[str, ...]
    mask: torch.Tensor | None = None


def prepare_paired_batch(batches, *, accum: int, model, inputs, device,
                         views: tuple[str, ...]) -> list[PreparedPair]:
    from aefd.objective import flow_terms, view_observation

    prepared = []
    for _ in range(accum):
        batch = next(batches)
        actions = inputs.actions(batch, device)
        rows = actions.shape[0]
        noise = model.sample_noise(actions.shape, device)
        time = model.sample_time(rows, device)
        x_t, u_t = flow_terms(actions, noise, time)
        if len(views) == 2:
            observation = inputs.paired_observation(batch, device=device)
        else:
            observation = view_observation(inputs, batch, device, views[0])
        prepared.append(PreparedPair(x_t=x_t, u_t=u_t, time=time, actions=actions,
                                     observation=observation, views=tuple(views), mask=action_mask(batch, device)))
    return prepared


def _pair_outputs(net, item: PreparedPair):
    """Velocity predictions of both branches (``None`` for an unsupervised view)."""
    if len(item.views) == 2:
        rows = item.actions.shape[0]
        out = net(item.observation, item.x_t.repeat(2, 1, 1), item.time.repeat(2))
        return out[:rows], out[rows:]
    out = net(item.observation, item.x_t, item.time)
    return (out, None) if item.views[0] == "clean" else (None, out)


def _gather_arrays(values: torch.Tensor, world: int) -> np.ndarray:
    array = values.detach().to("cpu", torch.float64).numpy()
    if world > 1 and dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, array)
        array = np.concatenate(gathered)
    return array


def _gather_scalars(values: dict[str, torch.Tensor], device, world: int) -> dict[str, float]:
    if world > 1 and dist.is_initialized():
        keys = sorted(values)
        stacked = torch.stack([values[key].detach().float() for key in keys])
        dist.all_reduce(stacked)
        values = dict(zip(keys, stacked, strict=True))
    return dict(zip(values, torch.stack(list(values.values())).tolist(), strict=True))


@torch.no_grad()
def paired_view_errors(student_net, prepared: list[PreparedPair], *, device,
                       world: int = 1) -> dict:
    """Per-view 7-channel velocity error, branch divergence and alignment-weight statistics."""
    sums = {name: torch.zeros((), device=device) for name in prepared[0].views}
    rows = 0
    gaps, weights, active_rows = [], [], []

    for item in prepared:
        clean, perturbed = _pair_outputs(student_net, item)
        rows += item.actions.shape[0]
        for name, output in (("clean", clean), ("perturbed", perturbed)):
            if output is not None:
                sums[name] += bidirectional_mse_row(output, item.u_t, mask=item.mask).sum()
        if clean is not None and perturbed is not None:
            terms = mutual_sd_terms(clean, perturbed, item.u_t, mask=item.mask)
            gaps.append(terms.gap_row)
            weights.append(terms.weight)
            active_rows.append(terms.active)

    values = _gather_scalars(sums, device, world)
    rows *= world  # All ranks use equal, complete microbatches.
    report = {
        "rows": rows,
        "scope": "training_distribution_diagnostic",
        "loss": "mse7_velocity",
        **{f"{name}_mse7": value / rows for name, value in values.items()},
    }
    if gaps:
        gap = _gather_arrays(torch.cat(gaps), world)
        weight = _gather_arrays(torch.cat(weights), world)
        active = _gather_arrays(torch.cat(active_rows).float(), world) > 0.5
        report["gap_mse7"] = float(gap.mean()) if gap.size else 0.0
        if active.any():
            active_weight = weight[active]
            active_gap = gap[active]
            interior = (active_weight > 0.0) & (active_weight < 1.0)
            total_gap = float(active_gap.sum())
            report |= {
                "weight_mean": float(active_weight.mean()),
                "weight_std": float(active_weight.std()),
                "weight_p10": float(np.quantile(active_weight, 0.1)),
                "weight_p50": float(np.quantile(active_weight, 0.5)),
                "weight_p90": float(np.quantile(active_weight, 0.9)),
                "weight_zero_share": float((active_weight == 0.0).mean()),
                "weight_one_share": float((active_weight == 1.0).mean()),
                "weight_interior_share": float(interior.mean()),
                "gap_interior_share": (float(active_gap[interior].sum()) / total_gap
                                       if total_gap > 0.0 else 0.0),
                "active_rows": int(active.sum()),
            }
        else:
            report["active_rows"] = 0
    return report


@torch.inference_mode()
def sampled_action_errors(student_net, prepared: list[PreparedPair], *, num_steps: int = 10,
                          action_stats=None, device, world: int = 1) -> dict:
    """Euler-sample both branches from the same initial noise and score the expert chunk.

    The chunk is compared in physical action units on the first five executed steps and the
    six motion channels (and reported for all seven).  Both branches start from the same noise
    and share every Euler step, matching the training forward's shared flow coordinates.
    """
    sums = {f"{name}_sampled_mse{channels}": torch.zeros((), device=device)
            for name in prepared[0].views for channels in (6, 7)}
    # In prediction minus target the quantile inverse's offset cancels.
    scale = 1.0
    if action_stats is not None:
        def stat(name):
            value = getattr(action_stats, name, None)
            if value is None:
                value = action_stats[name]
            return torch.as_tensor(np.asarray(value)[:7], device=device, dtype=torch.float32)

        scale = (stat("q99") - stat("q01")) * 0.5
    dt = -1.0 / num_steps
    for item in prepared:
        rows = item.actions.shape[0]
        x = torch.randn(item.actions.shape, dtype=torch.float32, device=device)
        time = torch.ones((rows,), dtype=torch.float32, device=device)
        two = len(item.views) == 2
        x_in = x.repeat(2, 1, 1) if two else x
        for _ in range(num_steps):
            t_in = time.repeat(2) if two else time
            velocity = student_net(item.observation, x_in, t_in)
            x_in = x_in + dt * velocity
            time = time + dt
        clean = x_in[:rows] if two else (x_in if item.views[0] == "clean" else None)
        perturbed = x_in[rows:] if two else (x_in if item.views[0] == "perturbed" else None)
        target = item.actions[:, :5, :7].float() * scale
        mask = None if item.mask is None else item.mask[:, :5]
        for name, value in (("clean", clean), ("perturbed", perturbed)):
            if value is None:
                continue
            output = value[:, :5, :7].float() * scale
            for channels in (6, 7):
                sums[f"{name}_sampled_mse{channels}"] += bidirectional_mse_row(
                    output, target, mask=mask, channels=channels).sum()
    values = _gather_scalars(sums, device, world)
    total = sum(item.actions.shape[0] for item in prepared) * world
    return {"num_steps": num_steps, "scope": "training_distribution_diagnostic", "rows": total,
            **{name: value / total for name, value in values.items()}}


def _paired_gradient_snapshot(student, world):
    """The averaged FM gradient is identical on each rank. Store each tensor only once."""
    named = {name: p for name, p in student.named_parameters() if p.requires_grad}
    owners = _partition_parameters(list(named.values()), world)
    rank = dist.get_rank() if world > 1 else 0
    return {name: parameter.grad.detach().to("cpu", copy=True)
            for (name, parameter), owner in zip(named.items(), owners, strict=True)
            if owner == rank and parameter.grad is not None}


def _paired_gradient_dot(student, fm_grads, device, *, chunk_elements=_GRAD_CHUNK, world=1) -> float:
    """Compute the FP32 dot without materializing two full embedding-sized casts."""
    dot = torch.zeros((), device=device)
    for name, parameter in student.named_parameters():
        fm_grad = fm_grads.get(name)
        if parameter.grad is None or fm_grad is None:
            continue
        left = fm_grad.reshape(-1).split(chunk_elements)
        right = parameter.grad.detach().reshape(-1).split(chunk_elements)
        for fm, sd in zip(left, right, strict=True):
            dot += torch.dot(fm.to(device=device, dtype=torch.float32), sd.float())
    if world > 1:
        dist.all_reduce(dot)
    return float(dot)


def paired_gradient_geometry(student, student_net, prepared: list[PreparedPair], *,
                             paired_loss: str | None, weight: float, device,
                             world: int) -> dict:
    """Raw paired-FM and auxiliary gradient norms, ratio and cosine on one effective batch."""
    parameters = [parameter for parameter in student.parameters() if parameter.requires_grad]
    microbatches = len(prepared)
    # DDP and multi-microbatch reduce-scatter retain gradient views. When a
    # single backward has released them, free the FM gradients before the SD
    # forward as well. Only the CPU snapshot is needed for the dot product.
    distributed = world > 1 and dist.is_initialized()
    reuse = distributed and any(p.grad is not None for p in parameters)
    student.zero_grad(set_to_none=not reuse)
    for item in prepared:
        clean, perturbed = _pair_outputs(student_net, item)
        if clean is not None and perturbed is not None:
            loss = 0.5 * (demo_row_loss(clean, item.u_t) + demo_row_loss(perturbed, item.u_t))
        elif clean is not None:
            loss = demo_row_loss(clean, item.u_t)
        else:
            loss = demo_row_loss(perturbed, item.u_t)
        (loss.mean() / microbatches).backward()
    _average_gradients(parameters, world)
    fm_norm = _grad_norm(parameters)
    compare = paired_loss is not None and weight > 0.0
    sd_norm, dot_value = 0.0, 0.0
    if compare:
        # Only the cosine needs a snapshot. FM controls never use a second gradient.
        shards = world if distributed else 1
        fm_grads = _paired_gradient_snapshot(student, shards)
        student.zero_grad(set_to_none=not reuse)
        for item in prepared:
            clean, perturbed = _pair_outputs(student_net, item)
            if paired_loss == "mse":
                loss = bidirectional_mse_row(clean, perturbed, mask=item.mask)
            elif paired_loss == "msd":
                loss = mutual_sd_terms(clean, perturbed, item.u_t, mask=item.mask).sd_row
            else:
                raise ValueError(f"unknown paired loss {paired_loss!r}")
            (loss.mean() / microbatches).backward()
        _average_gradients(parameters, world)
        sd_norm = _grad_norm(parameters)
        dot_value = _paired_gradient_dot(student, fm_grads, device, world=shards)
    student.zero_grad(set_to_none=not (reuse and microbatches > 1))

    defined = paired_loss is not None and fm_norm > 0.0 and sd_norm > 0.0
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
        "rows": sum(item.u_t.shape[0] for item in prepared) * world,
    }


def run_paired_diagnostics(*, student, student_net, model, inputs, batches, device, world,
                           accum: int, views: tuple[str, ...], paired_loss: str | None,
                           weight: float, gradient_net=None) -> dict:
    """Paired-arm diagnostics on one independent effective batch without touching the RNG."""
    with preserved_rng():
        try:
            prepared = prepare_paired_batch(batches, accum=accum, model=model, inputs=inputs,
                                            device=device, views=views)
            report = paired_view_errors(student_net, prepared, device=device, world=world)
            sample = sampled_action_errors(student_net, prepared, num_steps=10,
                                           action_stats=inputs.norm_stats.get("actions"),
                                           device=device, world=world)
            # Use the same compiled, unwrapped training graph for gradients
            # when available. Eager backward can exceed the training peak at
            # large microbatches. Inference needs no second compiled graph.
            net = student_net if gradient_net is None else gradient_net
            geometry = paired_gradient_geometry(student, net, prepared,
                                                paired_loss=paired_loss, weight=weight,
                                                device=device, world=world)
        except BaseException:
            student.zero_grad(set_to_none=True)
            raise
    return {"views": report, "sampled": sample, "gradient": geometry}


# --------------------------------------------------------------------------- paired camera v3

@dataclasses.dataclass(frozen=True)
class PreparedPairV3:
    """One v3 microbatch: K flow samples, the shared explicit observation and mask."""

    x_t: torch.Tensor
    u_t: torch.Tensor
    time: torch.Tensor
    actions: torch.Tensor
    observation: object
    views: tuple[str, ...]
    mask: torch.Tensor | None
    samples: int
    time_beta: tuple[float, float]
    shrink: float


def prepare_paired_batch_v3(batches, *, accum: int, model, inputs, device,
                            views: tuple[str, ...], samples: int = 2,
                            time_beta: tuple[float, float] = (2.0, 3.0),
                            shrink: float = 0.5,
                            color_jitter: bool = True,
                            dual_prompt: bool = False) -> list[PreparedPairV3]:
    prepared = []
    for _ in range(accum):
        batch = next(batches)
        actions = inputs.actions(batch, device)
        rows = actions.shape[0]
        noise, time = sample_v3_flow(rows, tuple(actions.shape[1:]), model, device,
                                     samples=samples, time_beta=time_beta)
        t = time[..., None, None].to(dtype=actions.dtype)
        x_t = t * noise.to(dtype=actions.dtype) + (1.0 - t) * actions.unsqueeze(0)
        u_t = noise.to(dtype=actions.dtype) - actions.unsqueeze(0)
        if color_jitter and not dual_prompt:
            observation = inputs.paired_camera_observation(batch, device=device)
        else:
            observation = inputs.paired_camera_observation(
                batch, device=device, color_jitter=color_jitter, dual_prompt=dual_prompt)
        prepared.append(PreparedPairV3(
            x_t=x_t, u_t=u_t, time=time, actions=actions, observation=observation,
            views=tuple(views), mask=action_mask(batch, device), samples=int(samples),
            time_beta=tuple(time_beta), shrink=float(shrink)))
    return prepared


def _pair_outputs_v3(net, item: PreparedPairV3):
    """``(K, B, H, A)`` clean and perturbed velocities."""
    rows = item.actions.shape[0]
    x_views = torch.cat((item.x_t, item.x_t), dim=1)
    t_views = torch.cat((item.time, item.time), dim=1)
    outputs = net(item.observation, x_views, t_views)
    if outputs.ndim != 4 or outputs.shape[0] != item.samples or outputs.shape[1] != 2 * rows:
        raise ValueError(f"v3 forward must return [K,2B,H,A], got {tuple(outputs.shape)}")
    return outputs[:, :rows], outputs[:, rows:]


def _v3_time_bins(samples: np.ndarray) -> list[dict]:
    """Per-draw projection and shared pair weight in five equal time intervals."""
    time, active, alpha, weight = samples.T
    groups = np.minimum((time * 5).astype(int), 4)
    report = []
    for index in range(5):
        selected = groups == index
        valid = selected & (active > 0.5)
        total, count = int(selected.sum()), int(valid.sum())
        report.append({
            "t_min": index / 5, "t_max": (index + 1) / 5, "samples": total, "active": count,
            "active_fraction": count / total if total else None,
            "alpha_k_mean": float(alpha[valid].mean()) if count else None,
            "weight_mean": float(weight[valid].mean()) if count else None,
        })
    return report


@torch.no_grad()
def paired_view_errors_v3(student_net, prepared: list[PreparedPairV3], *, device,
                          world: int = 1) -> dict:
    """v3 FM errors, unweighted gap, raw alpha and shrunk weight distributions."""
    sums = {name: torch.zeros((), device=device) for name in ("clean", "perturbed")}
    rows = 0
    pairs, draws = [], []
    for item in prepared:
        clean, perturbed = _pair_outputs_v3(student_net, item)
        rows += item.actions.shape[0]
        sums["clean"] += paired_mse_rows_v3(clean, item.u_t, mask=item.mask).mean(dim=0).sum()
        sums["perturbed"] += paired_mse_rows_v3(perturbed, item.u_t, mask=item.mask).mean(dim=0).sum()
        terms = mutual_sd_v3_terms(clean, perturbed, item.u_t, mask=item.mask, shrink=item.shrink)
        pairs.append(torch.stack((terms.gap_row, terms.alpha_row, terms.weight_row, terms.active_samples,
                                  terms.both_active_row, terms.direction_agree_row), dim=-1))
        draws.append(torch.stack((item.time, terms.active_k, terms.alpha_k,
                                  terms.weight_row.expand_as(item.time)), dim=-1).flatten(0, 1))
    values = _gather_scalars(sums, device, world)
    rows *= world
    report = {
        "rows": rows,
        "scope": "training_distribution_diagnostic",
        "loss": "mse7_velocity",
        "clean_mse7": float(values["clean"] / max(1, rows)),
        "perturbed_mse7": float(values["perturbed"] / max(1, rows)),
    }
    if pairs:
        gap, alpha, weight, active_count, both, agree = _gather_arrays(torch.cat(pairs), world).T
        active = active_count > 0
        report["time_bins"] = _v3_time_bins(_gather_arrays(torch.cat(draws), world))
        samples = prepared[0].samples
        report["gap_mse7"] = float(gap.mean()) if gap.size else 0.0
        report["active_rows"] = int(active.sum())
        report["active_samples"] = int(active_count.sum())
        report["active_sample_fraction"] = (
            float(active_count.sum()) / (rows * samples) if rows and samples else 0.0)
        report["both_active_rows"] = int(both.sum())
        report["direction_agree_rate"] = float(agree.sum() / both.sum()) if both.sum() > 0 else 0.0
        if active.any():
            active_weight = weight[active]
            active_alpha = alpha[active]
            active_gap = gap[active]
            interior = (active_weight > 0.0) & (active_weight < 1.0)
            total_gap = float(active_gap.sum())
            report |= {
                "alpha_mean": float(active_alpha.mean()),
                "alpha_std": float(active_alpha.std()),
                "alpha_p10": float(np.quantile(active_alpha, 0.1)),
                "alpha_p50": float(np.quantile(active_alpha, 0.5)),
                "alpha_p90": float(np.quantile(active_alpha, 0.9)),
                "alpha_zero_share": float((active_alpha == 0.0).mean()),
                "alpha_one_share": float((active_alpha == 1.0).mean()),
                "weight_mean": float(active_weight.mean()),
                "weight_std": float(active_weight.std()),
                "weight_p10": float(np.quantile(active_weight, 0.1)),
                "weight_p50": float(np.quantile(active_weight, 0.5)),
                "weight_p90": float(np.quantile(active_weight, 0.9)),
                "weight_zero_share": float((active_weight == 0.0).mean()),
                "weight_one_share": float((active_weight == 1.0).mean()),
                "weight_interior_share": float(interior.mean()),
                "gap_interior_share": (float(active_gap[interior].sum()) / total_gap
                                       if total_gap > 0.0 else 0.0),
            }
    return report


@torch.inference_mode()
def sampled_action_errors_v3(student_net, prepared: list[PreparedPairV3], *, num_steps: int = 10,
                             action_stats=None, device, world: int = 1) -> dict:
    """Euler-sample both v3 views from one shared start noise and score physical chunks."""
    sums = {f"{name}_sampled_mse{channels}": torch.zeros((), device=device)
            for name in ("clean", "perturbed") for channels in (6, 7)}
    scale = 1.0
    if action_stats is not None:
        def stat(name):
            value = getattr(action_stats, name, None)
            if value is None:
                value = action_stats[name]
            return torch.as_tensor(np.asarray(value)[:7], device=device, dtype=torch.float32)

        scale = (stat("q99") - stat("q01")) * 0.5
    dt = -1.0 / num_steps
    for item in prepared:
        rows = item.actions.shape[0]
        x = torch.randn(item.actions.shape, dtype=torch.float32, device=device)
        time = torch.ones((rows,), dtype=torch.float32, device=device)
        x_in = x.repeat(2, 1, 1)
        for _ in range(num_steps):
            t_in = time.repeat(2)
            velocity = student_net(item.observation, x_in, t_in)
            x_in = x_in + dt * velocity
            time = time + dt
        clean = x_in[:rows, :5, :7].float() * scale
        perturbed = x_in[rows:, :5, :7].float() * scale
        target = item.actions[:, :5, :7].float() * scale
        mask = None if item.mask is None else item.mask[:, :5]
        for name, value in (("clean", clean), ("perturbed", perturbed)):
            for channels in (6, 7):
                sums[f"{name}_sampled_mse{channels}"] += bidirectional_mse_row(
                    value, target, mask=mask, channels=channels).sum()
    values = _gather_scalars(sums, device, world)
    total = sum(item.actions.shape[0] for item in prepared) * world
    return {"num_steps": num_steps, "scope": "training_distribution_diagnostic", "rows": total,
            **{name: value / max(1, total) for name, value in values.items()}}


def paired_gradient_geometry_v3(student, student_net, prepared: list[PreparedPairV3], *,
                                paired_loss: str | None, weight: float, device,
                                world: int, perturbed_fm_weight: float = 1.0) -> dict:
    """v3 raw FM and auxiliary gradient norms, ratio and cosine on one effective batch."""
    parameters = [parameter for parameter in student.parameters() if parameter.requires_grad]
    microbatches = len(prepared)
    distributed = world > 1 and dist.is_initialized()
    reuse = distributed and any(p.grad is not None for p in parameters)
    student.zero_grad(set_to_none=not reuse)
    for item in prepared:
        clean, perturbed = _pair_outputs_v3(student_net, item)
        clean_row = demo_row_loss(clean, item.u_t).mean(0)
        perturbed_row = demo_row_loss(perturbed, item.u_t).mean(0)
        if perturbed_fm_weight == 1.0:
            loss = 0.5 * (clean_row.mean() + perturbed_row.mean())
        else:
            loss = ((clean_row.mean() + perturbed_fm_weight * perturbed_row.mean())
                    / (1.0 + perturbed_fm_weight))
        (loss / microbatches).backward()
    _average_gradients(parameters, world)
    fm_norm = _grad_norm(parameters)
    compare = paired_loss is not None and weight > 0.0
    sd_norm, dot_value = 0.0, 0.0
    if compare:
        shards = world if distributed else 1
        fm_grads = _paired_gradient_snapshot(student, shards)
        student.zero_grad(set_to_none=not reuse)
        for item in prepared:
            clean, perturbed = _pair_outputs_v3(student_net, item)
            if paired_loss == "mse":
                loss = symmetric_sd_v3(paired_mse_rows_v3(clean, perturbed, mask=item.mask)).mean()
            elif paired_loss == "msd":
                loss = mutual_sd_v3_terms(clean, perturbed, item.u_t, mask=item.mask,
                                          shrink=item.shrink).sd_row.mean()
            else:
                raise ValueError(f"unknown paired loss {paired_loss!r}")
            (loss / microbatches).backward()
        _average_gradients(parameters, world)
        sd_norm = _grad_norm(parameters)
        dot_value = _paired_gradient_dot(student, fm_grads, device, world=shards)
    student.zero_grad(set_to_none=not (reuse and microbatches > 1))

    defined = paired_loss is not None and fm_norm > 0.0 and sd_norm > 0.0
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
        "rows": sum(item.actions.shape[0] for item in prepared) * world,
    }


def run_paired_diagnostics_v3(*, student, student_net, model, inputs, batches, device, world,
                              accum: int, views: tuple[str, ...], paired_loss: str | None,
                              weight: float, samples: int = 2,
                              time_beta: tuple[float, float] = (2.0, 3.0),
                              shrink: float = 0.5, gradient_net=None,
                              color_jitter: bool = True,
                              dual_prompt: bool = False,
                              perturbed_fm_weight: float = 1.0) -> dict:
    """v3 paired-arm diagnostics on one independent effective batch without touching the RNG."""
    with preserved_rng():
        try:
            prepared = prepare_paired_batch_v3(
                batches, accum=accum, model=model, inputs=inputs, device=device,
                views=views, samples=samples, time_beta=time_beta, shrink=shrink,
                color_jitter=color_jitter, dual_prompt=dual_prompt)
            report = paired_view_errors_v3(student_net, prepared, device=device, world=world)
            sample = sampled_action_errors_v3(
                student_net, prepared, num_steps=10,
                action_stats=inputs.norm_stats.get("actions"), device=device, world=world)
            net = student_net if gradient_net is None else gradient_net
            geometry = paired_gradient_geometry_v3(
                student, net, prepared, paired_loss=paired_loss, weight=weight,
                device=device, world=world, perturbed_fm_weight=perturbed_fm_weight)
        except BaseException:
            student.zero_grad(set_to_none=True)
            raise
    return {"views": report, "sampled": sample, "gradient": geometry,
            "flow_samples": int(samples), "time_beta": list(time_beta)}
