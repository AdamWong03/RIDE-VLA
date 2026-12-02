"""The AEFD trainer: demonstration flow matching plus action-expert functional distillation.

Method: docs/ECSD.md §1 (the objective), §4 (budget), §6 (interfaces), §8 (Gate C).

    PYTHONPATH=$ECSD_REPO torchrun --nproc_per_node 8 -m ecsd.train --init CKPT/ \
        --norm-stats norm_stats.json --data CACHE/ --out RUN/

One step, one flow state per row and three decodes of it:

* **student.** The student's VLM reads ``images_perturbed`` and its action expert returns
  ``v_S = D_S(z_S, x_t, t)``, regressed toward ``u_t`` -- the demonstration loss, unchanged, and the
  anchor of the run.
* **teacher reference.** The EMA weights on ``images_clean`` return ``v_T = D_T(z_T, x_t, t)``,
  under ``inference_mode``: a target, not a graph.
* **AEFD.** The *teacher's* action expert decodes the *student's* prefix: ``v_cross = D_T(z_S, x_t,
  t)``, and ``|v_cross - sg(v_T)|^2`` is the distillation term. The teacher's expert is frozen, so
  the gradient of that term lands on the student's visual-language stack -- which is the whole
  point: the term is defined by which representation differences the teacher's own decision
  function can see (docs §1).

Loss: ``L = L_FM + weight * L_AEFD``, the weight ramping 0 -> 0.2 over 1000 optimizer steps. The
teacher's decay ramps 0.99 -> 0.9995 over the first 5000, one EMA update per completed optimizer
step, and the teacher never sees a gradient.

Cost: one student joint pass (with the prefix stack kept, which gradient checkpointing retains
anyway), one teacher prefix pass, and two 8-token action-expert decodes. There is no action
sampling anywhere on the training path -- no Euler loop, no noise seeds, no acceptance filter
(docs §4.1).

No fallbacks (§6): a batch without its paired view is the producer's bug and fails in
``Inputs.observation``.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import json
import logging
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from torch import nn

from ecsd.data.pairset import PairedDataset, collate
from ecsd.data.space import DatasetSpace
from ecsd.model import (
    ACTION_DIM_REAL,
    CLEAN,
    PERTURBED,
    Inputs,
    PrefixNet,
    VelocityNet,
    build_model,
    cross_velocity,
    load_norm_stats,
    model_config,
    save_norm_stats,
)

log = logging.getLogger("ecsd.train")

#: openpi's asset id for LIBERO; ``serve_policy.py`` looks for the norm stats under it
ASSET_ID = "physical-intelligence/libero"
#: the AEFD weight once the warmup is over
AEFD_WEIGHT = 0.2
AEFD_WARMUP = 1000
EMA_START = 0.99
EMA_END = 0.9995
EMA_STEPS = 5000


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True, help="PyTorch checkpoint directory (model.safetensors)")
    p.add_argument("--norm-stats", required=True,
                   help="norm_stats.json (or its directory), used for state/action normalisation and checkpoint assets")
    p.add_argument("--data", required=True, help="episode cache with the same-state render variants")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=30_000,
                   help="optimizer steps (ignored by --calibrate-grad-share)")
    p.add_argument("--batch", type=int, default=64,
                   help="global batch of one micro-batch (8 rows/rank on 8xA100); effective batch is --batch x --accum")
    p.add_argument("--accum", type=int, default=1,
                   help="micro-batches accumulated per optimizer step. Memory is set by --batch, "
                        "the budget and the schedule are set by --batch x --accum, so a run that "
                        "does not fit in one micro-batch keeps the reference recipe's step count")
    # objective
    objective = p.add_mutually_exclusive_group()
    objective.add_argument("--aefd-weight", type=float, default=None,
                   help="weight of L_AEFD, added to L_FM (docs §1)")
    objective.add_argument("--aefd-calibration", type=Path,
                           help="use the weight from a corrected 7-channel grad_share.json")
    p.add_argument("--aefd-warmup", type=int, default=AEFD_WARMUP,
                   help="optimizer steps to ramp the AEFD weight over")
    p.add_argument("--clean-fm-prob", type=float, default=0.2,
                   help="fraction of rows fed images_clean to student FM (masked out of AEFD) to anchor clean views")
    p.add_argument("--ema", type=float, default=EMA_START, help="teacher decay at step 0")
    p.add_argument("--ema-end", type=float, default=EMA_END, help="teacher decay from --ema-steps on")
    p.add_argument("--ema-steps", type=int, default=EMA_STEPS, help="optimizer steps to ramp the decay over")
    # optimisation (openpi pi05_libero: AdamW b2 0.95, wd 1e-10, clip 1.0, peak 5e-5)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=5e-5, help="cosine floor; pi05_libero keeps it at peak")
    p.add_argument("--warmup", type=int, default=10_000,
                   help="openpi's pi05_libero warms up for a third of its 30k steps")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--action-horizon", type=int, default=10,
                   help="chunk length; openpi's pi05_libero predicts 10 and executes 5 of them")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=0,
                   help="also save student and EMA checkpoints every N steps (default 0: final only)")
    # performance knobs (§4.4): compile once, keep the graph's shape set constant
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                   help="torch.compile the student and the teacher's trunk: one graph each, compiled once")
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True,
                   help="activation checkpointing, decided once at startup (~30%% slower, much lower memory)")
    p.add_argument("--ddp-static-graph", action=argparse.BooleanOptionalAction, default=True,
                   help="DDP finds the unused parameters (pi0.5's two lm_heads) once instead of every step")
    p.add_argument("--ddp-bucket-view", action=argparse.BooleanOptionalAction, default=True,
                   help="let DDP hand out gradient views into one flat bucket")
    p.add_argument("--ddp-bucket-mb", type=int, default=100,
                   help="gradient all-reduce bucket size; 100-200 suits a 3.6b model on NVLink")
    p.add_argument("--paligemma-variant", default="gemma_2b")
    p.add_argument("--action-expert-variant", default="gemma_300m")
    # The state question is one contract, not two switches: OpenPI's pi05_libero entry turns the
    # discrete state prompt off, and a checkpoint trained with it on must be evaluated with it on.
    # Leaving this at None follows the entry. Before this flag existed, `Inputs` defaulted to True
    # while the config followed the entry (False), so the trainer wrote "State: <8 numbers>" into
    # every prompt and the evaluator, reading the recorded contract, did not -- the two arms of
    # 2026-11-29 trained and were evaluated under different prompts (fm8: 24.6% LIBERO-plus while
    # its own earlier arm at the same data scored 64.9% under the 220-280-300-520 budget).
    p.add_argument("--discrete-state", action=argparse.BooleanOptionalAction, default=None,
                   help="state prompt; None follows the OpenPI entry, else on/off explicitly")
    # gradient-share calibration (Gate C)
    p.add_argument("--calibrate-grad-share", type=int, default=0, metavar="N",
                   help="measure the AEFD/FM gradient-norm ratio over N steps, print the weight that puts "
                        "AEFD at --calibrate-target of the gradient, and exit without training")
    p.add_argument("--calibrate-target", type=float, default=0.15,
                   help="target AEFD share of the gradient norm (the previous project's 15%%)")
    args = p.parse_args(argv)
    if args.accum < 1:
        p.error("--accum must be at least 1")
    if args.steps <= 0 and not args.calibrate_grad_share:
        p.error("--steps must be positive unless --calibrate-grad-share is measuring a weight")
    if not 0 < args.calibrate_target < 1:
        p.error("--calibrate-target must be strictly between 0 and 1")
    if args.calibrate_grad_share < 0:
        p.error("--calibrate-grad-share must be nonnegative")
    if args.aefd_calibration:
        report = json.loads(args.aefd_calibration.read_text())
        if report.get("aefd_channels") != ACTION_DIM_REAL or report.get("loss") != "fm_plus_weight_aefd":
            p.error("calibration must use the corrected 7-channel additive objective; recalibrate")
        expected = weight_for_grad_share(report["aefd_per_demo"], report["target_share"])
        if not math.isclose(float(report["weight"]), expected, rel_tol=1e-6):
            p.error("calibration weight disagrees with its gradient ratio and target")
        args.aefd_weight = expected
    elif args.aefd_weight is None:
        args.aefd_weight = AEFD_WEIGHT
    if not math.isfinite(args.aefd_weight) or args.aefd_weight < 0:
        p.error("--aefd-weight must be finite and nonnegative")
    if not math.isfinite(args.clean_fm_prob) or not 0.0 <= args.clean_fm_prob < 1.0:
        p.error("--clean-fm-prob must be in [0, 1)")
    return args


# ----------------------------------------------------------------------------- schedules

def ema_decay(step: int, *, start: float = EMA_START, end: float = EMA_END, steps: int = EMA_STEPS) -> float:
    """The teacher's decay at optimizer step ``step``: ``start`` at 0, ``end`` from ``steps`` on."""
    return start + (end - start) * min(1.0, step / steps)


def aefd_weight(step: int, *, weight: float = AEFD_WEIGHT, warmup: int = AEFD_WARMUP) -> float:
    """The AEFD weight at optimizer step ``step``: 0 at 0, ``weight`` from ``warmup`` on."""
    return weight * min(1.0, step / warmup)


# ----------------------------------------------------------------------------- loss

def flow_terms(actions: torch.Tensor, noise: torch.Tensor, time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """openpi's flow state and target: ``x_t = t*eps + (1-t)*a``, ``u_t = eps - a``."""
    t = time.reshape(-1, 1, 1)
    return t * noise + (1 - t) * actions, noise - actions


def demo_row_loss(velocity_out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-row demonstration flow-matching loss over the model's whole action width."""
    return (velocity_out - target).pow(2).mean(dim=(1, 2))


def aefd_row_loss(cross: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Per-row functional distillation on LIBERO's seven physical control channels only.

    FM still supervises all 32 channels. Padding is not a robot decision and receives no
    direct AEFD supervision; the frozen reference cannot receive a gradient.
    """
    if cross.shape != teacher.shape or cross.ndim != 3 or cross.shape[-1] < ACTION_DIM_REAL:
        raise ValueError("AEFD requires matching [B, H, A] tensors with at least seven channels")
    return (cross[..., :ACTION_DIM_REAL] - teacher.detach()[..., :ACTION_DIM_REAL]).pow(2).mean(dim=(1, 2))


def total_row_loss(demo_row: torch.Tensor, aefd_row: torch.Tensor, weight: float) -> torch.Tensor:
    """``L_FM + weight * L_AEFD`` per sample, from the two per-row terms."""
    return demo_row + weight * aefd_row


# ----------------------------------------------------------------------------- teacher

class EmaTeacher:
    """The clean teacher: an evaluation-mode copy of the student, moved by an EMA.

    The average is kept in float32 and copied into the bf16 forward copy once per optimizer step.
    A bf16 average cannot work: ``1-decay`` is 1e-3 while bf16 resolves 2**-8 of a parameter, so the
    update would round away and the teacher would stall. The price is one float32 copy of the
    parameters (14.4 GB at 3.6b) next to the teacher itself.
    """

    def __init__(self, model: nn.Module):
        model.requires_grad_(False)
        model.eval()
        self.model = model
        self.shadow = [parameter.detach().to(dtype=torch.float32, copy=True) for parameter in model.parameters()]

    @torch.no_grad()
    def update(self, student: nn.Module, decay: float) -> None:
        """``theta_ema <- decay*theta_ema + (1-decay)*theta_student``, once per optimizer step.

        Fused, and mixed-dtype on purpose. The update is bandwidth-bound -- it reads the student
        (6.7 GiB bf16) and reads+writes the float32 shadow (2 x 13.5 GiB) -- so only launch
        overhead and temporaries can be saved, and there were both. Measured on 3.62B parameters in
        812 tensors:

        ==========================  =========
        loop, per-tensor cast         164.3 ms
        foreach, cast list            169.8 ms
        foreach, mixed dtype          116.8 ms
        ==========================  =========

        The middle row is why the obvious fix is not the fix: materialising ``parameter.float()``
        allocates a second 13.5 GiB copy every step and costs more than the launch overhead it
        removes. ``_foreach_add_`` promotes bf16 to float32 itself, which is lossless, so the
        update is bitwise identical to the loop (verified, max |diff| 0.0) at 29% less time.

        ``copy_to_model`` stays a loop: fused there measured 40.5 ms against 39.3 ms, because it
        is pure bandwidth with nothing to fuse.
        """
        shadows = self.shadow
        torch._foreach_mul_(shadows, decay)
        torch._foreach_add_(shadows, [parameter.detach() for parameter in student.parameters()],
                            alpha=1 - decay)
        self.copy_to_model()

    @torch.no_grad()
    def copy_to_model(self) -> None:
        """The EMA weights into the bf16 copy the teacher's forward runs on."""
        for parameter, shadow in zip(self.model.parameters(), self.shadow, strict=True):
            parameter.copy_(shadow)


# ----------------------------------------------------------------------------- step

@dataclasses.dataclass(frozen=True)
class StepTerms:
    """One step's forward: the two per-row losses. No backward yet."""

    demo_row: torch.Tensor
    aefd_row: torch.Tensor
    padding_row: torch.Tensor | None = None
    clean_mask: torch.Tensor | None = None


def sample_clean_mask(rows: int, prob: float, device) -> torch.Tensor:
    """Stratified stochastic boolean mask of shape ``(rows,)`` with exact mean ``prob``.

    Stochastic rounding picks ``floor(rows * prob)`` or ``ceil(rows * prob)`` clean rows per
    microbatch so the expectation is exact while preventing all-clean microbatches when ``rows >= 2``.
    """
    if prob <= 0.0 or rows <= 0:
        return torch.zeros(rows, dtype=torch.bool, device=device)
    expected = rows * prob
    low = math.floor(expected)
    count = low + int(float(torch.rand((), device=device)) < (expected - low))
    if count <= 0:
        return torch.zeros(rows, dtype=torch.bool, device=device)
    if count >= rows:
        return torch.ones(rows, dtype=torch.bool, device=device)
    return torch.randperm(rows, device=device) < count


def step_terms(net, model: PI0Pytorch, teacher: PI0Pytorch, teacher_net, inputs: Inputs, batch: dict,
               device, *, compute_aefd: bool = True, clean_fm_prob: float = 0.0) -> StepTerms:
    """One flow state per row, the student's pass, and (when AEFD is active) teacher + cross decode."""
    actions = inputs.actions(batch, device)  # (B, H, 32), §6's q99-normalised actions, zero-padded
    rows = actions.shape[0]

    # one (eps, t) per row, shared by all three decodes: the distillation compares two decision
    # functions at the same point of the same flow, which is what makes the difference a function
    # of the two representations rather than of two draws
    noise = model.sample_noise(actions.shape, device)
    time = model.sample_time(rows, device)
    x_t, u_t = flow_terms(actions, noise, time)

    clean_mask = sample_clean_mask(rows, clean_fm_prob, device) if clean_fm_prob > 0.0 else None
    student_batch = batch
    if clean_mask is not None and bool(clean_mask.any()):
        mask_np = clean_mask.cpu().numpy()[:, None, None, None, None]
        student_batch = dict(batch)
        student_batch[PERTURBED] = np.where(mask_np, batch[CLEAN], batch[PERTURBED])

    student_out, states, prefix_pad = net(inputs.observation(student_batch, image_key=PERTURBED, device=device),
                                          x_t, time)
    demo_row = demo_row_loss(student_out, u_t)
    if not compute_aefd:
        return StepTerms(demo_row=demo_row,
                         aefd_row=torch.zeros(rows, device=device, dtype=torch.float32),
                         padding_row=None, clean_mask=clean_mask)

    with torch.inference_mode():
        # the EMA teacher reads the clean view; a target, so no graph and no activation memory
        teacher_states, teacher_pad = teacher_net(inputs.observation(batch, image_key=CLEAN, device=device),
                                                  x_t, time)
        # decoded the same way the student's prefix is: the joint pass and the cached decode differ by
        # bf16 accumulation order alone (measured 6e-2 max at |v| ~ 1.4, tools/check_cross_expert.py),
        # and a difference loss must not contain that difference (docs §1)
        teacher_out = cross_velocity(teacher, teacher_states, teacher_pad, x_t, time)
    cross = cross_velocity(teacher, states, prefix_pad, x_t, time)
    aefd_row = aefd_row_loss(cross, teacher_out)
    if clean_mask is not None:
        # Clean rows anchor L_FM on nominal observations only; scale perturbed rows by 1/(1-p)
        # so E[aefd_row.mean()] stays equal to the per-perturbed-row MSE and additive across ranks.
        keep = (~clean_mask).to(dtype=aefd_row.dtype)
        aefd_row = aefd_row * (keep / (1.0 - clean_fm_prob))

    # Diagnostic only: padding error never enters the optimisation objective.
    with torch.no_grad():
        padding_row = (cross[..., ACTION_DIM_REAL:] - teacher_out[..., ACTION_DIM_REAL:]).pow(2).mean(dim=(1, 2))
        if clean_mask is not None:
            padding_row = padding_row * (~clean_mask).to(dtype=padding_row.dtype) / (1.0 - clean_fm_prob)
    return StepTerms(demo_row=demo_row, aefd_row=aefd_row, padding_row=padding_row, clean_mask=clean_mask)


def step_metrics(terms: StepTerms, *, weight: float, decay: float) -> dict:
    """The per-step log line: both losses and the two schedules."""
    metrics = {
        "fm_demo": terms.demo_row.mean().detach(),
        "aefd": terms.aefd_row.mean().detach(),
        "aefd_weight": weight,
        "ema_decay": decay,
    }
    if terms.clean_mask is not None:
        metrics["clean_fm_frac"] = terms.clean_mask.float().mean().detach()
    if terms.padding_row is not None:
        metrics["aefd_padding_mse"] = terms.padding_row.mean().detach()
    return metrics


# ----------------------------------------------------------------------------- calibration

def grad_norm(parameters) -> float:
    """L2 norm of the gradients that exist (pi0.5 leaves its two lm_heads unused)."""
    total = None
    for parameter in parameters:
        if parameter.grad is None:
            continue
        square = parameter.grad.detach().float().pow(2).sum()
        total = square if total is None else total + square
    return float(total.sqrt()) if total is not None else 0.0


def weight_for_grad_share(ratio: float, target: float) -> float:
    """Solve lambda*r/(1+lambda*r)=target for L_FM + lambda*L_AEFD.

    This is a share of the two gradient norms' sum, not of the norm of their vector sum.
    """
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("gradient ratio must be finite and positive")
    if not math.isfinite(target) or not 0 < target < 1:
        raise ValueError("target gradient share must be strictly between 0 and 1")
    weight = target / (ratio * (1 - target))
    if not math.isfinite(weight):
        raise ValueError("calibrated weight is non-finite")
    return weight


def average_gradients(parameters) -> None:
    """Calibration uses unwrapped models; measure the global-batch gradient, as DDP would."""
    if dist.is_initialized():
        for parameter in parameters:
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad)
                parameter.grad.div_(dist.get_world_size())


def calibrate(net, model: PI0Pytorch, teacher: PI0Pytorch, teacher_net, ddp_net, inputs: Inputs, batches, device,
              *, steps: int, target: float, clean_fm_prob: float = 0.0) -> dict:
    """The AEFD/FM gradient-norm ratio over ``steps`` steps, and the weight that puts AEFD at ``target``.

    Two backwards out of one graph per step: the norm of ``d mean(L_demo)`` and of ``d mean(L_AEFD)``
    at the same batch, so the ratio is measured in this model's gradients rather than guessed from
    loss magnitudes. Nothing is stepped and no EMA is applied, so the weights stay the ones the run
    starts from. The share the previous project calibrated to is 15%.

    Norms cover all student parameters. AEFD reaches only the prefix stack, while FM
    also reaches the student action expert. The report names this measurement scope.
    """
    if steps < 1:
        raise ValueError("calibration needs at least one batch")
    weight_for_grad_share(1.0, target)  # validate before building an expensive graph
    parameters = list(model.parameters())
    model.zero_grad(set_to_none=True)
    demo_norms, aefd_norms = [], []
    for _ in range(steps):
        batch = next(batches)
        with no_sync(ddp_net):
            terms = step_terms(net, model, teacher, teacher_net, inputs, batch, device,
                               compute_aefd=True, clean_fm_prob=clean_fm_prob)
            terms.demo_row.mean().backward(retain_graph=True)
            average_gradients(parameters)
            demo_norms.append(grad_norm(parameters))
            model.zero_grad(set_to_none=True)
            terms.aefd_row.mean().backward()
        average_gradients(parameters)
        aefd_norms.append(grad_norm(parameters))
        model.zero_grad(set_to_none=True)
    if not any(aefd_norms):
        raise RuntimeError(f"no AEFD gradient in {steps} steps: the student's prefix states carry no path to "
                           f"the teacher's action expert, so there is nothing to calibrate")
    demo_mean, aefd_mean = float(np.mean(demo_norms)), float(np.mean(aefd_norms))
    if not math.isfinite(demo_mean) or demo_mean <= 0:
        raise ValueError("FM gradient norm must be finite and positive")
    ratio = aefd_mean / demo_mean
    weight = weight_for_grad_share(ratio, target)
    return {"steps": steps, "demo_grad_norm_mean": float(np.mean(demo_norms)),
            "aefd_grad_norm_mean": float(np.mean(aefd_norms)), "aefd_per_demo": ratio,
            "target_share": target, "weight": weight,
            "weighted_grad_share": weight * aefd_mean / (demo_mean + weight * aefd_mean),
            "loss": "fm_plus_weight_aefd", "aefd_channels": ACTION_DIM_REAL,
            "clean_fm_prob": clean_fm_prob,
            "gradient_scope": "all_student_parameters_global_batch"}


def no_sync(ddp_net):
    """One all-reduce per calibration backward instead of two: these gradients are only measured."""
    return ddp_net.no_sync() if ddp_net is not None else contextlib.nullcontext()


# ----------------------------------------------------------------------------- data

def _seed_worker(_worker_id: int) -> None:
    """Give each forked DataLoader worker its own variant RNG stream."""
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "reseed"):
        info.dataset.reseed(int(info.seed) % (2**63 - 1))


def paired_loader(dataset: PairedDataset, batch: int, *, workers: int, seed: int):
    """One §6 batch per step, endless and rank-distinct.

    ``pairset.collate`` stacks the samples into the §6 dict; the batch size is fixed because a graph
    whose batch changes per step is what makes dynamo recompile (§4.4). The seed differs per rank so
    the ranks do not all train on the same pairs, and ``_seed_worker`` diverges each worker's
    variant stream.
    """
    generator = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=2**62, generator=generator)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch, sampler=sampler, num_workers=workers,
                                         collate_fn=collate, pin_memory=True, drop_last=True,
                                         persistent_workers=workers > 0,
                                         worker_init_fn=_seed_worker if workers > 0 else None,
                                         generator=generator)
    return iter(loader)


# ----------------------------------------------------------------------------- setup

def setup_distributed():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and not dist.is_initialized():
        # The default 600 s watchdog kills a run when ranks 1..N-1 wait at the final barrier for rank
        # 0 to finish writing a 7.2 GB checkpoint to shared storage: two 30k-step runs died that way
        # (at step 14.7k and 20k) when the filesystem stalled. Patience costs nothing here -- a rank
        # that is really gone still fails, just later.
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo",
                                timeout=datetime.timedelta(minutes=30))
    rank = dist.get_rank() if dist.is_initialized() else 0
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return world, rank, device


def ddp(module, static_graph: bool, kwargs):
    """DDP that searches for unused parameters once instead of on every step.

    pi0.5's two lm_heads are dead weight in this model -- the action head reads the expert's hidden
    states directly -- so the unused-parameter search matters. ``static_graph`` does it on the first
    iteration, which is also why ``find_unused_parameters`` has to be off in that case.
    """
    return torch.nn.parallel.DistributedDataParallel(
        module, find_unused_parameters=not static_graph, static_graph=static_graph,
        broadcast_buffers=False, **kwargs)


@torch.no_grad()
def clip_grad_norm_fp32(parameters, max_norm: float) -> float:
    """Global L2 gradient clipping with FP32 norm reduction (safe for bf16 gradients)."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    norms = [torch.linalg.vector_norm(g.detach(), dtype=torch.float32) for g in grads]
    total_norm = float(torch.linalg.vector_norm(torch.stack(norms), dtype=torch.float32))
    clip_coef = float(max_norm) / (total_norm + 1e-6)
    if math.isfinite(clip_coef) and clip_coef < 1.0:
        torch._foreach_mul_(grads, clip_coef)
    return total_norm


def _partition_parameters(parameters: list[nn.Parameter], world: int) -> list[int]:
    """Deterministic greedy bin-packing of parameters across ``world`` ranks by element count."""
    if world <= 1:
        return [0] * len(parameters)
    loads = [0] * world
    owners = [0] * len(parameters)
    for idx in sorted(range(len(parameters)), key=lambda i: (-parameters[i].numel(), i)):
        rank = min(range(world), key=lambda r: (loads[r], r))
        owners[idx] = rank
        loads[rank] += parameters[idx].numel()
    return owners


class MasterWeightAdamW:
    """FP32 master-weight AdamW for BF16 models, with ZeRO-1 sharding across DDP ranks.

    Pure-BF16 AdamW stalls at OpenPI's learning rate (5e-5): for any weight with ``|w| >= 0.013``,
    half a BF16 ULP is ``>= 5e-5``, so updates round back to zero every step. Keeping FP32 master
    weights and FP32 AdamW moments accumulates every update exactly, then casts back to BF16 for
    forward/backward.

    Under distributed data parallel (``world > 1``), each rank owns ~1/world of the FP32 master
    weights and optimizer states, steps its shard in FP32, casts back to BF16, and broadcasts the
    updated BF16 parameters to peers -- keeping per-rank optimizer VRAM low on multi-GPU nodes.
    """

    def __init__(
        self,
        parameters,
        *,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 1e-10,
        fused: bool | None = None,
        shard: bool = True,
    ) -> None:
        seen: set[int] = set()
        params: list[nn.Parameter] = []
        for parameter in parameters:
            if parameter.requires_grad and id(parameter) not in seen:
                seen.add(id(parameter))
                params.append(parameter)
        self._params = params
        distributed = shard and dist.is_initialized() and dist.get_world_size() > 1
        self._world = dist.get_world_size() if distributed else 1
        self._rank = dist.get_rank() if distributed else 0
        self._owners = _partition_parameters(params, self._world)
        self._owned_indices = [i for i, owner in enumerate(self._owners) if owner == self._rank]
        self._masters = [
            nn.Parameter(params[i].detach().to(dtype=torch.float32, copy=True))
            for i in self._owned_indices
        ]
        if fused is None:
            fused = bool(self._masters) and all(master.is_cuda for master in self._masters)
        self._optim: torch.optim.AdamW | None = (
            torch.optim.AdamW(
                self._masters,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                fused=fused,
            )
            if self._masters
            else None
        )
        self._fallback_groups: list[dict] = (
            []
            if self._optim is not None
            else [{"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}]
        )

    @property
    def param_groups(self) -> list[dict]:
        return self._optim.param_groups if self._optim is not None else self._fallback_groups

    @torch.no_grad()
    def step(self) -> None:
        updated_owned: list[tuple[nn.Parameter, nn.Parameter]] = []
        if self._optim is not None:
            for idx, master in zip(self._owned_indices, self._masters, strict=True):
                grad = self._params[idx].grad
                if grad is None:
                    master.grad = None
                else:
                    master.grad = grad.detach().to(dtype=torch.float32)
                    updated_owned.append((self._params[idx], master))
            if updated_owned:
                self._optim.step()
                self._optim.zero_grad(set_to_none=True)
                for param, master in updated_owned:
                    param.data.copy_(master.data)
        if self._world > 1:
            handles = []
            for idx, param in enumerate(self._params):
                if param.grad is None:
                    continue
                handles.append(dist.broadcast(param.data, src=self._owners[idx], async_op=True))
                if len(handles) >= 32:
                    for handle in handles:
                        handle.wait()
                    handles.clear()
            for handle in handles:
                handle.wait()

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self._optim is not None:
            self._optim.zero_grad(set_to_none=set_to_none)
        for param in self._params:
            if param.grad is not None:
                if set_to_none:
                    param.grad = None
                else:
                    param.grad.zero_()

    def state_dict(self) -> dict:
        return {
            "rank": self._rank,
            "world": self._world,
            "owned_indices": list(self._owned_indices),
            "masters": [master.detach().cpu() for master in self._masters],
            "optim": self._optim.state_dict() if self._optim is not None else None,
        }

    def load_state_dict(self, state: dict) -> None:
        if state.get("owned_indices") != self._owned_indices:
            raise ValueError("MasterWeightAdamW state_dict partition mismatch")
        for master, saved in zip(self._masters, state["masters"], strict=True):
            master.data.copy_(saved.to(device=master.device, dtype=torch.float32))
        if self._optim is not None and state["optim"] is not None:
            self._optim.load_state_dict(state["optim"])


def adamw(model: nn.Module, args) -> MasterWeightAdamW:
    """openpi's AdamW over FP32 master weights, sharded across DDP ranks when distributed."""
    return MasterWeightAdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                             weight_decay=1e-10)


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / (args.warmup + 1)
    progress = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def state_dict_for_saving(model: PI0Pytorch) -> dict[str, torch.Tensor]:
    """Every tensor, with tied pairs un-shared.

    ``safetensors.save_model`` drops one tensor of every shared pair -- pi0.5's paligemma ties
    ``lm_head`` to ``embed_tokens`` -- and the resulting file misses a key that a strict loader
    then rejects. Cloning the duplicates costs one copy of the small tied tensor.
    """
    seen, out = set(), {}
    for name, tensor in model.state_dict().items():
        shared = tensor.data_ptr() in seen
        seen.add(tensor.data_ptr())
        out[name] = (tensor.detach().cpu().clone() if shared else tensor.detach().cpu()).contiguous()
    return out


def save(model: PI0Pytorch, out: Path, name: str, norm_stats, meta: dict) -> Path:
    """An openpi PyTorch checkpoint: ``serve_policy.py`` loads it."""
    final, tmp = out / name, out / f".tmp_{name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    safetensors.torch.save_file(state_dict_for_saving(model), str(tmp / "model.safetensors"),
                               metadata={"format": "pt"})
    save_norm_stats(tmp / "assets" / ASSET_ID, norm_stats)
    (tmp / "aefd.json").write_text(json.dumps(meta, indent=1, default=str))
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return final


def save_ema(ema: EmaTeacher, out: Path, name: str, norm_stats, meta: dict) -> Path:
    """Save the EMA teacher as an evaluable openpi PyTorch checkpoint."""
    ema.copy_to_model()
    return save(ema.model, out, name, norm_stats, meta | {"weights": "ema"})


# ----------------------------------------------------------------------------- main

def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    world, rank, device = setup_distributed()
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    out = Path(args.out)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(args), indent=1, default=str))

    config = model_config(action_horizon=args.action_horizon, paligemma_variant=args.paligemma_variant,
                          action_expert_variant=args.action_expert_variant,
                          discrete_state_input=args.discrete_state)
    norm_stats = load_norm_stats(args.norm_stats)
    # one source of truth: the prompt and the model's state path are the same decision, so the
    # data pipeline reads it off the config instead of defaulting on its own
    inputs = Inputs(norm_stats=norm_stats, action_dim=config.action_dim, max_token_len=config.max_token_len,
                    discrete_state=bool(config.discrete_state_input))
    space = DatasetSpace.from_statistics(args.norm_stats)
    space.validate_norm_stats(norm_stats)
    # Bound per-worker resident cache (1 GiB x 48 workers on 8xA100 = <=48 GiB private RAM;
    # the OS page cache shares the 34 GB .npz files once across all workers).
    dataset = PairedDataset(args.data, space=space, horizon=args.action_horizon,
                            seed=args.seed * 1000 + rank, max_resident=128, max_bytes=1 * 2**30)
    if args.batch % world:
        raise SystemExit(f"--batch {args.batch} is not divisible by world size {world}")
    batches = paired_loader(dataset, args.batch // world, workers=args.workers, seed=args.seed * 1000 + rank)
    if is_main:
        log.info("data: %s", json.dumps(dataset.stats()))

    student = build_model(config, args.init, device)
    teacher = build_model(config, args.init, device)
    # decided once at startup, never mid-run: a graph (or batch) that changes after step 0 makes the
    # run's timings, checkpoints and comparisons inconsistent
    if args.grad_checkpoint:
        student.gradient_checkpointing_enable()
    ema = EmaTeacher(teacher)
    net = VelocityNet(student)
    teacher_net = PrefixNet(teacher)
    ddp_net = None
    if world > 1 and not args.calibrate_grad_share:
        # static_graph assumes one forward and one synchronised backward per optimizer step, so it
        # cannot survive accumulation: the second micro-batch's backward trips
        # ``expect_autograd_hooks_ INTERNAL ASSERT FAILED`` in the reducer. Accumulation therefore
        # runs the ordinary reducer, which re-derives the unused-parameter set (pi0.5's two
        # lm_heads never receive a gradient) on every step instead of caching it.
        static_graph = args.ddp_static_graph and args.accum == 1
        ddp_net = ddp(net, static_graph,
                      {"device_ids": [device.index] if device.type == "cuda" else None,
                       "gradient_as_bucket_view": args.ddp_bucket_view, "bucket_cap_mb": args.ddp_bucket_mb})
        net = ddp_net
    if args.compile:
        # compile the DDP wrapper, the order PyTorch documents: DDPOptimizer splits the graph along
        # the reducer's buckets. Mode "default" on purpose: max-autotune spends tens of minutes
        # benchmarking before the first step (§4.4).
        net = torch.compile(net, mode="default", dynamic=False)
        # the teacher's trunk is inference and constant-shape: same treatment, 0.18 -> 0.10 s of a
        # 0.88 s step on 8xA100. Its decode stays eager (it carries a key/value cache).
        if args.aefd_weight > 0 or args.calibrate_grad_share:
            teacher_net = torch.compile(teacher_net, mode="default", dynamic=False)
    optim = adamw(student, args)
    meta = {"objective": "aefd", "aefd_channels": ACTION_DIM_REAL, "init": args.init,
            "optimizer_precision": "fp32_master", "clean_fm_prob": args.clean_fm_prob,
            "args": vars(args),
            "input_contract": {"discrete_state": bool(inputs.discrete_state),
                               "state": "raw_simulator", "state_normalization": "inputs_quantile_once",
                               "action_horizon": config.action_horizon,
                               "action_dim": config.action_dim,
                               "max_token_len": config.max_token_len}}

    net.train()
    if args.calibrate_grad_share:
        report = calibrate(net, student, teacher, teacher_net, ddp_net, inputs, batches, device,
                           steps=args.calibrate_grad_share, target=args.calibrate_target,
                           clean_fm_prob=args.clean_fm_prob)
        if is_main:
            report["init"] = args.init
            report["norm_stats"] = args.norm_stats
            log.info("gradient share: %s", json.dumps(report))
            (out / "grad_share.json").write_text(json.dumps(report, indent=1))
        if dist.is_initialized():
            dist.destroy_process_group()
        return 0

    # line buffered: the file is how a run is watched from outside (the job log is dominated by
    # NCCL and paginated), and a block-buffered 8 KB buffer hides hundreds of steps
    metrics_file = (out / "metrics.jsonl").open("a", buffering=1) if is_main else None
    history, started = [], time.time()
    for step in range(args.steps):
        t_data = time.time()
        batch = next(batches)
        data_s = time.time() - t_data
        for group in optim.param_groups:
            group["lr"] = lr_at(step, args)
        weight = aefd_weight(step, weight=args.aefd_weight, warmup=args.aefd_warmup)
        decay = ema_decay(step, start=args.ema, end=args.ema_end, steps=args.ema_steps)
        t_compute = time.time()
        # Gradient accumulation: the mean loss of --accum micro-batches is the mean loss of one
        # larger batch, so the gradient is the same one a bigger --batch would produce (both terms
        # average over rows, and every micro-batch has the same row count). Only memory differs.
        demo_sum = aefd_sum = last = None
        for micro in range(args.accum):
            if micro:
                batch = next(batches)
            # Only the last micro-batch may all-reduce. Under static_graph the DDP reducer records
            # the parameter set on its first sync, so a second synchronised backward inside one
            # optimizer step fails with "expected to have finished reduction in the prior
            # iteration" -- which is how the first accumulated run died. /accum before the backward
            # is what makes the sum of micro-batches the mean of one larger batch.
            compute_aefd = args.aefd_weight > 0
            with no_sync(None if micro == args.accum - 1 else ddp_net):
                terms = step_terms(net, student, teacher, teacher_net, inputs, batch, device,
                                   compute_aefd=compute_aefd, clean_fm_prob=args.clean_fm_prob)
                scaled = dataclasses.replace(terms, demo_row=terms.demo_row / args.accum,
                                             aefd_row=terms.aefd_row / args.accum)
                micro_loss = (total_row_loss(scaled.demo_row, scaled.aefd_row, weight).mean()
                              if compute_aefd else scaled.demo_row.mean())
                micro_loss.backward()
            demo_sum = scaled.demo_row if demo_sum is None else demo_sum + scaled.demo_row
            aefd_sum = scaled.aefd_row if aefd_sum is None else aefd_sum + scaled.aefd_row
            last = terms
        loss = total_row_loss(demo_sum, aefd_sum, weight).mean() if args.aefd_weight > 0 else demo_sum.mean()
        clip_norm = clip_grad_norm_fp32(student.parameters(), max_norm=args.clip)
        optim.step()
        optim.zero_grad(set_to_none=True)
        ema.update(student, decay)  # one update per completed optimizer step, never per microbatch
        # the optimiser, the clip and the EMA copy force a full synchronisation, so they belong
        # inside the measured region; without the sync the timer would only measure kernel launches
        if device.type == "cuda":
            torch.cuda.synchronize()
        compute_s = time.time() - t_compute
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")

        if is_main:
            record = {key: float(value) for key, value in step_metrics(last, weight=weight, decay=decay).items()}
            history.append(record | {"grad_norm": float(clip_norm), "data_s": data_s,
                                     "compute_s": compute_s, "wall_s": data_s + compute_s})
            if (step + 1) % args.log_every == 0 or step == args.steps - 1:
                merged = {key: float(np.mean([entry[key] for entry in history])) for key in history[-1]}
                merged |= {"step": step + 1, "lr": lr_at(step, args),
                           "s_per_step": (time.time() - started) / len(history)}
                log.info(json.dumps(merged))
                metrics_file.write(json.dumps(merged) + "\n")
                metrics_file.flush()
                history, started = [], time.time()
            if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < args.steps:
                save(student, out, f"step_{step + 1}", norm_stats,
                     meta | {"step": step + 1, "weights": "student"})
                save_ema(ema, out, f"step_{step + 1}_ema", norm_stats, meta | {"step": step + 1})
    if is_main:
        path = save(student, out, "final", norm_stats, meta | {"step": args.steps, "weights": "student"})
        ema_path = save_ema(ema, out, "final_ema", norm_stats, meta | {"step": args.steps})
        log.info("saved %s and %s", path, ema_path)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
