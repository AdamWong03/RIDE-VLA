"""Paired flow-matching and action-output self-distillation for pi0.5.

Current research mainline: ``--task-warmup`` trains all student parameters from
pi05_base, first on official demonstrations and then on paired observations.
The EMA reference reads the clean observation under inference_mode; the student
reads its perturbed counterpart. Both decodes share flow time and noise. FM
supervises all 32 output channels, while SD supervises the seven control channels.
The EMA also provides the evaluation weights. Its target coefficient is calibrated
at the phase boundary, ramped, and optionally stopped by --sd-stop-step (default 0,
full-duration SD). Stopping SD leaves FM, optimization and EMA updates running.

Historical modes retain the frozen expert and fixed-checkpoint reference for
reproduction. Those modes are not the current continuous EMA method. See README
and the dated experiment records for the corresponding recipes and results.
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
import pathlib
import random
import shutil
import time
from collections.abc import Callable, Iterable, Mapping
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
    CAMERA_SLOTS,
    CLEAN,
    PERTURBED,
    Inputs,
    VelocityNet,
    build_model,
    load_norm_stats,
    model_config,
    online_augmentation,
    save_norm_stats,
)

log = logging.getLogger("ecsd.train")

#: openpi's asset id for LIBERO; ``serve_policy.py`` looks for the norm stats under it
ASSET_ID = "physical-intelligence/libero"
#: Evaluation EMA decay; continuous mode also uses this average as its teacher.
EMA = 0.999
#: substrings of every parameter of the action expert -- its transformer, the two action
#: projections, the time conditioning and pi0's state projection. ``action_time_mlp_*``, pi0's
#: non-adaRMS spelling, matches ``time_mlp_*`` here too.
EXPERT_PARTS = ("gemma_expert", "action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out", "state_proj")


def is_expert_param(name: str) -> bool:
    """True for the action expert the final method freezes, and for nothing of the VLM."""
    return any(part in name for part in EXPERT_PARTS)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--init", required=True, help="PyTorch checkpoint directory (model.safetensors)")
    p.add_argument("--norm-stats", required=True,
                   help="norm_stats.json (or its directory), used for state/action normalisation and checkpoint assets")
    p.add_argument("--data", required=True, help="episode cache with the same-state render variants")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=10_000,
                   help="optimizer steps (ignored by --calibrate-grad-share)")
    p.add_argument("--batch", type=int, default=64,
                   help="global batch of one micro-batch (8 rows/rank on 8xA100); effective batch is --batch x --accum")
    p.add_argument("--accum", type=int, default=1,
                   help="micro-batches accumulated per optimizer step. Memory is set by --batch, "
                        "the budget and the schedule are set by --batch x --accum, so a run that "
                        "does not fit in one micro-batch keeps the reference recipe's step count")
    # objective: an explicit weight, a calibration report, or -- for a calibration run itself -- neither
    objective = p.add_mutually_exclusive_group()
    objective.add_argument("--aefd-weight", type=float,
                           help="fixed AEFD weight outside continuous mode. With --task-warmup use "
                                "--aefd-weight 0 in both arms and select FM with --sd-target-share 0")
    objective.add_argument("--aefd-calibration", type=Path,
                           help="take the weight from a VLM-scoped grad_share.json")
    p.add_argument("--aefd-warmup", type=int, default=0,
                   help="optimizer steps to ramp the AEFD weight over; the recipe is 0")
    p.add_argument("--official-data", type=Path, default=None,
                   help="root holding the official LIBERO LeRobot suites; required by --task-warmup")
    p.add_argument("--task-warmup", type=int, default=0,
                   help="optimizer steps drawn from the official LIBERO stream before the paired "
                        "stream; the distillation weight is exactly zero over them")
    p.add_argument("--sd-ramp", type=int, default=2000,
                   help="steps after the task warmup over which lambda ramps 0 -> lambda_max")
    p.add_argument("--sd-stop-step", type=int, default=0,
                   help="continuous-mode development option: stop SD after this many completed "
                        "optimizer updates; 0 retains full-duration SD. FM and evaluation EMA continue")
    p.add_argument("--sd-target-share", type=float, default=0.20,
                   help="continuous mode: target VLM gradient share (default 0.2), or 0 for FM only")
    p.add_argument("--sd-calibrate-batches", type=int, default=50,
                   help="effective batches measured at the phase boundary")
    p.add_argument("--profile", action="store_true",
                   help="time the step's segments (preprocess, decode, backward, clip, step, teacher) "
                        "into the log line; engineering only, no effect on the arithmetic")
    p.add_argument("--save-training-state", action="store_true",
                   help="write a diagnostic train_state_step<N>.pt (rank 0's optimiser shard, teacher "
                        "shadow, lambda, RNG); it is not resumable")
    p.add_argument("--resume-state", type=Path, default=None,
                   help="disabled: the saved state is not a distributed checkpoint (see the refusal in main)")
    p.add_argument("--official-workers", type=int, default=6,
                   help="dataloader workers for the official stream (video decoding, not compute)")
    p.add_argument("--clean-fm-prob", type=float, default=0.3,
                   help="fraction of rows fed images_clean to student FM (masked out of AEFD) to anchor clean views")
    p.add_argument("--freeze-expert", action=argparse.BooleanOptionalAction, default=True,
                   help="freeze the action expert; the VLM is the only thing that trains")
    p.add_argument("--online-aug-prob", type=float, default=0.6,
                   help="probability that a perturbed row also gets GPU photometric/sensor augmentation")
    p.add_argument("--paraphrase-file", type=Path, default=None,
                   help="verified paraphrase bank, {canonical prompt: [paraphrase, ...]}")
    p.add_argument("--paraphrase-prob", type=float, default=None,
                   help="probability of drawing a paraphrase for a perturbed row "
                        "(default 0.0 without a bank, 0.5 with one)")
    p.add_argument("--ema", type=float, default=EMA, help="decay of the evaluation EMA")
    p.add_argument("--teacher", choices=("checkpoint", "ema"), default="checkpoint",
                   help="what the AEFD reference reads: `checkpoint` freezes --init and distils "
                        "towards it (the published formulation), `ema` distils towards a moving "
                        "average of the student, which is what makes a run from a checkpoint that "
                        "cannot act possible at all")
    p.add_argument("--teacher-ema-decay", type=float, default=None,
                   help="decay of the teacher EMA (default: --ema); 0.999 lags the student by ~1000 steps")
    p.add_argument("--teacher-ema-device", choices=("cpu", "cuda"), default="cpu",
                   help="where the fp32 average lives: `cpu` streams it from host RAM through one "
                        "tensor at a time and costs no GPU memory at all; `cuda` keeps it resident")
    p.add_argument("--teacher-ema-every", type=int, default=20,
                   help="fold this many student steps per average update when the average is off the "
                        "GPU; the decay is raised to the same power, so the time constant matches")
    p.add_argument("--teacher-ema-dtype", choices=("fp32", "fp16"), default="fp32",
                   help="storage of the teacher shadow: fp32 costs 14.4 GB at 3.6b, fp16 half. fp16 "
                        "resolves 2**-11, four times finer than bf16, so a 1e-3 update still lands")
    # optimisation (docs §4: peak 1e-5 cosine-decayed to 1e-6 over 10k steps)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--min-lr", type=float, default=1e-6, help="cosine floor")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--action-horizon", type=int, default=10,
                   help="chunk length; openpi's pi05_libero predicts 10 and executes 5 of them")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=0,
                   help="also save student and EMA checkpoints every N steps (default 0: final only)")
    # performance knobs: compile once, keep the graph's shape set constant
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                   help="torch.compile the student and the reference: one graph each, compiled once")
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
    # gradient-share calibration (docs §4.1)
    p.add_argument("--calibrate-grad-share", type=int, default=0, metavar="N",
                   help="measure the AEFD/FM gradient-norm ratio over N steps, print the weight that puts "
                        "AEFD at --calibrate-target of the gradient, and exit without training")
    p.add_argument("--calibrate-target", type=float, default=0.50,
                   help="target AEFD share of the summed gradient norm")
    args = p.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        p.error("--seed must be a nonnegative 32-bit integer")
    if args.log_every < 1:
        p.error("--log-every must be positive")
    if args.accum < 1:
        p.error("--accum must be at least 1")
    if args.steps <= 0 and not args.calibrate_grad_share:
        p.error("--steps must be positive unless --calibrate-grad-share is measuring a weight")
    if not 0 < args.calibrate_target < 1:
        p.error("--calibrate-target must be strictly between 0 and 1")
    if args.calibrate_grad_share < 0:
        p.error("--calibrate-grad-share must be nonnegative")
    if args.sd_stop_step < 0:
        p.error("--sd-stop-step must be nonnegative")
    if args.sd_stop_step and (
        not args.task_warmup or args.sd_target_share <= 0
        or not args.task_warmup < args.sd_stop_step < args.steps
    ):
        p.error("--sd-stop-step requires continuous SD and must lie strictly between task warmup and total steps")
    if args.task_warmup:
        # the continuous mode is one process with two streams: an official warmup and a paired
        # distillation phase. Each of these would silently mean something else in that shape.
        if args.official_data is None:
            p.error("--task-warmup needs --official-data (the official LIBERO suites)")
        if args.teacher != "ema":
            p.error("--task-warmup needs --teacher ema: a frozen checkpoint teacher cannot act from base")
        if args.freeze_expert:
            p.error("--task-warmup needs --no-freeze-expert: the expert trains in both phases")
        if args.clean_fm_prob != 0.0:
            p.error("--task-warmup needs --clean-fm-prob 0: the paired phase is perturbed on every row")
        if args.aefd_calibration is not None or args.aefd_weight:
            p.error("--task-warmup takes lambda from the boundary calibration, not from a report "
                    "or a fixed weight")
        if args.aefd_warmup:
            p.error("--task-warmup uses --sd-ramp for its own ramp; --aefd-warmup would double it")
        if args.sd_ramp < 1:
            p.error("--sd-ramp must be at least 1 step")
        if not 0.0 <= args.sd_target_share < 1.0:
            p.error("--sd-target-share must be in [0, 1): 0 selects the matched FM-only control")
        if args.calibrate_grad_share:
            p.error("--task-warmup does not accept standalone --calibrate-grad-share")
        if args.sd_target_share > 0 and args.sd_calibrate_batches < 1:
            p.error("--sd-calibrate-batches must be positive when distillation is enabled")
        if not 0 < args.task_warmup < args.steps:
            p.error("--task-warmup must be inside the run")
        if (args.teacher_ema_decay if args.teacher_ema_decay is not None else args.ema) != 0.999:
            p.error("--task-warmup fixes the average's decay at 0.999")
        if args.ema != 0.999:
            # the control arm's deployed average uses --ema, not --teacher-ema-decay; a different
            # value would make the two arms' evaluation EMA differ while the log looked matched
            p.error("--task-warmup fixes --ema at 0.999 (the control's deployed average)")
        if args.teacher_ema_dtype != "fp32":
            p.error("--task-warmup needs --teacher-ema-dtype fp32: the contract fixes a full-model "
                    "FP32 average (a narrower shadow is a different teacher)")
        if args.teacher_ema_every != 1:
            p.error("--task-warmup needs --teacher-ema-every 1: folding every N students raises "
                    "the decay to its Nth power, which is an approximation this run must not use")
        if args.discrete_state:
            p.error("--task-warmup pins openpi's pi05_libero input contract: the state prompt is off")
        # the continuous mode exists to train from the released base weights; a LIBERO-finetuned
        # checkpoint as Student or teacher is a different experiment, so it is refused rather than
        # silently accepted (a resolved path is what makes the check meaningful)
        init_path = pathlib.Path(args.init).resolve()
        if init_path.name != "pi05_base_jax2pt":
            p.error(f"--task-warmup trains from pi05_base_jax2pt, got {init_path.name}")
    elif args.official_data is not None:
        p.error("--official-data is only used together with --task-warmup")
    if not math.isfinite(args.clean_fm_prob) or not 0.0 <= args.clean_fm_prob < 1.0:
        p.error("--clean-fm-prob must be in [0, 1)")
    if not math.isfinite(args.online_aug_prob) or not 0.0 <= args.online_aug_prob <= 1.0:
        p.error("--online-aug-prob must be in [0, 1]")
    if args.paraphrase_prob is None:
        args.paraphrase_prob = 0.5 if args.paraphrase_file else 0.0
    if not math.isfinite(args.paraphrase_prob) or not 0.0 <= args.paraphrase_prob <= 1.0:
        p.error("--paraphrase-prob must be in [0, 1]")
    if args.paraphrase_prob > 0.0 and args.paraphrase_file is None:
        p.error("--paraphrase-prob needs --paraphrase-file: there is no bank to draw from")
    if args.aefd_calibration:
        args.aefd_weight = calibrated_weight(p, args)
    if args.aefd_weight is None and not args.calibrate_grad_share:
        p.error("pass --aefd-weight (0 for an FM-only arm) or --aefd-calibration")
    if args.aefd_weight is not None and (not math.isfinite(args.aefd_weight) or args.aefd_weight < 0):
        p.error("--aefd-weight must be finite and nonnegative")
    if args.calibrate_grad_share and args.aefd_weight is not None and args.aefd_weight <= 0:
        p.error("calibration measures the AEFD gradient; an FM-only arm has none to measure")
    return args


def calibrated_weight(p: argparse.ArgumentParser, args) -> float:
    """The weight a ``grad_share.json`` measured, after checking it describes this run.

    A calibration is only a measurement of *these* gradients: the expert decides whether AEFD has
    any path to the VLM at all, and the clean-row fraction decides how much of the AEFD term the
    batch carries. Both are checked rather than assumed, because a stale report silently gives a
    run the wrong objective -- which is exactly what a stale weight looks like from the logs.
    """
    report = json.loads(args.aefd_calibration.read_text())
    if report.get("aefd_channels") != ACTION_DIM_REAL or report.get("loss") != "fm_plus_weight_aefd":
        p.error("calibration must use the 7-channel additive objective; recalibrate")
    if report.get("freeze_expert") != args.freeze_expert:
        p.error("calibration was measured with a different --freeze-expert; recalibrate")
    # A calibration with --teacher ema measures the average before it has moved, which *is* the init
    # checkpoint, so a `checkpoint` report describes the run's first step exactly. Past that the two
    # teachers diverge and the share drifts; that is a documented property of the arm, not an error.
    measured_teacher = str(report.get("teacher_mode") or report.get("teacher") or "checkpoint").split("_ema")[0]
    measured_teacher = "checkpoint" if measured_teacher == "frozen" else measured_teacher  # pre-`--teacher` reports
    if measured_teacher != args.teacher and not (measured_teacher == "checkpoint" and args.teacher == "ema"):
        p.error("calibration was measured with a different --teacher; recalibrate")
    measured = report.get("clean_fm_prob")
    if measured is None or not math.isclose(float(measured), args.clean_fm_prob, abs_tol=1e-9):
        p.error("calibration was measured under a different --clean-fm-prob; recalibrate")
    for field, current in (("online_aug_prob", args.online_aug_prob),
                           ("paraphrase_prob", args.paraphrase_prob)):
        if field in report and not math.isclose(float(report[field]), current, abs_tol=1e-9):
            p.error(f"calibration was measured under a different --{field.replace('_', '-')}; recalibrate")
    expected = weight_for_grad_share(report["aefd_per_demo"], report["target_share"])
    if not math.isclose(float(report["weight"]), expected, rel_tol=1e-6):
        p.error("calibration weight disagrees with its gradient ratio and target")
    return expected


# ----------------------------------------------------------------------------- schedules

def aefd_weight(step: int, *, weight: float, warmup: int) -> float:
    """The AEFD weight at optimizer step ``step``: 0 at 0 ramping to ``weight`` over ``warmup`` steps."""
    return weight * min(1.0, step / warmup) if warmup > 0 else weight


def sd_weight(step: int, *, lam: float, task_warmup: int, ramp: int, stop_step: int = 0) -> float:
    """The distillation weight of the continuous schedule, offset by the task warmup.

    ``step`` counts *completed* optimizer steps, so the first paired update (``step == task_warmup``)
    carries ``lam / ramp`` and full weight is reached ``ramp`` steps later. With
    ``stop_step=N``, update N may carry SD and update N+1 does not. Zero disables
    the stop. ``aefd_weight`` instead measures its ramp from the start of the run.
    """
    if step < task_warmup or (stop_step and step >= stop_step):
        return 0.0
    return lam * min(1.0, (step - task_warmup + 1) / max(1, ramp))


# ----------------------------------------------------------------------------- loss

def flow_terms(actions: torch.Tensor, noise: torch.Tensor, time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """openpi's flow state and target: ``x_t = t*eps + (1-t)*a``, ``u_t = eps - a``."""
    t = time.reshape(-1, 1, 1)
    return t * noise + (1 - t) * actions, noise - actions


def demo_row_loss(velocity_out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-row demonstration flow-matching loss over the model's whole action width."""
    return (velocity_out - target).pow(2).mean(dim=(1, 2))


def aefd_row_loss(velocity_out: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Per-row functional distillation on LIBERO's seven physical control channels only.

    FM still supervises all 32 channels. Padding is not a robot decision and receives no direct
    AEFD supervision; the frozen reference cannot receive a gradient.
    """
    if velocity_out.shape != reference.shape or velocity_out.ndim != 3 or velocity_out.shape[-1] < ACTION_DIM_REAL:
        raise ValueError("AEFD requires matching [B, H, A] tensors with at least seven channels")
    return (velocity_out[..., :ACTION_DIM_REAL] - reference.detach()[..., :ACTION_DIM_REAL]).pow(2).mean(dim=(1, 2))


def total_row_loss(demo_row: torch.Tensor, aefd_row: torch.Tensor, weight: float) -> torch.Tensor:
    """``L_FM + weight * L_AEFD`` per sample, from the two per-row terms."""
    return demo_row + weight * aefd_row


# ----------------------------------------------------------------------------- ema

class EmaTeacher:
    """The evaluation checkpoint: an evaluation-mode copy of the student, moved by an EMA.

    By default it is the thing that is saved as ``final_ema`` and scored, not a distillation
    reference: that is the frozen checkpoint itself, and averaging it is what let a teacher and a
    deployed expert drift apart (docs §1). ``--teacher ema`` turns that around on purpose -- a run
    that starts from a checkpoint which cannot act yet has no competent frozen teacher to distil
    towards, so it distils towards this average instead. The two settings are different methods and
    ``aefd.json`` records which one produced a checkpoint.

    The average is kept in float32 and copied into the bf16 forward copy once per optimizer step.
    A bf16 average cannot work: ``1-decay`` is 1e-3 while bf16 resolves 2**-8 of a parameter, so the
    update would round away and the average would stall. The price is one float32 copy of the
    averaged parameters (14.4 GB at 3.6b, 12 GB for the VLM alone).

    ``only`` selects the tensors to average by name. With the expert frozen there is nothing to
    average in it: its weights are identical in the student and in this copy, so averaging them
    would only burn bandwidth.
    """

    def __init__(self, model: nn.Module, *, only: Callable[[str], bool] | None = None,
                 shadow_only: bool = False, dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        if not shadow_only:
            model.requires_grad_(False)
            model.eval()
        self.model = None if shadow_only else model
        self.dtype = dtype
        self.storage = torch.device(device) if device is not None else None
        named = dict(model.named_parameters())
        self.keys = [name for name in named if only is None or only(name)]
        self.shadow = [named[name].detach().to(dtype=dtype, device=self.storage, copy=True)
                       for name in self.keys]
        # zero until the first update: a missing measurement should not masquerade as a stalled
        # average in the log, and a stalled average is exactly the failure this number exists for
        self.step_norm = 0.0
        # how many times this average has actually been advanced. The log used to print the
        # optimizer step, which is only the same number while ``every == 1``.
        self.updates = 0

    @torch.no_grad()
    def update(self, student: nn.Module, decay: float) -> None:
        """``theta_ema <- decay*theta_ema + (1-decay)*theta_student``, once per optimizer step.

        Fused, and mixed-dtype on purpose. With ``shadow_only=True`` the trainer keeps only the
        float32 shadow on rank 0 and casts to bf16 when saving, avoiding a third 7.2 GB bf16 model
        copy and per-step shadow->bf16 bandwidth.
        """
        self.updates += 1
        student_params = self._student_parameters(student)
        if self.dtype == torch.float32:
            # bf16 student weights upcast safely, so the fused path is exact and the fastest.
            # The movement is measured on the same fused pass: a teacher that stopped moving reads
            # as zero here, which is the one signal that distinguishes a stalled average from a
            # quiet one, so it has to be produced on every device path, not only the offloaded one.
            current = [student_params[name].detach() for name in self.keys]
            with torch.no_grad():
                total_sq = torch.zeros((), device=self.shadow[0].device)
                for shadow, parameter in zip(self.shadow, current, strict=True):
                    diff = torch.sub(parameter.to(device=shadow.device, dtype=torch.float32), shadow)
                    total_sq += diff.pow(2).sum()
                self.step_norm = float(total_sq.sqrt())
            torch._foreach_mul_(self.shadow, decay)
            torch._foreach_add_(self.shadow, current, alpha=1 - decay)
        else:
            # bf16 -> fp16 is a narrowing cast, so the fused ops refuse the mix; one tensor at a
            # time keeps the temporary to a single tensor instead of a whole model copy
            for name, shadow in zip(self.keys, self.shadow, strict=True):
                shadow.mul_(decay).add_(student_params[name].detach().to(self.dtype), alpha=1 - decay)
        if self.model is not None:
            self.copy_to_model()

    def _parameters_of(self, module: nn.Module) -> dict[str, nn.Parameter]:
        """``module``'s parameters, cached per module: the walk is 1000+ entries at 3.6b params."""
        cache = getattr(self, "_param_cache", None)
        if cache is None:
            cache = self._param_cache = {}
        entry = cache.get(id(module))
        if entry is None or entry[0] is not module:
            entry = cache[id(module)] = (module, dict(module.named_parameters()))
        return entry[1]

    def _student_parameters(self, student: nn.Module) -> dict[str, nn.Parameter]:
        """``student``'s parameters, looked up once per model instead of once per step.

        ``dict(named_parameters())`` walks a 3.6b-parameter module every call; the mapping is
        stable for the life of the model, so caching it removes that walk from the step.
        """
        cached = getattr(self, "_params_cache", None)
        if cached is None or cached[0] is not student:
            self._params_cache = (student, dict(student.named_parameters()))
        return self._params_cache[1]

    @torch.no_grad()
    def sync_from(self, student: nn.Module, reference: nn.Module, *, decay: float, every: int) -> None:
        """One offloaded EMA step: ``every`` students folded at once, averaged in host memory.

        The average itself lives in host RAM, so the GPU only ever holds the bf16 forward copy the
        reference decodes through. ``decay ** every`` keeps the time constant identical to a
        per-step average, and the stream is one tensor at a time, so the transient is a single
        tensor rather than a second model. ``step_norm`` is how far the teacher just moved: a
        stalled average reads as zero here.
        """
        self.updates += 1
        decay_k = decay ** every
        student_params = self._student_parameters(student)
        # ``shadow += (1 - decay_k) (student - shadow)`` is the same recurrence as
        # ``shadow*decay_k + student*(1 - decay_k)`` and saves the 14.4 GiB clone that measuring the
        # step's movement by differencing would need. The sum of squares accumulates in one device
        # tensor, so the step costs a single host sync instead of one per parameter.
        total_sq = torch.zeros((), device=self.shadow[0].device)
        for name, shadow in zip(self.keys, self.shadow, strict=True):
            # ``.to`` returns the tensor itself when it is already float32 on that device, so the
            # subtraction must not be in place: it would rewrite the Student's weights
            moved = student_params[name].detach().to(device=shadow.device, dtype=torch.float32)
            diff = torch.sub(moved, shadow)
            total_sq += diff.pow(2).sum()
            shadow.add_(diff, alpha=1.0 - decay_k)
        self.step_norm = float(total_sq.sqrt())
        self.copy_into(reference)

    @torch.no_grad()
    def advance(self, student: nn.Module, reference: nn.Module, *, decay: float, every: int) -> None:
        """One teacher update, wherever the average lives, plus the reference's forward copy."""
        if self.storage is not None and self.storage.type == "cpu":
            self.sync_from(student, reference, decay=decay, every=every)
            return
        self.update(student, decay)
        self.copy_into(reference)

    @torch.no_grad()
    def copy_into(self, module: nn.Module) -> None:
        """The averaged weights into another bf16 module: the distillation reference's forward copy."""
        named = self._parameters_of(module)
        for name, shadow in zip(self.keys, self.shadow, strict=True):
            named[name].copy_(shadow)

    def gap(self, student: nn.Module) -> float:
        """Mean |teacher - student| over the averaged tensors: a stalled average shows up here."""
        student_params = self._student_parameters(student)
        with torch.no_grad():
            total = sum((shadow.float() - student_params[name].detach().float()).abs().mean().item()
                        for name, shadow in zip(self.keys, self.shadow, strict=True))
        return total / max(len(self.keys), 1)

    @torch.no_grad()
    def copy_to_model(self) -> None:
        """The averaged weights into the bf16 copy the forward and the checkpoint use."""
        if self.model is None:
            raise RuntimeError("shadow-only EmaTeacher has no bf16 model copy; use state_dict_for_ema")
        named = dict(self.model.named_parameters())
        for name, shadow in zip(self.keys, self.shadow, strict=True):
            named[name].copy_(shadow)


# ----------------------------------------------------------------------------- step

@dataclasses.dataclass(frozen=True)
class StepTerms:
    """One step's forward: the two per-row losses. No backward yet."""

    demo_row: torch.Tensor
    aefd_row: torch.Tensor
    clean_mask: torch.Tensor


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


def student_view(batch: dict, clean: torch.Tensor) -> dict:
    """The student's micro-batch: clean rows read the identity render and the canonical instruction.

    Clean rows are the anchor that keeps FM on nominal observations, so they must not carry an
    augmentation or a paraphrase the reference does not see: one mask, one substitution, and the
    perturbed rows keep both.
    """
    mask = clean.numpy() if clean.device.type == "cpu" else clean.cpu().numpy()
    view = dict(batch)
    view[PERTURBED] = np.where(mask[:, None, None, None, None], batch[CLEAN], batch[PERTURBED])
    view["prompt"] = np.where(mask, batch["prompt"], batch["prompt_perturbed"]).tolist()
    return view


_UNSET = object()


def step_terms(net, reference_net, model: PI0Pytorch, inputs: Inputs, batch: dict, device, *,
               compute_aefd: bool = True, clean_fm_prob: float = 0.0,
               online_aug_prob: float = 0.0, flow=None,
               clean_mask=_UNSET, augmentation=_UNSET) -> StepTerms:
    """One flow state per row, the student's decode, and (when AEFD is active) the reference's.

    ``clean_mask`` and ``augmentation`` replay a prepared student view. Training leaves them unset
    and draws them here; the calibration passes the draws it made once, so its FM and SD gradients
    see the same rows under the same augmentation instead of two independent draws.
    """
    actions = inputs.actions(batch, device)  # (B, H, 32), §6's q99-normalised actions, zero-padded
    rows = actions.shape[0]

    # one (eps, t) per row, shared by both decodes: the distillation compares two decision
    # functions at the same point of the same flow, which is what makes the difference a function
    # of the two representations rather than of two draws
    # ``flow`` lets a caller reuse one draw across several backwards; the calibration needs the FM
    # and the SD gradient at the *same* point of the flow, so it draws here once and replays it.
    noise, time = flow if flow is not None else (model.sample_noise(actions.shape, device),
                                                 model.sample_time(rows, device))
    x_t, u_t = flow_terms(actions, noise, time)

    # Draw the tiny (rows,) mask on CPU so student_view never triggers a GPU->CPU sync mid-step.
    clean_cpu = (sample_clean_mask(rows, clean_fm_prob, torch.device("cpu"))
                 if clean_mask is _UNSET else clean_mask)
    clean = clean_cpu.to(device=device, non_blocking=True)
    augment = (online_augmentation(clean, batch["prompt"], online_aug_prob, device)
               if augmentation is _UNSET else augmentation)
    student_out = net(inputs.observation(student_view(batch, clean_cpu), image_key=PERTURBED, device=device,
                                         augment=augment), x_t, time)
    demo_row = demo_row_loss(student_out, u_t)
    if not compute_aefd:
        return StepTerms(demo_row=demo_row, aefd_row=torch.zeros(rows, device=device), clean_mask=clean)

    with torch.inference_mode():
        # the frozen reference reads the clean view; a target, so no graph and no activation memory
        reference_out = reference_net(inputs.observation(batch, image_key=CLEAN, device=device), x_t, time)
    # Clean rows anchor L_FM on nominal observations only; scale perturbed rows by 1/(1-p) so
    # E[aefd_row.mean()] stays the per-perturbed-row MSE and the term is additive across ranks.
    keep = (~clean).to(dtype=torch.float32) / (1.0 - clean_fm_prob)
    return StepTerms(demo_row=demo_row, aefd_row=aefd_row_loss(student_out, reference_out) * keep,
                     clean_mask=clean)


def step_metrics(terms: StepTerms, *, weight: float, decay: float) -> dict:
    """The per-step log line: both losses, the two schedules and the clean-row share."""
    return {
        "fm_demo": terms.demo_row.mean().detach(),
        "aefd": terms.aefd_row.mean().detach(),
        "aefd_weight": weight,
        "ema_decay": decay,
        "clean_fm_frac": terms.clean_mask.float().mean().detach(),
    }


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


def average_full_gradients(parameters, full_parameters) -> None:
    """Reduce the parameters outside ``parameters`` so the diagnostic full-model norm is global.

    The VLM scope is reduced explicitly by ``average_gradients``; the full-model norm is a second,
    diagnostic scope over the same global batch. Reducing only the remainder keeps that number
    global without a second all-reduce of every VLM gradient.
    """
    if not dist.is_initialized():
        return
    measured = {id(parameter) for parameter in parameters}
    average_gradients([parameter for parameter in full_parameters if id(parameter) not in measured])


def calibrate(net, reference_net, model: PI0Pytorch, inputs: Inputs, batches, device, *, parameters,
              steps: int, target: float, clean_fm_prob: float = 0.0, online_aug_prob: float = 0.0,
              accum: int = 1, full_parameters=None) -> dict:
    """The AEFD/FM gradient-norm ratio over ``steps`` steps, and the weight that puts AEFD at ``target``.

    Two backward passes per step: the norm of ``d mean(L_demo)`` and of ``d mean(L_AEFD)``
    at the same batch, so the ratio is measured in this model's gradients rather than guessed from
    loss magnitudes. The flow draw and the student view (clean mask plus online augmentation) are
    drawn once per microbatch and replayed in both passes, so the two norms are measured on the
    same inputs. Nothing is stepped and no EMA is applied, so the weights stay the ones the run
    starts from.

    ``parameters`` is the trainable VLM: the scope the share is defined over. With the expert frozen
    there is no other gradient in the model, and naming the scope in the report is what keeps a
    later comparison from reading the same number under a different name. ``full_parameters`` (when
    given) is only for the diagnostic full-model norm, which is reduced over every rank as well.
    """
    if steps < 1:
        raise ValueError("calibration needs at least one batch")
    weight_for_grad_share(1.0, target)  # validate before building an expensive graph
    parameters = list(parameters)
    model.zero_grad(set_to_none=True)
    # One *effective* batch is ``accum`` microbatches whose gradients accumulate before the ranks
    # average them, which is what training does per optimizer step: the ratio has to be measured at
    # the batch the run actually takes a step with, not at one microbatch of it.
    accum = max(1, int(accum))
    demo_norms, aefd_norms, full_norms = [], [], []
    for _ in range(steps):
        # The two norms need separate accumulations, so the effective batch is walked twice. One
        # flow draw per microbatch is replayed in both passes, which is what keeps the two gradients
        # at the same point of the same flow; holding the graphs instead would need `accum` of them
        # live at once and does not fit beside the optimiser (measured: OOM at 67.8 GiB of training).
        microbatches = [next(batches) for _ in range(accum)]
        # The flow *and* the student view are drawn once per microbatch and replayed in both passes.
        # Sharing only the flow left `step_terms` free to draw a second online augmentation, so the
        # FM and SD norms would be measured on different inputs. A unit test drives this with a stub
        # batch and no Inputs; then there is nothing to prepare and each pass draws its own.
        if inputs is None:
            flows = [None] * accum
            prepared = [(_UNSET, _UNSET)] * accum
        else:
            flows, prepared = [], []
            for batch in microbatches:
                actions = inputs.actions(batch, device)
                flows.append((model.sample_noise(actions.shape, device),
                              model.sample_time(actions.shape[0], device)))
                clean_cpu = sample_clean_mask(actions.shape[0], clean_fm_prob, torch.device("cpu"))
                clean = clean_cpu.to(device=device, non_blocking=True)
                augmentation = online_augmentation(clean, batch["prompt"], online_aug_prob, device, replay=True)
                prepared.append((clean_cpu, augmentation))
        for kind, norms in (("demo", demo_norms), ("aefd", aefd_norms)):
            for batch, flow, (clean_mask, augmentation) in zip(microbatches, flows, prepared,
                                                               strict=True):
                terms = step_terms(net, reference_net, model, inputs, batch, device, compute_aefd=True,
                                   clean_fm_prob=clean_fm_prob, online_aug_prob=online_aug_prob,
                                   flow=flow, clean_mask=clean_mask, augmentation=augmentation)
                row = terms.demo_row if kind == "demo" else terms.aefd_row
                # divide as training does, so the accumulated sum is a mean over the effective batch
                (row.mean() / accum).backward()
            average_gradients(parameters)
            if full_parameters is not None:
                average_full_gradients(parameters, full_parameters)
            norms.append(grad_norm(parameters))
            if full_parameters is not None:
                full_norms.append((kind, grad_norm(list(full_parameters))))
            model.zero_grad(set_to_none=True)
        del microbatches, flows, prepared
    if not any(aefd_norms):
        raise RuntimeError(f"no AEFD gradient in {steps} steps: the student's prefix carries no path to "
                           f"the action expert, so there is nothing to calibrate")
    demo_mean, aefd_mean = float(np.mean(demo_norms)), float(np.mean(aefd_norms))
    if not math.isfinite(demo_mean) or demo_mean <= 0:
        raise ValueError("FM gradient norm must be finite and positive")
    ratio = aefd_mean / demo_mean
    weight = weight_for_grad_share(ratio, target)
    full = {}
    if full_norms:
        full = {"full_demo_grad_norm_mean": float(np.mean([n for kind, n in full_norms if kind == "demo"])),
                "full_aefd_grad_norm_mean": float(np.mean([n for kind, n in full_norms if kind == "aefd"])),
                "full_scope": "all_trainable_parameters_global_batch",
                "full_note": "logged for inspection; the target share is defined on the VLM scope above"}
    return {"steps": steps, "accum": accum, "effective_batch": None, **full,
            "augmentation_replay": "per_microbatch_seed_v1" if online_aug_prob > 0 else "off",
            "demo_grad_norm_mean": demo_mean, "aefd_grad_norm_mean": aefd_mean,
            "aefd_per_demo": ratio, "target_share": target, "weight": weight,
            "weighted_grad_share": weight * aefd_mean / (demo_mean + weight * aefd_mean),
            "loss": "fm_plus_weight_aefd", "aefd_channels": ACTION_DIM_REAL,
            "clean_fm_prob": clean_fm_prob,
            "gradient_scope": "vlm_trainable_parameters_global_batch"}


def no_sync(ddp_net):
    """One all-reduce per calibration backward instead of two: these gradients are only measured."""
    return ddp_net.no_sync() if ddp_net is not None else contextlib.nullcontext()


# ----------------------------------------------------------------------------- data

def load_paraphrases(path: Path | None) -> dict[str, list[str]] | None:
    """The verified paraphrase bank, ``{canonical instruction: [paraphrase, ...]}``.

    Verified means: objects, colours, spatial relations, direction and action order preserved, and
    strictly disjoint from LIBERO-Plus test instructions. That is a property of the file, not of the
    code, which is why the bank is an input rather than something generated here.
    """
    if path is None:
        return None
    bank: Mapping[str, Iterable[str]] = json.loads(path.read_text())
    return {str(canonical): [str(option) for option in options] for canonical, options in bank.items()}


def _seed_worker(_worker_id: int) -> None:
    """Give each forked DataLoader worker its own variant RNG stream."""
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "reseed"):
        info.dataset.reseed(int(info.seed) % (2**63 - 1))


def paired_loader(dataset: PairedDataset, batch: int, *, workers: int, seed: int):
    """One §6 batch per step, endless and rank-distinct.

    ``pairset.collate`` stacks the samples into the §6 dict; the batch size is fixed because a graph
    whose batch changes per step is what makes dynamo recompile. The seed differs per rank so the
    ranks do not all train on the same pairs, and ``_seed_worker`` diverges each worker's variant
    stream.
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
    by_type: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for g in grads:
        by_type.setdefault((g.device, g.dtype), []).append(g.detach())
    norms = [n.to(dtype=torch.float32) for group in by_type.values() for n in torch._foreach_norm(group, 2.0)]
    total_norm = float(torch.linalg.vector_norm(torch.stack(norms), dtype=torch.float32))
    clip_coef = float(max_norm) / (total_norm + 1e-6)
    if math.isfinite(clip_coef) and clip_coef < 1.0:
        for group in by_type.values():
            torch._foreach_mul_(group, clip_coef)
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

    Pure-BF16 AdamW stalls at these learning rates: for any weight with ``|w| >= 1e-3``, half a BF16
    ULP is ``>= 1e-5``, so updates round back to zero every step. Keeping FP32 master weights and
    FP32 AdamW moments accumulates every update exactly, then casts back to BF16 for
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
            by_owner_dtype: dict[tuple[int, torch.dtype], list[nn.Parameter]] = {}
            for idx, param in enumerate(self._params):
                if param.grad is None:
                    continue
                by_owner_dtype.setdefault((self._owners[idx], param.dtype), []).append(param)
            for (owner, dtype), group in by_owner_dtype.items():
                if self._rank == owner:
                    flat = torch.cat([p.data.reshape(-1) for p in group])
                else:
                    flat = torch.empty(sum(p.numel() for p in group), dtype=dtype, device=group[0].device)
                dist.broadcast(flat, src=owner)
                if self._rank != owner:
                    offset = 0
                    for p in group:
                        n = p.numel()
                        p.data.copy_(flat[offset:offset + n].view_as(p.data))
                        offset += n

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


def state_dict_for_ema(ema: EmaTeacher, template: nn.Module) -> dict[str, torch.Tensor]:
    """Un-shared CPU state dict for ``ema``, built from FP32 shadows + non-averaged ``template`` tensors."""
    shadows = dict(zip(ema.keys, ema.shadow, strict=True))
    param_ptrs = {p.data_ptr(): shadows[name] for name, p in template.named_parameters() if name in shadows}
    seen, out = set(), {}
    for name, tensor in template.state_dict().items():
        if name in shadows:
            out[name] = shadows[name].to(dtype=tensor.dtype).detach().cpu().contiguous()
        elif tensor.data_ptr() in param_ptrs:
            out[name] = param_ptrs[tensor.data_ptr()].to(dtype=tensor.dtype).detach().cpu().contiguous()
        else:
            shared = tensor.data_ptr() in seen
            seen.add(tensor.data_ptr())
            out[name] = (tensor.detach().cpu().clone() if shared else tensor.detach().cpu()).contiguous()
    return out


def _save_state_dict(state: dict[str, torch.Tensor], out: Path, name: str, norm_stats, meta: dict) -> Path:
    final, tmp = out / name, out / f".tmp_{name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    safetensors.torch.save_file(state, str(tmp / "model.safetensors"), metadata={"format": "pt"})
    save_norm_stats(tmp / "assets" / ASSET_ID, norm_stats)
    (tmp / "aefd.json").write_text(json.dumps(meta, indent=1, default=str))
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return final


def save(model: PI0Pytorch, out: Path, name: str, norm_stats, meta: dict) -> Path:
    """An openpi PyTorch checkpoint: ``serve_policy.py`` loads it."""
    return _save_state_dict(state_dict_for_saving(model), out, name, norm_stats, meta)


def save_ema(ema: EmaTeacher, out: Path, name: str, norm_stats, meta: dict, *,
             template: PI0Pytorch | None = None) -> Path:
    """Save the evaluation EMA as an evaluable openpi PyTorch checkpoint."""
    if ema.model is not None:
        ema.copy_to_model()
        return save(ema.model, out, name, norm_stats, meta | {"weights": "ema"})
    if template is None:
        raise ValueError("shadow-only EmaTeacher requires template=student when saving")
    return _save_state_dict(state_dict_for_ema(ema, template), out, name, norm_stats, meta | {"weights": "ema"})


TRAINING_STATE_CONTRACT = ("init", "data", "norm_stats", "official_data", "steps", "task_warmup",
                           "sd_ramp", "sd_stop_step", "batch", "accum")


def training_state_contract(args) -> dict:
    return {key: str(getattr(args, key)) for key in TRAINING_STATE_CONTRACT}


def save_training_state(path: Path, *, step: int, lam_max: float | None, optim, teacher_ema,
                        args, world: int) -> None:
    """A diagnostic snapshot: rank 0's optimiser shard, the EMA and the schedule position.

    It is **not** a resumable checkpoint. It does not contain the Student weights and it does not
    contain the paired sampler's position, so ``main`` refuses ``--resume-state`` for every mode.
    The payload says so explicitly, and the fields are still worth keeping for postmortems.
    """
    payload = {"resumable": False, "step": step, "lam_max": lam_max, "world": world,
               "optim": optim.state_dict(), "contract": training_state_contract(args),
               "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                       "python": random.getstate(),
                       "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
    if teacher_ema is not None:
        payload |= {"teacher_keys": list(teacher_ema.keys),
                    "teacher_shadow": [tensor.detach().cpu() for tensor in teacher_ema.shadow]}
    torch.save(payload, path)


def load_training_state(path: Path, *, optim, teacher_ema, args, world: int):
    """Restore a saved state and return ``(completed_step, lambda_max)``."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    saved = payload.get("contract", {})
    current = training_state_contract(args)
    mismatch = {key: (saved.get(key), current.get(key)) for key in TRAINING_STATE_CONTRACT
                if saved.get(key) != current.get(key)}
    if mismatch:
        raise ValueError(f"{path} was written for a different contract: {mismatch}")
    if payload.get("world") != world:
        raise ValueError(f"{path} was written for {payload.get('world')} ranks, this run has {world}")
    optim.load_state_dict(payload["optim"])
    if teacher_ema is not None:
        if payload.get("teacher_keys") != list(teacher_ema.keys):
            raise ValueError(f"{path} holds a different teacher parameter set")
        for shadow, saved_tensor in zip(teacher_ema.shadow, payload["teacher_shadow"], strict=True):
            shadow.copy_(saved_tensor.to(device=shadow.device, dtype=shadow.dtype))
    torch.set_rng_state(payload["rng"]["torch"])
    np.random.set_state(payload["rng"]["numpy"])
    random.setstate(payload["rng"]["python"])
    cuda = payload["rng"].get("cuda")
    if cuda is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda)
    return int(payload["step"]), payload.get("lam_max")


def refuse_unimplemented_resume(args) -> None:
    """Resume is disabled for every mode until the state is distributed and complete.

    ``save_training_state`` writes rank 0's optimiser shard only, never stores the Student weights,
    and does not record the paired sampler's position, so a restore disagrees with the live shards
    and silently restarts the data. The review allows an explicit refusal in place of a distributed
    checkpoint protocol; the refusal is not scoped to the continuous mode because the same file is
    written by every mode that opts in.
    """
    if getattr(args, "resume_state", None) is not None:
        raise SystemExit(
            "--resume-state is disabled: save_training_state writes rank 0's optimiser shard only "
            "and does not restore the Student or the data position. Restart from step 0, or "
            "implement the distributed checkpoint protocol first.")


def calibration_dataset(args, *, space, rank: int):
    """A paired dataset instance for the boundary calibration, independent of the training one.

    ``PairedDataset.__getitem__`` advances a mutable variant RNG owned by the dataset, so an iterator
    over the training instance would change the pairs the run draws after the boundary. This builds a
    separate instance with a separate seed; the two calls in a run (main stream, calibration stream)
    therefore cannot influence each other.
    """
    seed = args.seed * 104729 + 7919 + rank
    return PairedDataset(args.data, space=space, horizon=args.action_horizon, seed=seed,
                         max_resident=32, max_bytes=1 * 2**30,
                         paraphrases=load_paraphrases(args.paraphrase_file),
                         paraphrase_prob=args.paraphrase_prob)


def resume_skip_counts(start_step: int, task_warmup: int) -> tuple[int, int]:
    """How many batches each stream must replay to restore the position a state file recorded.

    Both loaders are deterministic given their seeds, so replaying is an exact restore of the data
    stream, which is what a resume needs; dropping it would silently restart the schedule at the
    beginning of the data.
    """
    if not task_warmup:
        return 0, start_step
    return min(start_step, task_warmup), max(0, start_step - task_warmup)


def observation_to(observation, device):
    """openpi's ``Observation`` onto the device, without touching dtype or layout."""
    def move(value):
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(np.asarray(value))
        return tensor.to(device, non_blocking=True)

    return dataclasses.replace(
        observation,
        images={key: move(value) for key, value in observation.images.items()},
        image_masks={key: move(value) for key, value in observation.image_masks.items()},
        state=move(observation.state),
        tokenized_prompt=move(observation.tokenized_prompt),
        tokenized_prompt_mask=move(observation.tokenized_prompt_mask),
    )


def boundary_calibration(*, net, reference_net, student, inputs, batches, device, vlm_parameters,
                         args, out, world, teacher_ema) -> float:
    """Measure the distillation share at the phase boundary and return ``lambda_max``.

    Uses the Student and the teacher *as they are* at that step — not the base weights and not a
    frozen copy — over ``--sd-calibrate-batches`` effective batches of the paired stream, through a
    dedicated iterator so the training sampler is not advanced. ``net`` is the unwrapped Student
    forward: the calibration reduces gradients explicitly instead of going through DDP's reducer.
    Nothing is stepped: no optimiser update, no clipping, no scheduler advance, no EMA update, and
    the RNG state is restored so the training stream continues where it would have.
    """
    if teacher_ema is not None:
        teacher_ema.copy_into(reference_net.model)   # the block below queries the current average
    # the calibration draws noise, timesteps and augmentations from the same streams training uses,
    # so every one of them -- including CUDA's -- is restored to leave the run's sequence untouched
    saved = (torch.get_rng_state(), np.random.get_state(), random.getstate(),
             torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    try:
        report = calibrate(net, reference_net, student, inputs, batches, device,
                           parameters=vlm_parameters, steps=args.sd_calibrate_batches,
                           target=args.sd_target_share, clean_fm_prob=args.clean_fm_prob,
                           online_aug_prob=args.online_aug_prob, accum=args.accum,
                           full_parameters=[p for p in student.parameters() if p.requires_grad])
    finally:
        torch.set_rng_state(saved[0])
        np.random.set_state(saved[1])
        random.setstate(saved[2])
        if saved[3] is not None:
            torch.cuda.set_rng_state_all(saved[3])
        student.zero_grad(set_to_none=True)
    decay = args.teacher_ema_decay if args.teacher_ema_decay is not None else args.ema
    # ``calibrate`` reports its own batch count under "steps"; in a run's boundary file that name
    # reads as the run's step budget, so it is renamed and the budget is written separately.
    report = {("calibrate_batches" if key == "steps" else key): value for key, value in report.items()}
    report |= {"completed_step": args.task_warmup, "total_steps": args.steps,
               "effective_batch": args.batch * max(1, args.accum),
               "microbatch_size": args.batch // max(1, world),
               "global_microbatch": args.batch,
               "per_rank_microbatch": args.batch // max(1, world),
               "calibration_rows": args.sd_calibrate_batches * args.batch * max(1, args.accum),
               "gradient_reduction": "explicit_all_reduce_on_unwrapped_forward",
               "init": str(args.init),
               # the two things that were actually measured: the Student as it stood at the boundary,
               # and the average that was feeding the distillation
               "student_identifier": f"step{args.task_warmup}_student",
               "teacher_identifier": f"ema_shadow_decay{decay}_every{args.teacher_ema_every}"
                                     f"_updates{args.task_warmup}",
               "teacher": args.teacher,
               "teacher_mode": ("ema" if args.teacher == "ema" else "frozen"),
               "teacher_ema_decay": decay,
               "teacher_ema_every": args.teacher_ema_every, "teacher_ema_dtype": args.teacher_ema_dtype,
               "freeze_expert": args.freeze_expert, "clean_fm_prob": args.clean_fm_prob,
               "online_aug_prob": args.online_aug_prob, "paraphrase_prob": args.paraphrase_prob,
               "action_horizon": args.action_horizon, "batch": args.batch, "accum": args.accum,
               "world": world, "norm_stats": str(args.norm_stats),
               "official_data": str(args.official_data), "seed": args.seed}
    if is_main_rank():
        path = out / f"grad_share_step{args.task_warmup}.json"
        path.write_text(json.dumps(report, indent=1))
        log.info("boundary calibration: %s", json.dumps(report))
    return float(report["weight"])


PROFILING = False
PROFILE: dict[str, float] = {}


def nanmean_quiet(values):
    """``np.nanmean`` without the warning an all-NaN column raises (phase 0 logs no clean fraction).

    Non-numeric entries are dropped rather than averaged: a label such as ``loader`` is a property of
    the line, and putting it through ``np.mean`` is how a run dies on a unicode ufunc.
    """
    numbers = [float(v) for v in values if isinstance(v, int | float) and not math.isnan(float(v))]
    return float(np.mean(numbers)) if numbers else float("nan")


def profile_stage(name: str, seconds: float) -> None:
    """Add one segment's seconds to the step profiler (no-op unless the run asks for it)."""
    if PROFILING:
        PROFILE[name] = PROFILE.get(name, 0.0) + float(seconds)


def map_stage(name: str, seconds: float) -> None:
    profile_stage(name, seconds)


def rank_mean(value: float) -> float:
    """The mean of a scalar over ranks: the log reports the run, not rank 0's slice of it."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return float(value)
    tensor = torch.tensor([float(value)], dtype=torch.float64, device=torch.cuda.current_device()
                          if torch.cuda.is_available() else "cpu")
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item()) / dist.get_world_size()


def is_main_rank() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def distillation_enabled(args) -> bool:
    """Resolve the objective once for data loading, calibration, training and checkpoint metadata."""
    if args.task_warmup:
        # Both continuous arms receive --aefd-weight 0. Only the boundary share selects SD.
        return args.sd_target_share > 0
    return bool(args.calibrate_grad_share) or args.aefd_weight > 0


def teacher_metadata(args, compute_aefd: bool) -> dict:
    """The checkpoint fields that describe the arm, not the flags it was launched with.

    The FM-only control is launched with ``--teacher ema`` too (the continuous parser requires it),
    so keying the mode off the flag alone labelled a control checkpoint as an EMA distillation arm.
    ``compute_aefd`` is the arm; the flag only says which teacher a distillation arm uses.
    """
    if not compute_aefd:
        return {"teacher_mode": "none", "distill_mode": "none", "teacher": "none"}
    if args.teacher == "ema":
        decay = args.teacher_ema_decay if args.teacher_ema_decay is not None else args.ema
        return {"teacher_mode": "ema", "distill_mode": "shared_output",
                "teacher": f"ema_ema{decay:g}_{args.teacher_ema_dtype}"}
    return {"teacher_mode": "frozen", "distill_mode": "shared_output", "teacher": "checkpoint"}


def ema_updates(teacher_ema, eval_ema) -> float:
    """The advanced-average count of whichever EMA this arm actually deploys."""
    ema = teacher_ema if teacher_ema is not None else eval_ema
    return float(getattr(ema, "updates", 0)) if ema is not None else 0.0


# ----------------------------------------------------------------------------- main

def build_reference_model(config, weights, device):
    """Load the extra SD model without shifting the FM/SD training random streams.

    Checkpoint loading first initialises parameters on the target device. Those
    discarded initial values must not change subsequent training noise. Preserve
    Python and NumPy too, including when model loading raises.
    """
    device = torch.device(device)
    devices = []
    if device.type == "cuda":
        devices = [device.index if device.index is not None else torch.cuda.current_device()]
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            return build_model(config, weights, device)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def main(argv=None) -> int:
    args = parse_args(argv)
    refuse_unimplemented_resume(args)
    compute_aefd = distillation_enabled(args)
    global PROFILING
    PROFILING = bool(args.profile)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    world, rank, device = setup_distributed()
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)
    np.random.seed((args.seed + rank) % 2**32)
    random.seed(args.seed + rank)
    out = Path(args.out)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        if args.task_warmup:
            log.info("continuous_ema objective=%s sd_target_share=%g seed=%d warmup=%d steps=%d out=%s",
                     "aefd" if compute_aefd else "fm_only", args.sd_target_share, args.seed,
                     args.task_warmup, args.steps, out)
        # Distributed resume is disabled. A second writer must not replace the run identity
        # and append its measurements to the first run's metrics.jsonl.
        try:
            with (out / "args.json").open("x" if args.task_warmup else "w") as stream:
                json.dump(vars(args), stream, indent=1, default=str)
        except FileExistsError as exc:
            raise SystemExit(f"Existing continuous run at {out}. Select a fresh --out or RUN_TAG.") from exc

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
                            seed=args.seed * 1000 + rank, max_resident=128, max_bytes=1 * 2**30,
                            paraphrases=load_paraphrases(args.paraphrase_file),
                            paraphrase_prob=args.paraphrase_prob)
    if args.batch % world:
        raise SystemExit(f"--batch {args.batch} is not divisible by world size {world}")
    batches = paired_loader(dataset, args.batch // world, workers=args.workers, seed=args.seed * 1000 + rank)
    official_batches = calibration_batches = None
    if args.task_warmup:
        from ecsd.data.official import official_loader

        # phase 1 reads the official LIBERO stream and nothing else; the calibration gets its own
        # paired iterator so measuring the share cannot advance the training sampler
        official_batches = official_loader(root=args.official_data, norm_stats_path=args.norm_stats,
                                           batch=args.batch // world, action_horizon=args.action_horizon,
                                           world=world, rank=rank, workers=args.official_workers,
                                           # the *same* seed on every rank: a DistributedSampler
                                           # shards one permutation, so a per-rank seed would give
                                           # each rank a different permutation and overlapping data
                                           seed=args.seed * 7919)
        # iter(DataLoader) already starts workers and prefetches data. FM never calibrates.
        if compute_aefd:
            calibration_stream = calibration_dataset(args, space=space, rank=rank)
            calibration_batches = paired_loader(calibration_stream, args.batch // world,
                                                workers=args.workers, seed=args.seed * 104729 + rank + 1)
    if is_main:
        log.info("data: %s", json.dumps(dataset.stats()))

    student = build_model(config, args.init, device)
    # decided once at startup, never mid-run: a graph (or batch) that changes after step 0 makes the
    # run's timings, checkpoints and comparisons inconsistent
    if args.grad_checkpoint:
        student.gradient_checkpointing_enable()
    if args.freeze_expert:
        # before DDP and before the optimizer: both derive their parameter set from requires_grad,
        # and a frozen expert that reaches the reducer is a 300m-parameter all-reduce of zeros
        for name, parameter in student.named_parameters():
            if is_expert_param(name):
                parameter.requires_grad_(False)
    reference_net = None
    if compute_aefd:
        # Initialise from the checkpoint; EMA mode subsequently refreshes this forward copy.
        # FM-only does not build the reference. Isolate its discarded random initialization
        # so selecting SD does not shift the student's subsequent random draws.
        reference_net = VelocityNet(build_reference_model(config, args.init, device),
                                    image_keys=CAMERA_SLOTS).requires_grad_(False).eval()
        reference_net_model = reference_net.model
    # Evaluation EMA is saved by rank 0 only and never runs forward during training: keeping a
    # shadow-only FP32 copy on rank 0 saves 7.2 GiB on rank 0, 19.2 GiB on ranks 1..N-1, and
    # avoids a redundant 7.2 GB checkpoint load and per-step bf16 copy.
    # The teacher decides whether an arm is a *distillation* arm at all: `checkpoint` freezes
    # --init and distils towards it, `ema` distils towards a moving average of the student. The
    # average has to live on every rank, because every rank decodes through the reference; the
    # evaluation checkpoint is the same object on rank 0, so it costs no second shadow.
    averaged = None if not args.freeze_expert else (lambda name: not is_expert_param(name))
    vlm_parameters = [parameter for name, parameter in student.named_parameters()
                      if parameter.requires_grad and not is_expert_param(name)]
    teacher_ema = None
    if args.teacher == "ema" and compute_aefd:
        teacher_ema = EmaTeacher(student, only=averaged, shadow_only=True,
                                 dtype=torch.float16 if args.teacher_ema_dtype == "fp16" else torch.float32,
                                 device=args.teacher_ema_device)
        log.info("teacher: %s average, %s %s, updated every %d step(s)", args.teacher,
                 args.teacher_ema_dtype, args.teacher_ema_device, args.teacher_ema_every)
    eval_ema = None
    if is_main and not args.calibrate_grad_share:
        eval_ema = teacher_ema if teacher_ema is not None else EmaTeacher(student, only=averaged, shadow_only=True)
    net = VelocityNet(student, image_keys=CAMERA_SLOTS)
    # The boundary calibration measures gradients, not a training step: give it an unwrapped forward
    # so DDP's reducer does not add a second, redundant all-reduce around every measured gradient.
    # The wrapper shares `student`'s parameters, so it always sees the live weights.
    calibration_net = VelocityNet(student, image_keys=CAMERA_SLOTS)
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
    if args.compile and not args.calibrate_grad_share:
        # compile the DDP wrapper, the order PyTorch documents: DDPOptimizer splits the graph along
        # the reducer's buckets. Mode "default" on purpose: max-autotune spends tens of minutes
        # benchmarking before the first step. Calibration runs only ~50 steps, so compiling it would
        # spend minutes compiling for ~25 s of compute.
        net = torch.compile(net, mode="default", dynamic=False)
        # the reference is inference and constant-shape: same treatment, and it is a third of the
        # step's forward work
        if reference_net is not None:
            reference_net = torch.compile(reference_net, mode="default", dynamic=False)
    parameters = [parameter for name, parameter in student.named_parameters()
                  if parameter.requires_grad and not is_expert_param(name)]
    meta = {"objective": "aefd" if compute_aefd else "fm_only",
            "aefd_channels": ACTION_DIM_REAL if compute_aefd else None, "init": args.init,
            # the checkpoint must describe the arm that wrote it: the control has no teacher and no
            # distillation term, and an `--teacher ema` arm is not a frozen-teacher arm
            **teacher_metadata(args, compute_aefd),
            "freeze_expert": args.freeze_expert,
            "online_aug_prob": args.online_aug_prob,
            "paraphrase_prob": args.paraphrase_prob, "clean_fm_prob": args.clean_fm_prob,
            "optimizer_precision": "fp32_master", "args": vars(args),
            "reference_init_preserves_rng": True,
            "input_contract": {"discrete_state": bool(inputs.discrete_state),
                               "state": "raw_simulator", "state_normalization": "inputs_quantile_once",
                               "action_horizon": config.action_horizon,
                               "action_dim": config.action_dim,
                               "max_token_len": config.max_token_len}}

    net.train()
    if args.calibrate_grad_share:
        report = calibrate(net, reference_net, student, inputs, batches, device, parameters=parameters,
                           steps=args.calibrate_grad_share, target=args.calibrate_target,
                           clean_fm_prob=args.clean_fm_prob, online_aug_prob=args.online_aug_prob)
        if is_main:
            report |= {"init": args.init, "norm_stats": args.norm_stats,
                       "teacher_mode": args.teacher, "distill_mode": "shared_output",
                       "freeze_expert": args.freeze_expert,
                       "online_aug_prob": args.online_aug_prob,
                       "paraphrase_prob": args.paraphrase_prob}
            log.info("gradient share: %s", json.dumps(report))
            (out / "grad_share.json").write_text(json.dumps(report, indent=1))
        if dist.is_initialized():
            dist.destroy_process_group()
        return 0

    optim = adamw(student, args)

    # line buffered: the file is how a run is watched from outside (the job log is dominated by
    # NCCL and paginated), and a block-buffered 8 KB buffer hides hundreds of steps
    metrics_file = (out / "metrics.jsonl").open("a", buffering=1) if is_main else None
    history, started = [], time.time()
    lam_max = None
    start_step = 0
    ema_decay = (args.teacher_ema_decay
                 if teacher_ema is not None and args.teacher_ema_decay is not None else args.ema)
    for step in range(start_step, args.steps):
        clean_phase = bool(args.task_warmup) and step < args.task_warmup
        if args.task_warmup and compute_aefd and not clean_phase and lam_max is None:
            raise RuntimeError("the paired phase started without a calibrated lambda: the boundary "
                               "measurement must run once, on every rank, at the end of the warmup")
        t_data = time.time()
        data_s = 0.0
        for group in optim.param_groups:
            group["lr"] = lr_at(step, args)
        if clean_phase:
            weight = 0.0
        elif args.task_warmup:
            weight = 0.0 if not compute_aefd else sd_weight(
                step, lam=lam_max, task_warmup=args.task_warmup, ramp=args.sd_ramp,
                stop_step=args.sd_stop_step)
        else:
            weight = aefd_weight(step, weight=args.aefd_weight, warmup=args.aefd_warmup)
        t_compute = time.time()
        # Gradient accumulation: the mean loss of --accum micro-batches is the mean loss of one
        # larger batch, so the gradient is the same one a bigger --batch would produce (both terms
        # average over rows, and every micro-batch has the same row count). Only memory differs.
        demo_sum = aefd_sum = last = None
        if clean_phase:
            # Phase 1 is openpi's own forward: its `train=True` preprocessing and its own noise,
            # time and loss, drawn per microbatch. No teacher forward, no distillation term.
            fm_terms = []
            for micro in range(args.accum):
                observation, actions = next(official_batches)
                observation = observation_to(observation, device)
                actions = actions.to(device=device, dtype=torch.float32)
                if micro == 0:
                    data_s = time.time() - t_data
                # openpi's own noise, timestep and flow state; the decode goes through this
                # repository's one forward with the official preprocessing switched on, so the
                # arithmetic is openpi's `forward` with the loss written out in float32
                noise = student.sample_noise(actions.shape, device)
                timestep = student.sample_time(actions.shape[0], device)
                x_t, u_t = flow_terms(actions, noise, timestep)
                with no_sync(None if micro == args.accum - 1 else ddp_net):
                    t_core = time.time()
                    velocity = net(observation, x_t, timestep, train=True)
                    micro_loss = (velocity.float() - u_t.float()).pow(2).mean()
                    map_stage("forward", time.time() - t_core)
                    t_back = time.time()
                    (micro_loss / args.accum).backward()
                    map_stage("backward", time.time() - t_back)
                fm_terms.append(float(micro_loss.detach()))
            loss = sum(fm_terms) / len(fm_terms)
            sd_value = 0.0
            fm_value = rank_mean(loss)
            t_clip = time.time()
            clip_norm = clip_grad_norm_fp32(student.parameters(), max_norm=args.clip)
            map_stage("clip", time.time() - t_clip)
            t_step = time.time()
            optim.step()
            optim.zero_grad(set_to_none=True)
            map_stage("optim", time.time() - t_step)
            t_teacher = time.time()
            if eval_ema is not None and eval_ema is not teacher_ema:
                # the deployed average has to move from step 1 in every phase. When the teacher *is*
                # this average (--teacher ema), its own update below already moves it once per step;
                # updating both would apply the average twice and shorten its memory.
                eval_ema.update(student, args.ema)
            if teacher_ema is not None:
                teacher_ema.advance(student, reference_net_model, decay=ema_decay,
                                    every=args.teacher_ema_every)
            map_stage("teacher", time.time() - t_teacher)
            if device.type == "cuda":
                torch.cuda.synchronize()
            compute_s = time.time() - t_compute
            if not math.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            if (args.task_warmup and compute_aefd and lam_max is None
                    and step + 1 == args.task_warmup):
                # One all-rank call, after this step's optimiser and EMA update and before the 10k
                # checkpoint. The report and the saved state carry the calibrated lambda, and every
                # rank holds the same value for the first paired update.
                lam_max = boundary_calibration(
                    net=calibration_net, reference_net=reference_net, student=student, inputs=inputs,
                    batches=calibration_batches, device=device, vlm_parameters=vlm_parameters,
                    args=args, out=out, world=world, teacher_ema=teacher_ema)
            if is_main:
                record = {"phase": 0.0, "fm_demo": fm_value, "aefd": 0.0, "aefd_weight": 0.0,
                          # every row is an original demonstration: no pairing, no extra jitter
                          "clean_fm_frac": 1.0,
                          "student_clean_frac": 1.0,
                          "student_perturbed_frac": 0.0,
                          "ema_updates": ema_updates(teacher_ema, eval_ema),
                          "ema_decay": float(ema_decay),
                          "teacher_step_norm": teacher_ema.step_norm if teacher_ema is not None else 0.0}
                if device.type == "cuda":
                    record["peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
                    torch.cuda.reset_peak_memory_stats()
                history.append(record | {"grad_norm": float(clip_norm), "data_s": data_s,
                                         "compute_s": compute_s, "wall_s": data_s + compute_s})
                # Close the last official window even for a shortened, unaligned warmup.
                if (step + 1) % args.log_every == 0 or step + 1 == args.task_warmup:
                    merged = {key: nanmean_quiet([entry.get(key, float("nan")) for entry in history])
                          for key in history[-1]}
                    merged |= {"step": step + 1, "lr": lr_at(step, args), "loader": "official",
                               "s_per_step": (time.time() - started) / len(history)}
                    if PROFILING and PROFILE:
                        count = max(1, len(history))
                        merged |= {f"t_{name}": total / count for name, total in PROFILE.items()}
                        PROFILE.clear()
                    log.info(json.dumps(merged))
                    metrics_file.write(json.dumps(merged) + "\n")
                    metrics_file.flush()
                    history, started = [], time.time()
                if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < args.steps:
                    save(student, out, f"step_{step + 1}", norm_stats,
                         meta | {"step": step + 1, "weights": "student"})
                    save_ema(eval_ema, out, f"step_{step + 1}_ema", norm_stats,
                             meta | {"step": step + 1}, template=student)
                    if args.save_training_state:
                        save_training_state(out / f"train_state_step{step + 1}.pt", step=step + 1,
                                            lam_max=lam_max, optim=optim, teacher_ema=teacher_ema,
                                            args=args, world=world)
            continue
        # After the optional SD window, retain the FM path and EMA updates but
        # skip the reference forward entirely. The default (stop_step=0) is unchanged.
        active_aefd = compute_aefd and not (args.sd_stop_step and step >= args.sd_stop_step)
        batch = next(batches)
        data_s = time.time() - t_data
        for micro in range(args.accum):
            if micro:
                batch = next(batches)
            # Only the last micro-batch may all-reduce. Under static_graph the DDP reducer records
            # the parameter set on its first sync, so a second synchronised backward inside one
            # optimizer step fails with "expected to have finished reduction in the prior
            # iteration" -- which is how the first accumulated run died. /accum before the backward
            # is what makes the sum of micro-batches the mean of one larger batch.
            with no_sync(None if micro == args.accum - 1 else ddp_net):
                t_core = time.time()
                terms = step_terms(net, reference_net, student, inputs, batch, device,
                                   compute_aefd=active_aefd, clean_fm_prob=args.clean_fm_prob,
                                   online_aug_prob=args.online_aug_prob)
                scaled = dataclasses.replace(
                    terms, demo_row=terms.demo_row.float() / args.accum,
                    aefd_row=terms.aefd_row.float() / args.accum)
                micro_loss = (total_row_loss(scaled.demo_row, scaled.aefd_row, weight).mean()
                              if active_aefd else scaled.demo_row.mean())
                map_stage("forward", time.time() - t_core)
                t_back = time.time()
                micro_loss.backward()
                map_stage("backward", time.time() - t_back)
            demo_sum = scaled.demo_row if demo_sum is None else demo_sum + scaled.demo_row
            aefd_sum = scaled.aefd_row if aefd_sum is None else aefd_sum + scaled.aefd_row
            last = terms
        loss = (total_row_loss(demo_sum, aefd_sum, weight).mean() if active_aefd
                else demo_sum.mean())
        # the log is a property of the run, so both terms are averaged over ranks and reduced in
        # float32: a bf16 mean over 256 rows of eight ranks is a worse number than the loss deserves
        fm_value = rank_mean(float(demo_sum.float().mean())) if demo_sum is not None else rank_mean(float(loss))
        sd_value = rank_mean(float(aefd_sum.float().mean())) if aefd_sum is not None else 0.0
        t_clip = time.time()
        clip_norm = clip_grad_norm_fp32(student.parameters(), max_norm=args.clip)
        map_stage("clip", time.time() - t_clip)
        t_step = time.time()
        optim.step()
        optim.zero_grad(set_to_none=True)
        map_stage("optim", time.time() - t_step)
        if teacher_ema is not None:
            # every rank advances the teacher and writes it into the reference's forward copy; the
            # in-place copy keeps the parameter pointers torch.compile captured
            t_teacher = time.time()
            if (step + 1) % args.teacher_ema_every == 0:
                teacher_ema.advance(student, reference_net_model, decay=ema_decay,
                                    every=args.teacher_ema_every)
            map_stage("teacher", time.time() - t_teacher)
        elif eval_ema is not None:
            if eval_ema is not teacher_ema:
                # rank-0 shadow-only EMA, once per optimizer step; with --teacher ema the teacher
                # update below is that same average, so it must not be applied twice
                eval_ema.update(student, args.ema)
        # the optimiser, the clip and the EMA copy force a full synchronisation, so they belong
        # inside the measured region; without the sync the timer would only measure kernel launches
        if device.type == "cuda":
            torch.cuda.synchronize()
        compute_s = time.time() - t_compute
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")

        if is_main:
            record = {key: float(value) for key, value in step_metrics(last, weight=weight, decay=args.ema).items()}
            record |= {"phase": 1.0 if args.task_warmup else 0.0, "fm_demo": fm_value, "aefd": sd_value,
                       "clean_fm_frac": float(args.clean_fm_prob),
                       "student_clean_frac": float(args.clean_fm_prob),
                       "student_perturbed_frac": float(1.0 - args.clean_fm_prob),
                       "ema_updates": ema_updates(teacher_ema, eval_ema),
                       "ema_decay": float(ema_decay)}
            if teacher_ema is not None:
                record["teacher_step_norm"] = teacher_ema.step_norm
            if device.type == "cuda":
                record["peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
                torch.cuda.reset_peak_memory_stats()
            history.append(record | {"grad_norm": float(clip_norm), "data_s": data_s,
                                     "compute_s": compute_s, "wall_s": data_s + compute_s})
            if (step + 1) % args.log_every == 0 or step == args.steps - 1:
                merged = {key: nanmean_quiet([entry.get(key, float("nan")) for entry in history])
                          for key in history[-1]}
                merged |= {"step": step + 1, "lr": lr_at(step, args), "loader": "paired",
                           "s_per_step": (time.time() - started) / len(history)}
                if PROFILING and PROFILE:
                    count = max(1, len(history))
                    merged |= {f"t_{name}": total / count for name, total in PROFILE.items()}
                    PROFILE.clear()
                log.info(json.dumps(merged))
                metrics_file.write(json.dumps(merged) + "\n")
                metrics_file.flush()
                history, started = [], time.time()
            if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < args.steps:
                save(student, out, f"step_{step + 1}", norm_stats,
                     meta | {"step": step + 1, "weights": "student"})
                save_ema(eval_ema, out, f"step_{step + 1}_ema", norm_stats, meta | {"step": step + 1},
                         template=student)
                if args.save_training_state:
                    save_training_state(out / f"train_state_step{step + 1}.pt", step=step + 1,
                                        lam_max=lam_max, optim=optim, teacher_ema=teacher_ema,
                                        args=args, world=world)
    if is_main:
        path = save(student, out, "final", norm_stats, meta | {"step": args.steps, "weights": "student"})
        ema_path = save_ema(eval_ema, out, "final_ema", norm_stats, meta | {"step": args.steps},
                            template=student)
        log.info("saved %s and %s", path, ema_path)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
