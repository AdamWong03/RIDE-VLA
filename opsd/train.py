"""One trainer for Stage 0 (few-shot SFT) and every Stage 1 arm. Method: docs/OPSD.md.

    torchrun --nproc_per_node 8 -m opsd.train --objective opsd --init RUN/round0/final \
        --norm-stats RUN/assets --demo-selection RUN/demo_episodes.json \
        --rollouts RUN/round1/rollouts --library RUN/demos --out RUN/round1/opsd

Objectives (every one keeps FM on the few-shot demonstrations as its anchor):

==================  ======================================================================
``sft``             demonstrations only (Stage 0; also the "more SFT steps" control)
``rft``             + FM on the student's successful rollouts (rejection-sampling FT)
``opsd``            + distillation toward the reference-conditioned teacher on the states
                    and flow states the student visited          <- the method
``opsd_wrongref``   as ``opsd``, reference from a different task (is it the reference?)
``opsd_noref``      as ``opsd``, teacher without a reference (is it privileged information,
                    or just distilling toward a snapshot?)
==================  ======================================================================

One forward per step: every row of the batch is an (observation, x_t, t, target) quadruple,
so FM rows and distillation rows share a forward, a loss scale and a backward. FM rows
draw x_t from (noise, target chunk) exactly as openpi does; distillation rows use the
recorded x_t and the teacher's velocity there.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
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

from opsd.data import DISTILL, DemoDataset, DistillDataset, SuccessDataset, load_demo_selection
from opsd.flow import VelocityNet, set_mask_trimming, velocity
from opsd.inputs import (ACTION_DIM_REAL, ASSET_ID, build_model, collate, load_norm_stats, model_config,
                         norm_stats_digest,
                         save_norm_stats, select, to_observation, with_reference_mask)
from opsd.reference import ReferenceLibrary
from opsd.store import load_episodes

OBJECTIVES = ("sft", "rft", "opsd", "opsd_wrongref", "opsd_noref")
REF_MODE = {"opsd": "matched", "opsd_wrongref": "wrong_task", "opsd_noref": "none"}
log = logging.getLogger("opsd.train")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--objective", choices=OBJECTIVES, required=True)
    p.add_argument("--init", required=True, help="directory with model.safetensors (pi05_base for Stage 0)")
    p.add_argument("--norm-stats", required=True, help="norm_stats.json or its directory (from prepare_demos)")
    p.add_argument("--demo-repo", default="physical-intelligence/libero")
    p.add_argument("--demo-selection", required=True, help="demo_episodes.json from prepare_demos")
    p.add_argument("--rollouts", nargs="*", default=[], help="rollout store(s) of the current round")
    p.add_argument("--library", nargs="*", default=[],
                   help="extra successful trajectories for references (the demo store); the rollouts' own "
                        "successes are always included")
    p.add_argument("--out", required=True)
    # data mix (fractions of the global batch)
    p.add_argument("--batch", type=int, default=64, help="global batch")
    p.add_argument("--demo-frac", type=float, default=0.5)
    p.add_argument("--distill-frac", type=float, default=0.25, help="opsd* only; the rest of the batch is successes")
    p.add_argument("--distill-on", choices=("all", "failed"), default="all")
    p.add_argument("--lambda-distill", type=float, default=1.0)
    p.add_argument("--teacher", choices=("snapshot", "current"), default="snapshot",
                   help="snapshot: frozen copy of --init (the policy that collected the rollouts); "
                        "current: the weights being trained, detached")
    p.add_argument("--path-steps", type=int, nargs="*", default=None, help="flow steps to distill at (default all)")
    # reference channel
    p.add_argument("--ref-offsets", type=int, nargs="+", default=[10, 15, 20, 25, 30],
                   help="hindsight offsets (env steps) for the reference channel on FM rows")
    p.add_argument("--ref-offset", type=int, default=20, help="offset for the teacher's reference on distill rows")
    p.add_argument("--ref-dropout", type=float, default=0.5, help="P(reference off) on FM rows")
    # optimisation (openpi pi05_libero: AdamW b2 0.95, wd 1e-10, clip 1.0, peak 5e-5)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=5e-5, help="cosine floor; openpi's pi05_libero keeps it at peak")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--save-every", type=int, default=0, help="0: only the final checkpoint")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--action-horizon", type=int, default=10)
    p.add_argument("--grad-checkpoint", choices=("auto", "on", "off"), default="auto",
                   help="activation checkpointing: ~30%% slower, much less memory. auto starts off and"
                        " switches on if the first step runs out of memory")
    p.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_const", const="off",
                   help=argparse.SUPPRESS)
    p.add_argument("--ddp-static-graph", action=argparse.BooleanOptionalAction, default=True,
                   help="DDP static graph: skip the per-step unused-parameter scan. Falls back to"
                        " find_unused_parameters=True if the graph is rejected")
    p.add_argument("--ddp-bucket-view", action=argparse.BooleanOptionalAction, default=True,
                   help="let DDP hand out gradient views into one flat bucket (default). Turn it "
                        "off when torch.compile recompiles every step under DDP: the views change "
                        "storage each iteration and invalidate dynamo's guards")
    p.add_argument("--ddp-bucket-mb", type=int, default=100,
                   help="gradient all-reduce bucket size; larger buckets mean fewer collectives (25 is DDP's "
                        "default, 100-200 suits a 3.6B model on NVLink)")
    p.add_argument("--precision", choices=("amp", "bf16", "fp32"), default="amp",
                   help="amp: float32 master weights and optimiser state with bfloat16 autocast "
                        "matmuls -- the optimiser behaves like float32 at bf16 speed (58 GB of state, "
                        "so an 80 GB card); bf16: bf16 weights, gradients and AdamW state (36 GB, fits "
                        "48 GB cards, coarser second moment); fp32: everything float32, ~1.5-2x slower")
    p.add_argument("--attn", choices=("eager", "sdpa"), default="sdpa",
                   help="HF attention kernel; sdpa is the fused implementation of the same attention")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                   help="torch.compile the student with inductor: 1.28x on one A6000 at batch 4 for a few "
                        "minutes of compiler time, and every step has the same shapes so it compiles once")
    p.add_argument("--compile-mode", default="default",
                   help="inductor mode; on this model 'max-autotune' spends tens of minutes benchmarking "
                        "kernels before the first step, 'default' compiles in a minute or two")
    p.add_argument("--fused-optim", action=argparse.BooleanOptionalAction, default=True,
                   help="fused AdamW: one kernel per parameter, identical updates. Falls back to the"
                        " default implementation when the parameter dtypes are unsupported")
    p.add_argument("--paligemma-variant", default="gemma_2b", help="'dummy' for smoke tests")
    p.add_argument("--action-expert-variant", default="gemma_300m")
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- setup

def setup_distributed():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank() if dist.is_initialized() else 0
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return world, rank, device


def infinite_loader(dataset, batch: int, *, workers: int, seed: int):
    if batch <= 0:
        return None
    generator = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=2**62, generator=generator)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch, sampler=sampler, num_workers=workers,
                                         collate_fn=collate, pin_memory=True, drop_last=True,
                                         persistent_workers=workers > 0)
    return iter(loader)


def batch_shares(args, local_batch: int, *, have_success: bool) -> dict[str, int]:
    if args.objective == "sft":
        return {"demo": local_batch, "success": 0, "distill": 0}
    distill = int(round(local_batch * args.distill_frac)) if args.objective.startswith("opsd") else 0
    demo = int(round(local_batch * args.demo_frac))
    success = local_batch - demo - distill
    if not have_success:
        demo, success = demo + success, 0
    if min(demo, success, distill) < 0:
        raise ValueError("batch fractions exceed 1")
    return {"demo": demo, "success": success, "distill": distill}


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / (args.warmup + 1)
    progress = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def _state_dict_for_saving(model: PI0Pytorch) -> dict[str, torch.Tensor]:
    """Every tensor, with tied pairs un-shared.

    ``safetensors.save_model`` drops one tensor of every shared pair -- pi0.5's paligemma ties
    ``lm_head`` to ``embed_tokens`` -- and the resulting file misses a key that a strict loader
    then rejects (ours did: "does not define ...embed_tokens.weight"). Cloning the duplicates
    costs one copy of the small tied tensor.
    """
    seen, out = set(), {}
    for name, tensor in model.state_dict().items():
        shared = tensor.data_ptr() in seen
        seen.add(tensor.data_ptr())
        out[name] = (tensor.detach().cpu().clone() if shared else tensor.detach().cpu()).contiguous()
    return out


def save(model: PI0Pytorch, out: Path, name: str, norm_stats, meta: dict) -> Path:
    """An openpi PyTorch checkpoint: the official ``serve_policy.py`` and ``opsd.serve`` both load it."""
    final, tmp = out / name, out / f".tmp_{name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    safetensors.torch.save_file(_state_dict_for_saving(model), str(tmp / "model.safetensors"),
                               metadata={"format": "pt"})
    save_norm_stats(tmp / "assets" / ASSET_ID, norm_stats)
    (tmp / "opsd.json").write_text(json.dumps(meta, indent=1, default=str))
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return final


# ----------------------------------------------------------------------------- step

def autocast(args):
    """bfloat16 matmuls over float32 master weights (``--precision amp``); a no-op otherwise."""
    if args.precision == "amp":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def train_step(net, teacher_model, batch, device, args, *, teacher_reference: bool):
    """Loss and metrics for one batch. ``net`` is (DDP-wrapped) ``VelocityNet``."""
    model = net.module.model if hasattr(net, "module") else net.model
    observation = to_observation(batch, device)
    kind = batch["kind"].to(device)
    actions = batch["actions"].to(device).float()
    is_distill = kind == DISTILL
    rows = kind.shape[0]

    noise = torch.randn_like(actions)
    t_fm = model.sample_time(rows, device)
    x_fm = t_fm[:, None, None] * noise + (1 - t_fm[:, None, None]) * actions
    x_t = torch.where(is_distill[:, None, None], batch["x_t"].to(device).float(), x_fm)
    t = torch.where(is_distill, batch["t"].to(device).float(), t_fm)
    target = noise - actions

    if is_distill.any():
        index = is_distill.nonzero(as_tuple=True)[0]
        teacher_obs = with_reference_mask(select(observation, index),
                                          torch.full((len(index),), teacher_reference, device=device))
        # the teacher is a frozen copy: eval mode is set once at construction, and inference_mode
        # drops the autograd bookkeeping no_grad still keeps
        with torch.inference_mode(), autocast(args):
            v_teacher = velocity(teacher_model, teacher_obs, x_t[index], t[index], train=False)
        target = target.index_copy(0, index, v_teacher.float())

    with autocast(args):
        v = net(observation, x_t, t)
    err = (v.float() - target.detach()) ** 2
    fm_rows = err.mean(dim=(1, 2))
    distill_rows = err[..., :ACTION_DIM_REAL].mean(dim=(1, 2))
    row_loss = torch.where(is_distill, args.lambda_distill * distill_rows, fm_rows)
    loss = row_loss.mean()

    metrics = {"loss": loss.detach()}
    for name, mask in (("fm", ~is_distill), ("distill", is_distill)):
        if mask.any():
            metrics[name] = (distill_rows if name == "distill" else fm_rows)[mask].mean().detach()
    ref_mask = observation.image_masks["right_wrist_0_rgb"]
    metrics["ref_on_frac_fm"] = ref_mask[~is_distill].float().mean().detach() if (~is_distill).any() else None
    return loss, {k: v for k, v in metrics.items() if v is not None}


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
        (out / "args.json").write_text(json.dumps(vars(args), indent=1))

    cfg = model_config(args.action_horizon, paligemma_variant=args.paligemma_variant,
                       action_expert_variant=args.action_expert_variant)
    norm_stats = load_norm_stats(args.norm_stats)
    digest = norm_stats_digest(norm_stats)

    # ---- data
    demos = DemoDataset(args.demo_repo, load_demo_selection(args.demo_selection), cfg, norm_stats,
                        ref_offsets=args.ref_offsets, ref_dropout=args.ref_dropout)
    rollouts = load_episodes(args.rollouts) if args.rollouts else []
    if args.objective != "sft" and not rollouts:
        raise SystemExit(f"--objective {args.objective} needs --rollouts")
    success = SuccessDataset(rollouts, cfg, norm_stats, ref_offsets=args.ref_offsets,
                             ref_dropout=args.ref_dropout) if rollouts else None
    distill = None
    if args.objective.startswith("opsd"):
        library = ReferenceLibrary(load_episodes(args.library) + rollouts)
        distill = DistillDataset(rollouts, cfg, norm_stats, library, ref_offset=args.ref_offset,
                                 ref_mode=REF_MODE[args.objective], distill_on=args.distill_on,
                                 path_steps=args.path_steps, seed=args.seed)
        if len(distill) == 0:
            raise SystemExit("no distillation rows: no recorded flow paths, or no reference for any state")
    if args.batch % world:
        raise SystemExit(f"--batch {args.batch} is not divisible by world size {world}")
    shares = batch_shares(args, args.batch // world, have_success=bool(success and len(success)))
    summary = {"demo_frames": len(demos), "rollout_episodes": len(rollouts),
               "rollout_successes": sum(e.success for e in rollouts),
               "success_rows": len(success) if success else 0, "distill": distill.summary() if distill else None,
               "shares_per_rank": shares, "world": world, "norm_digest": digest}
    if is_main:
        log.info("data: %s", json.dumps(summary))
        (out / "data_summary.json").write_text(json.dumps(summary, indent=1))
    iters = {
        "demo": infinite_loader(demos, shares["demo"], workers=args.workers, seed=args.seed * 1000 + rank),
        "success": infinite_loader(success, shares["success"], workers=args.workers,
                                   seed=args.seed * 1000 + 100 + rank) if success else None,
        "distill": infinite_loader(distill, shares["distill"], workers=args.workers,
                                   seed=args.seed * 1000 + 200 + rank) if distill else None,
    }
    iters = {k: v for k, v in iters.items() if v is not None}

    # ---- model
    model = build_model(cfg, args.init, device, attention=args.attn, precision=args.precision)
    # One tensor shape for the whole run. Dropping the camera slots a batch happens to mask out
    # (what serving does, and what this did during training too) changes len(images) and the type
    # of image_keys from step to step, so dynamo recompiles the 3B graph every step: measured
    # 43-93 s/step against 1.0 s/step on eight A100s. See flow.set_mask_trimming.
    set_mask_trimming(False)
    # float32 master weights and optimiser state are 58 GB before any activation, so those runs
    # need checkpointing from the first step; deciding here (instead of waiting for the OOM) also
    # keeps torch.compile from recompiling the graph later
    grad_checkpoint = args.grad_checkpoint == "on" or (
        args.grad_checkpoint == "auto" and args.precision != "bf16")
    if grad_checkpoint:
        model.gradient_checkpointing_enable()
    net = VelocityNet(model)
    ddp_kwargs = {"device_ids": [device.index] if device.type == "cuda" else None,
                  "gradient_as_bucket_view": args.ddp_bucket_view, "bucket_cap_mb": args.ddp_bucket_mb}
    static_graph = world > 1 and args.ddp_static_graph
    if world > 1:
        net = ddp(net, static_graph, ddp_kwargs)
    if args.compile:
        # compile the DDP wrapper, the order PyTorch documents: DDPOptimizer splits the graph along
        # the reducer's buckets. (Order alone does not save you from a graph that changes shape per
        # step -- that is what set_mask_trimming above fixes; with both in place a step is
        # 1.0 s on eight A100s instead of 43-93 s.)
        net = torch.compile(net, mode=args.compile_mode, dynamic=False)
    teacher_model = model
    if distill is not None and args.teacher == "snapshot":
        teacher_model = build_model(cfg, args.init, device, attention=args.attn,
                                    precision=args.precision)
        teacher_model.requires_grad_(False)
        teacher_model.eval()
    teacher_reference = args.objective != "opsd_noref"

    optim = adamw(model, args, fused=args.fused_optim and device.type == "cuda")
    meta = {"objective": args.objective, "init": args.init, "norm_digest": digest, "args": vars(args),
            "data": summary}

    # ---- loop
    net.train()
    history, started = [], time.time()
    # line buffered: the file is how a run is watched from outside (the job log is dominated by
    # NCCL and paginated), and a block-buffered 8 KB buffer hides hundreds of steps
    metrics_file = (out / "metrics.jsonl").open("a", buffering=1) if is_main else None

    def step_once(net_, batch):
        loss_, metrics_ = train_step(net_, teacher_model, batch, device, args, teacher_reference=teacher_reference)
        loss_.backward()
        return loss_, metrics_

    for step in range(args.steps):
        t_data = time.time()
        parts = [next(it) for it in iters.values()]
        batch = parts[0] if len(parts) == 1 else _concat(parts)
        data_s = time.time() - t_data
        for group in optim.param_groups:
            group["lr"] = lr_at(step, args)
        t_compute = time.time()
        try:
            loss, metrics = step_once(net, batch)
        except torch.cuda.OutOfMemoryError as exc:
            # Fail with the knobs rather than healing silently: changing the graph (or the batch) in
            # the middle of a run makes its timings, checkpoints and comparisons inconsistent.
            raise RuntimeError(
                f"out of memory at step {step}: batch {args.batch} ({args.batch // world} rows per "
                f"rank), precision {args.precision!r}, gradient checkpointing "
                f"{'on' if grad_checkpoint else 'off'}. This configuration does not fit the card. "
                f"Options: --grad-checkpoint on (auto enables it for amp/fp32, whose optimiser state "
                f"is 58 GB), --precision bf16 (36 GB of state), or sharding the optimiser state "
                f"across ranks (ZeRO/FSDP).") from exc
        # the optimiser and the gradient clip force a full synchronisation, so they belong inside
        # the measured region; without the sync the timer would only measure kernel launches
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip)
        optim.step()
        optim.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        compute_s = time.time() - t_compute
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")

        if is_main:
            history.append({k: float(v) for k, v in metrics.items()}
                           | {"grad_norm": float(grad_norm), "data_s": data_s, "compute_s": compute_s,
                              "wall_s": data_s + compute_s})
            if (step + 1) % args.log_every == 0 or step == args.steps - 1:
                record = {k: float(np.mean([h[k] for h in history if k in h])) for k in history[-1]}
                record |= {"step": step + 1, "lr": lr_at(step, args),
                           "s_per_step": (time.time() - started) / len(history)}
                log.info(json.dumps(record))
                metrics_file.write(json.dumps(record) + "\n")
                metrics_file.flush()
                history, started = [], time.time()
            if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < args.steps:
                save(model, out, f"step_{step + 1}", norm_stats, meta | {"step": step + 1})
    if is_main:
        path = save(model, out, "final", norm_stats, meta | {"step": args.steps})
        log.info("saved %s", path)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


def _concat(parts):
    import jax

    return jax.tree.map(lambda *xs: torch.cat(xs, dim=0), *parts)


def ddp(module, static_graph: bool, kwargs):
    """DDP that searches for unused parameters once instead of on every step.

    pi0.5's two lm_heads are dead weight in this model -- the action head reads the expert's
    hidden states directly -- so the unused-parameter search matters. ``static_graph`` does it on
    the first iteration and reuses the answer, which is also why ``find_unused_parameters`` has to
    be off in that case: torch detects the unused set itself.
    """
    # every buffer here is a constant (rotary caches), so there is nothing to broadcast
    return torch.nn.parallel.DistributedDataParallel(
        module, find_unused_parameters=not static_graph, static_graph=static_graph,
        broadcast_buffers=False, **kwargs)


def adamw(model, args, *, fused: bool):
    """openpi's optimiser; ``fused`` runs the same update in one kernel per parameter."""
    kwargs = {"lr": args.lr, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 1e-10}
    if fused:
        try:
            return torch.optim.AdamW(model.parameters(), fused=True, **kwargs)
        except (TypeError, RuntimeError, ValueError) as exc:
            log.warning("fused AdamW unavailable (%s); using the default implementation", exc)
    return torch.optim.AdamW(model.parameters(), **kwargs)


if __name__ == "__main__":
    raise SystemExit(main())
