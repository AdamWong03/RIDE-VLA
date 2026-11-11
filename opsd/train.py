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
from opsd.flow import VelocityNet, velocity
from opsd.inputs import (ACTION_DIM_REAL, ASSET_ID, collate, load_norm_stats, model_config, norm_stats_digest,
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
    p.add_argument("--no-grad-checkpoint", action="store_true")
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


def build_model(cfg, weights: str | Path, device) -> PI0Pytorch:
    model = PI0Pytorch(cfg)
    path = Path(weights)
    path = path / "model.safetensors" if path.is_dir() else path
    missing, unexpected = safetensors.torch.load_model(model, str(path), strict=False)
    if unexpected:
        raise ValueError(f"unexpected keys in {path}: {unexpected[:5]}...")
    if missing:
        log.warning("missing keys (initialised fresh): %s", missing[:10])
    return model.to(device)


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


def save(model: PI0Pytorch, out: Path, name: str, norm_stats, meta: dict) -> Path:
    """An openpi PyTorch checkpoint: the official ``serve_policy.py`` and ``opsd.serve`` both load it."""
    final, tmp = out / name, out / f".tmp_{name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    safetensors.torch.save_model(model, str(tmp / "model.safetensors"))
    save_norm_stats(tmp / "assets" / ASSET_ID, norm_stats)
    (tmp / "opsd.json").write_text(json.dumps(meta, indent=1, default=str))
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return final


# ----------------------------------------------------------------------------- step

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
        was_training = teacher_model.training
        teacher_model.train(False)
        with torch.no_grad():
            v_teacher = velocity(teacher_model, teacher_obs, x_t[index], t[index], train=False)
        teacher_model.train(was_training)
        target = target.index_copy(0, index, v_teacher.float())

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
    model = build_model(cfg, args.init, device)
    if not args.no_grad_checkpoint:
        model.gradient_checkpointing_enable()
    net = VelocityNet(model)
    if world > 1:
        net = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device.index] if device.type == "cuda" else None,
                                                        find_unused_parameters=True, gradient_as_bucket_view=True)
    teacher_model = model
    if distill is not None and args.teacher == "snapshot":
        teacher_model = build_model(cfg, args.init, device)
        teacher_model.requires_grad_(False)
        teacher_model.eval()
    teacher_reference = args.objective != "opsd_noref"

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    meta = {"objective": args.objective, "init": args.init, "norm_digest": digest, "args": vars(args),
            "data": summary}

    # ---- loop
    net.train()
    history, started = [], time.time()
    metrics_file = (out / "metrics.jsonl").open("a") if is_main else None
    for step in range(args.steps):
        parts = [next(it) for it in iters.values()]
        batch = parts[0] if len(parts) == 1 else _concat(parts)
        for group in optim.param_groups:
            group["lr"] = lr_at(step, args)
        loss, metrics = train_step(net, teacher_model, batch, device, args, teacher_reference=teacher_reference)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip)
        optim.step()
        optim.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")

        if is_main:
            history.append({k: float(v) for k, v in metrics.items()} | {"grad_norm": float(grad_norm)})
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


if __name__ == "__main__":
    raise SystemExit(main())
