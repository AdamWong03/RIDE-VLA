"""What one step costs on the hardware the run targets, with the trainer's own objects.

It builds exactly what the trainer builds -- student, EMA teacher with its float32 shadow,
``VelocityNet``, DDP, ``torch.compile``, fused AdamW -- and runs N steps over fabricated §6 batches,
so the number does not depend on a dataset existing yet. Three questions it answers:

* s/step, and where it goes (student pass, teacher pass, backward, optimiser, EMA, all-reduce);
* peak memory, which is what decides whether ``--batch 4`` fits next to a 43.2 GB optimiser state;
* **what the distillation costs**: the same loop with the AEFD term removed is one flag away, so
  the teacher's share is measured rather than argued.

    torchrun --nproc_per_node 8 tools/benchmark_step.py --checkpoint "$CKPT" --batch 4 --steps 20

Runs on 1 rank as an ordinary process. Every number printed is measured on this node; the only
thing inferred is "what 30k steps would take", and it says so.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from ecsd.model import Inputs, PrefixNet, VelocityNet, build_model, cross_velocity, model_config
from ecsd.train import EmaTeacher, ddp, setup_distributed, step_terms


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--batch", type=int, default=4, help="rows per rank (global = batch x world)")
    p.add_argument("--steps", type=int, default=20, help="measured steps, after 3 warmup steps")
    p.add_argument("--arm", choices=["aefd", "fm"], default="aefd",
                   help="fm: the same loop with the distillation term dropped, for its cost share")
    p.add_argument("--aefd-weight", type=float, default=0.2)
    p.add_argument("--action-horizon", type=int, default=10)
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--no-teacher-compile", action="store_true",
                   help="leave the teacher's trunk eager: measures what compiling it is worth")
    p.add_argument("--skip-ema-shadow", action="store_true",
                   help="drop the float32 EMA shadow: a 48 GB card cannot hold it, an 80 GB one can")
    p.add_argument("--out", default=None, help="write the report here as JSON")
    return p.parse_args(argv)


def proxy_norm_stats(action_dim: int) -> dict:
    """Shape-correct stand-in for ``norm_stats.json``: the check feeds random states."""
    ones = np.ones(action_dim, dtype=np.float32)
    return {"state": type("Stats", (), {"q01": -ones, "q99": ones})()}


def batch_source(rows: int, horizon: int, rank: int):
    """A §6 batch dict with the shapes and dtypes the loader produces, at random content."""
    generator = np.random.default_rng(rank)
    return lambda: {
        "images_clean": generator.integers(0, 256, (rows, 2, 3, 224, 224), dtype=np.uint8),
        "images_perturbed": generator.integers(0, 256, (rows, 2, 3, 224, 224), dtype=np.uint8),
        "state": generator.standard_normal((rows, 8)).astype(np.float32),
        "actions": generator.uniform(-1.0, 1.0, (rows, horizon, 7)).astype(np.float32),
        "prompt": ["pick up the black bowl"] * rows,
    }


class FmOnly(torch.nn.Module):
    """The student's forward without the prefix stack: the FM-only control arm."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, observation, x_t, time):
        velocity, _, _ = self.net(observation, x_t, time)
        return velocity


def fm_step(net, model, inputs, batch, device):
    """``L_FM`` alone: the same student forward, no teacher, no cross decode."""
    actions = inputs.actions(batch, device)
    noise = model.sample_noise(actions.shape, device)
    time = model.sample_time(actions.shape[0], device)
    x_t, u_t = (time.reshape(-1, 1, 1) * noise + (1 - time.reshape(-1, 1, 1)) * actions), noise - actions
    velocity = net(inputs.observation(batch, image_key="images_perturbed", device=device), x_t, time)
    return (velocity - u_t).pow(2).mean(dim=(1, 2)).mean()


def timed(func):
    """Wall time of ``func`` with the card synchronised around it."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = func()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() - start, result


def main(argv=None) -> int:
    args = parse_args(argv)
    world, rank, device = setup_distributed()
    torch.manual_seed(42 + rank)
    config = model_config(action_horizon=args.action_horizon)
    inputs = Inputs(norm_stats=proxy_norm_stats(config.action_dim), action_dim=config.action_dim,
                    max_token_len=config.max_token_len)

    student = build_model(config, args.checkpoint, device)
    teacher = build_model(config, args.checkpoint, device)
    if args.grad_checkpoint:
        student.gradient_checkpointing_enable()
    ema = EmaTeacher(teacher)
    if args.skip_ema_shadow:
        ema.shadow = []
    net = VelocityNet(student)
    net = FmOnly(net) if args.arm == "fm" else net
    if world > 1:
        net = ddp(net, True, {"device_ids": [device.index] if device.type == "cuda" else None,
                              "gradient_as_bucket_view": True, "bucket_cap_mb": 100})
    teacher_net = PrefixNet(teacher)
    if args.compile:
        net = torch.compile(net, mode="default", dynamic=False)
        if not args.no_teacher_compile:
            teacher_net = torch.compile(teacher_net, mode="default", dynamic=False)
    optim = torch.optim.AdamW(student.parameters(), lr=5e-5, betas=(0.9, 0.95), eps=1e-8,
                             weight_decay=1e-10, fused=True)
    net.train()
    next_batch = batch_source(args.batch, args.action_horizon, rank)

    def one_step(measure: bool = False) -> dict:
        batch = next_batch()
        parts = {}
        if args.arm == "aefd":
            terms = step_terms(net, student, teacher, teacher_net, inputs, batch, device)
            loss = terms.demo_row.mean() + args.aefd_weight * terms.aefd_row.mean()
        else:
            loss = fm_step(net, student, inputs, batch, device)
        loss.backward()
        clip = torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        optim.step()
        optim.zero_grad(set_to_none=True)
        if ema.shadow:
            ema.update(student, 0.9995)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if measure:
            parts["loss"] = float(loss)
            parts["grad_norm"] = float(clip)
            parts["teacher_grads"] = sum(p.grad is not None for p in teacher.parameters())
        return parts

    for _ in range(3):  # warmup: dynamo guards, cuBLAS autotune, allocator
        one_step()

    # where the time goes, measured once on a cold-ish step with syncs around each phase
    batch = next_batch()
    breakdown = {}
    cold = {}
    if args.arm == "aefd":
        student_view = inputs.observation(batch, image_key="images_perturbed", device=device)
        clean_view = inputs.observation(batch, image_key="images_clean", device=device)
        actions = inputs.actions(batch, device)
        noise = student.sample_noise(actions.shape, device)
        time_t = student.sample_time(actions.shape[0], device)
        x_t, u_t = (time_t.reshape(-1, 1, 1) * noise + (1 - time_t.reshape(-1, 1, 1)) * actions), noise - actions

        def student_pass():
            return net(student_view, x_t, time_t)

        warm, _ = timed(student_pass)  # first call may compile: charge it here, not to the phase
        cold["student_first_s"] = warm
        breakdown["student_fwd_s"], (velocity, states, pad) = timed(student_pass)

        def teacher_pass():
            with torch.inference_mode():
                teacher_states, teacher_pad = teacher_net(clean_view, x_t, time_t)
                return cross_velocity(teacher, teacher_states, teacher_pad, x_t, time_t)

        cold["teacher_first_s"] = timed(teacher_pass)[0]
        breakdown["teacher_fwd_s"], reference = timed(teacher_pass)

        def cross_pass():
            return cross_velocity(teacher, states, pad, x_t, time_t)

        cold["cross_first_s"] = timed(cross_pass)[0]
        breakdown["cross_s"], cross = timed(cross_pass)

        def backward():
            demo = (velocity - u_t).pow(2).mean(dim=(1, 2))
            distilled = args.aefd_weight * (cross - reference).pow(2).mean(dim=(1, 2))
            (demo + distilled).mean().backward()

        breakdown["backward_s"], _ = timed(backward)
        breakdown["clip_s"], _ = timed(lambda: torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0))
        breakdown["optim_s"], _ = timed(lambda: (optim.step(), optim.zero_grad(set_to_none=True)))
        if ema.shadow:
            breakdown["ema_s"], _ = timed(lambda: ema.update(student, 0.9995))
        breakdown["all_reduce_note"] = "included in backward_s: DDP reduces during the backward"

    step_times, measured = [], None
    for _ in range(args.steps):
        elapsed, measured = timed(one_step)
        step_times.append(elapsed)
    step_times = np.array(step_times)

    report = {
        "host_batch_global": args.batch * world,
        "rank_batch": args.batch,
        "world": world,
        "arm": args.arm,
        "grad_checkpoint": args.grad_checkpoint,
        "compile": args.compile,
        "teacher_compile": args.compile and not args.no_teacher_compile,
        "ema_shadow": bool(ema.shadow),
        "s_per_step_mean": float(step_times.mean()),
        "s_per_step_median": float(np.median(step_times)),
        "s_per_step_std": float(step_times.std()),
        "steps": int(step_times.size),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 1)
        if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
        "breakdown": {key: round(value, 4) for key, value in breakdown.items() if isinstance(value, float)},
        "first_call_s": {key: round(value, 4) for key, value in cold.items()},
        "hours_for_30k_this_node": round(float(step_times.mean()) * 30_000 / 3600, 2),
        "last_step": measured,
    }
    if rank == 0:
        print(json.dumps(report, indent=1))
        if args.out:
            with open(args.out, "w") as handle:
                json.dump(report, handle, indent=1)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
