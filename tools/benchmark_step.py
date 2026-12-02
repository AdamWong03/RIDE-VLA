"""What one step costs on the hardware the run targets, with the trainer's own objects.

It builds exactly what the trainer builds -- student, frozen reference, evaluation EMA with its
float32 shadow, ``VelocityNet``, DDP, ``torch.compile``, fused AdamW -- and runs N steps over
fabricated §6 batches, so the number does not depend on a dataset existing yet. Three questions it
answers:

* s/step, and where it goes (student pass, reference pass, backward, optimiser, EMA, all-reduce);
* peak memory, which is what decides whether ``--batch 8`` fits next to three copies of the weights;
* **what the distillation costs**: the same loop with the AEFD term removed is one flag away, so the
  reference pass and the second decode are measured rather than argued.

    torchrun --nproc_per_node 8 tools/benchmark_step.py --checkpoint "$CKPT" --batch 8 --steps 20

Runs on 1 rank as an ordinary process. Every number printed is measured on this node; the only
thing inferred is "what 10k steps would take", and it says so.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from ecsd.model import CAMERA_SLOTS, CLEAN, PERTURBED, Inputs, VelocityNet, build_model, model_config
from ecsd.train import (
    EMA,
    EmaTeacher,
    aefd_row_loss,
    clip_grad_norm_fp32,
    ddp,
    demo_row_loss,
    flow_terms,
    is_expert_param,
    setup_distributed,
    step_terms,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--batch", type=int, default=8, help="rows per rank (global = batch x world)")
    p.add_argument("--steps", type=int, default=20, help="measured steps, after 3 warmup steps")
    p.add_argument("--arm", choices=["aefd", "fm"], default="aefd",
                   help="fm: the same loop with the distillation term dropped, for its cost share")
    p.add_argument("--aefd-weight", type=float, default=0.35, help="the 50%% VLM share of docs §4.1")
    p.add_argument("--clean-fm-prob", type=float, default=0.3)
    p.add_argument("--online-aug-prob", type=float, default=0.6)
    p.add_argument("--freeze-expert", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--action-horizon", type=int, default=10)
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--no-reference-compile", action="store_true",
                   help="leave the frozen reference eager: measures what compiling it is worth")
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
        "prompt_perturbed": ["lift the black bowl"] * rows,
    }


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
    if args.grad_checkpoint:
        student.gradient_checkpointing_enable()
    if args.freeze_expert:
        for name, parameter in student.named_parameters():
            if is_expert_param(name):
                parameter.requires_grad_(False)
    compute_aefd = args.arm == "aefd"
    reference_net = None
    if compute_aefd:
        reference_net = VelocityNet(build_model(config, args.checkpoint, device),
                                    image_keys=CAMERA_SLOTS).requires_grad_(False).eval()
    ema = (EmaTeacher(student, only=None if not args.freeze_expert else lambda name: not is_expert_param(name),
                      shadow_only=True)
           if rank == 0 and not args.skip_ema_shadow else None)
    net = VelocityNet(student, image_keys=CAMERA_SLOTS)
    if world > 1:
        net = ddp(net, True, {"device_ids": [device.index] if device.type == "cuda" else None,
                              "gradient_as_bucket_view": True, "bucket_cap_mb": 100})
    if args.compile:
        net = torch.compile(net, mode="default", dynamic=False)
        if reference_net is not None and not args.no_reference_compile:
            reference_net = torch.compile(reference_net, mode="default", dynamic=False)
    optim = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=1e-5,
                              betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10, fused=True)
    net.train()
    next_batch = batch_source(args.batch, args.action_horizon, rank)

    def one_step() -> dict:
        terms = step_terms(net, reference_net, student, inputs, next_batch(), device, compute_aefd=compute_aefd,
                           clean_fm_prob=args.clean_fm_prob, online_aug_prob=args.online_aug_prob)
        loss = terms.demo_row.mean() + args.aefd_weight * terms.aefd_row.mean()
        loss.backward()
        measured = {"loss": float(loss), "grad_norm": clip_grad_norm_fp32(student.parameters(), max_norm=1.0),
                    "expert_grads": sum(parameter.grad is not None
                                        for name, parameter in student.named_parameters() if is_expert_param(name))}
        optim.step()
        optim.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update(student, EMA)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return measured

    for _ in range(3):  # warmup: dynamo guards, cuBLAS autotune, allocator
        one_step()

    # where the time goes, measured once with syncs around each phase
    batch = next_batch()
    actions = inputs.actions(batch, device)
    noise = student.sample_noise(actions.shape, device)
    time_t = student.sample_time(actions.shape[0], device)
    x_t, u_t = flow_terms(actions, noise, time_t)
    student_view = inputs.observation(batch, image_key=PERTURBED, device=device)
    clean_view = inputs.observation(batch, image_key=CLEAN, device=device)
    breakdown, cold = {}, {}

    def student_pass():
        return net(student_view, x_t, time_t)

    cold["student_first_s"] = timed(student_pass)[0]  # first call compiles: charge it here, not to the phase
    breakdown["student_fwd_s"], velocity = timed(student_pass)

    reference = None
    if reference_net is not None:
        def reference_pass():
            with torch.inference_mode():
                return reference_net(clean_view, x_t, time_t)

        cold["reference_first_s"] = timed(reference_pass)[0]
        breakdown["reference_fwd_s"], reference = timed(reference_pass)

    def backward():
        loss = demo_row_loss(velocity, u_t).mean()
        if reference is not None:
            loss = loss + args.aefd_weight * aefd_row_loss(velocity, reference).mean()
        loss.backward()

    breakdown["backward_s"], _ = timed(backward)
    breakdown["clip_s"], _ = timed(lambda: clip_grad_norm_fp32(student.parameters(), max_norm=1.0))
    breakdown["optim_s"], _ = timed(lambda: (optim.step(), optim.zero_grad(set_to_none=True)))
    if ema is not None:
        breakdown["ema_s"], _ = timed(lambda: ema.update(student, EMA))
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
        "freeze_expert": args.freeze_expert,
        "grad_checkpoint": args.grad_checkpoint,
        "compile": args.compile,
        "reference_compile": args.compile and not args.no_reference_compile,
        "ema_shadow": ema is not None and bool(ema.shadow),
        "s_per_step_mean": float(step_times.mean()),
        "s_per_step_median": float(np.median(step_times)),
        "s_per_step_std": float(step_times.std()),
        "steps": int(step_times.size),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 1)
        if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
        "breakdown": {key: round(value, 4) for key, value in breakdown.items() if isinstance(value, float)},
        "first_call_s": {key: round(value, 4) for key, value in cold.items()},
        "hours_for_10k_this_node": round(float(step_times.mean()) * 10_000 / 3600, 2),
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
