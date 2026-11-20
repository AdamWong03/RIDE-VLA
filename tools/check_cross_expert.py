"""Cross-expert numerical check on the real pi0.5, and what one AEFD step costs.

The unit test (``tests/test_cross_expert.py``) pins the layer loop against openpi on the dummy
config. This runs the same three checks on the 3.6b checkpoint, at the batch size the run uses,
because the claims that matter there are the ones a small config cannot show:

1. the kept-prefix pass computes the same velocity as openpi's forward;
2. the teacher's action expert, reading a prefix through the key/value cache, reproduces its own
   joint decode -- ``D_T(z_T)`` in the loss is the same number on both paths;
3. a *different* observation's prefix moves that decode, which is the whole distillation signal.

Plus the timings the training budget is written against (docs §4.1): the student's joint pass, the
teacher's prefix pass, and the cross decode, forward and backward.

    PYTHONPATH=.:third_party/openpi/src third_party/openpi/.venv/bin/python tools/check_cross_expert.py \
        --checkpoint "$BASE_CKPT" --batch 4
"""
from __future__ import annotations

import argparse
import json
import types

import numpy as np
import torch
from openpi.models import model as _model
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

from ecsd.flow import cross_velocity, denoise_step, flow_pass, prefix_cache, preprocess, velocity
from ecsd.model import build_model, model_config


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=None, help="PyTorch checkpoint directory or model.safetensors")
    p.add_argument("--batch", type=int, default=4, help="rows per card, as --batch/--gpus in the trainer")
    p.add_argument("--action-horizon", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default=None, help="write the report here as JSON")
    p.add_argument("--minutes-per-step", action="store_true", help="also time a whole step's passes")
    return p.parse_args(argv)


def norm_stats(action_dim: int = 32) -> dict:
    """A stand-in for ``norm_stats.json``: the check feeds random states, so the block only has to
    have the right shape. The loader's own file goes through the identical path in the trainer."""
    ones = np.ones(action_dim, dtype=np.float32)
    return {"state": types.SimpleNamespace(q01=-ones, q99=ones)}


def observation(rows: int, device, seed: int) -> _model.Observation:
    """A §6-shaped observation: two camera slots filled, the third masked out, one prompt."""
    generator = torch.Generator(device=device).manual_seed(seed)
    pixels = torch.rand(rows, 2, 3, 224, 224, generator=generator, dtype=torch.float32, device=device)
    pixels = pixels.mul(2.0).sub(1.0)
    images = {"base_0_rgb": pixels[:, 0], "left_wrist_0_rgb": pixels[:, 1]}
    images["right_wrist_0_rgb"] = torch.zeros_like(images["base_0_rgb"])
    masks = {key: torch.ones(rows, dtype=torch.bool, device=device) for key in images}
    masks["right_wrist_0_rgb"] = torch.zeros(rows, dtype=torch.bool, device=device)
    tokens = torch.full((rows, 16), 2, dtype=torch.long, device=device)
    token_mask = torch.ones(rows, 16, dtype=torch.bool, device=device)
    state = torch.randn(rows, 32, generator=generator, device=device)
    return _model.Observation.from_dict({"image": images, "image_mask": masks, "state": state,
                                         "tokenized_prompt": tokens, "tokenized_prompt_mask": token_mask})


def openpi_prefix_cache(model, observation):
    """openpi's own key/value cache for a prefix, the way ``sample_actions`` builds it."""
    images, img_masks, lang_tokens, lang_masks, _ = preprocess(model, observation, trim_masked=False)
    prefix, pad, att = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    masks = model._prepare_attention_masks_4d(make_att_2d_masks(pad, att))
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
    _, cache = model.paligemma_with_expert.forward(
        attention_mask=masks, position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None,
        inputs_embeds=[prefix, None], use_cache=True)
    return cache


def timed(label: str, func, repeats: int = 3) -> tuple[float, object]:
    """Median wall time of ``func`` with the card synchronised around it."""
    times = []
    result = None
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = func()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1000.0)
    return float(np.median(times)), result


def main(argv=None) -> int:
    args = parse_args(argv)
    checkpoint = args.checkpoint
    if checkpoint is None:
        raise SystemExit("--checkpoint is required (or set BASE_CKPT)")
    device = torch.device(args.device)
    config = model_config(action_horizon=args.action_horizon)
    teacher = build_model(config, checkpoint, device)
    teacher.requires_grad_(False)  # the EMA teacher's own setting: no gradient ever reaches it
    student = build_model(config, checkpoint, device)
    rows = args.batch

    generator = torch.Generator(device=device).manual_seed(0)
    shape = (rows, config.action_horizon, config.action_dim)
    x_t = torch.randn(shape, generator=generator, dtype=torch.float32, device=device)
    time = torch.rand(rows, generator=generator, dtype=torch.float32, device=device)
    clean = observation(rows, device, seed=1)
    perturbed = observation(rows, device, seed=2)
    report = {"checkpoint": str(checkpoint), "batch": rows, "device": str(device)}

    with torch.no_grad():
        reference = velocity(teacher, clean, x_t, time)
        kept, states, prefix_pad = flow_pass(student, perturbed, x_t, time, keep_prefix=True)
        own, own_states, own_pad = flow_pass(teacher, clean, x_t, time, keep_prefix=True)
        cache = prefix_cache(teacher, own_states, own_pad)
        cache_own = denoise_step(teacher, own_pad, cache, x_t, time)
        openpi_cache = denoise_step(teacher, own_pad, openpi_prefix_cache(teacher, clean), x_t, time)
        cross_own = cross_velocity(teacher, own_states, own_pad, x_t, time)
        # trimming the masked third camera slot removes 256 of the 784 prefix tokens. It is exact on
        # paper (that slot's keys are masked out of every attention) -- this says whether it is exact
        # in bf16 on the real checkpoint, because that is the only version that matters here.
        trimmed = velocity(student, clean, x_t, time, trim_masked=True)
        cross_other = cross_velocity(teacher, states, prefix_pad, x_t, time)

    scale = float(reference.abs().mean())
    report |= {
        "velocity_scale": scale,
        "prefix_states": len(own_states),
        "prefix_tokens": int(own_pad.shape[1]),
        "loop_vs_openpi_max_abs": float((own - reference).abs().max()),
        "loop_vs_openpi_bitwise": bool(torch.equal(own, reference)),
        "cache_vs_openpi_cache_bitwise": bool(torch.equal(cache_own, openpi_cache)),
        "cache_vs_openpi_cache_max_abs": float((cache_own - openpi_cache).abs().max()),
        "joint_vs_cache_max_abs": float((cross_own - reference).abs().max()),
        "cross_own_equals_cache": bool(torch.equal(cross_own, cache_own)),
        "cross_other_max_abs": float((cross_other - reference).abs().max()),
        "cross_other_relative": float((cross_other - reference).abs().mean() / scale),
        "cross_other_finite": bool(torch.isfinite(cross_other).all()),
        "clean_vs_perturbed_student_max_abs": float((kept - own).abs().max()),
        "trim_max_abs": float((trimmed - own).abs().max()),
        "trim_bitwise": bool(torch.equal(trimmed, own)),
    }

    # the gradient has to arrive at the student's prefix and nowhere near the teacher's parameters
    states = [state.detach().requires_grad_(True) for state in states]
    teacher.zero_grad(set_to_none=True)
    student.zero_grad(set_to_none=True)
    cross = cross_velocity(teacher, states, prefix_pad, x_t, time)
    (cross - reference.detach()).pow(2).mean().backward()
    report |= {
        "prefix_states_with_gradient": int(sum(bool(state.grad is not None and state.grad.abs().sum() > 0)
                                               for state in states)),
        "prefix_gradient_norm": float(torch.sqrt(sum(state.grad.float().pow(2).sum() for state in states
                                                     if state.grad is not None))),
        "teacher_parameter_gradients": int(sum(parameter.grad is not None for parameter in teacher.parameters())),
    }
    teacher.zero_grad(set_to_none=True)
    student.zero_grad(set_to_none=True)

    print(json.dumps(report, indent=1))
    if args.minutes_per_step:
        # the trainer's own setting: one step holds the student's activations, not two passes' worth
        student.gradient_checkpointing_enable()

        def student_pass():
            out, kept_states, pad = flow_pass(student, perturbed, x_t, time, keep_prefix=True)
            cross = cross_velocity(teacher, kept_states, pad, x_t, time)
            own = velocity(teacher, clean, x_t, time)
            (out.pow(2).mean() + (cross - own.detach()).pow(2).mean()).backward()
            student.zero_grad(set_to_none=True)
            return out

        def teacher_pass():
            with torch.inference_mode():
                return velocity(teacher, clean, x_t, time)

        student_s, _ = timed("student", student_pass)
        teacher_s, _ = timed("teacher", teacher_pass)
        report |= {"student_fwd_bwd_s": student_s, "teacher_fwd_s": teacher_s,
                   "passes_s": student_s + teacher_s}

        torch.cuda.synchronize()
        report["peak_memory_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
        print(json.dumps({key: report[key] for key in ("student_fwd_bwd_s", "teacher_fwd_s", "passes_s",
                                                       "peak_memory_gb")}, indent=1))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
