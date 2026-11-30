"""Why does torch.compile change an action chunk? Bisect one denoise step.

``tools/bench_prefix`` measured a 3.5-4.7 difference between a compiled and an eager Euler loop while
the eager loop reproduces itself exactly. The candidate causes are all stateful: the attention
implementation is switched to ``eager`` *inside* ``denoise_step`` (a side effect dynamo folds into
the graph), the prefix arrives as a ``DynamicCache`` (a Python object), and the attention mask is an
additive bf16 tensor. This pins down which of them moves the numbers, one comparison at a time.

Run on one card::

    python -m tools.check_compile --rows 2
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

from ecsd.data.pairset import PairedDataset
from ecsd.data.space import DatasetSpace
from ecsd.flow import denoise_step, preprocess
from ecsd.model import Inputs, build_model, load_norm_stats, model_config

CACHE = "/nfs/ofs-llm-ssd/user/shengrenren_i/data/libero/libero/pairs_v1"
STATS = "/nfs/ofs-llm-ssd/models/openpi/pi05_libero_jax2pt/assets/physical-intelligence/libero/norm_stats.json"


def observation(rows: int, device: str):
    space = DatasetSpace.from_statistics(STATS)
    dataset = PairedDataset(CACHE, space=space, horizon=10, seed=0)
    samples = [dataset[index] for index in range(rows)]
    batch = {"images_perturbed": np.stack([sample["images_clean"] for sample in samples]),
             "images_clean": np.stack([sample["images_clean"] for sample in samples]),
             "state": np.stack([sample["state"] for sample in samples]),
             "actions": np.stack([sample["actions"] for sample in samples]),
             "prompt": [sample["prompt"] for sample in samples]}
    inputs = Inputs(norm_stats=load_norm_stats(STATS), action_dim=32, max_token_len=200)
    return inputs.observation(batch, image_key="images_clean", device=device)


def prefix(model, obs):
    images, img_masks, lang_tokens, lang_masks, _ = preprocess(model, obs)
    embs, pad, att = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    masks = model._prepare_attention_masks_4d(make_att_2d_masks(pad, att)).to(embs.dtype)
    position_ids = torch.cumsum(pad, dim=1) - 1
    _, cache = model.paligemma_with_expert.forward(
        attention_mask=masks, position_ids=position_ids, past_key_values=None,
        inputs_embeds=[embs, None], use_cache=True)
    return pad, cache


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="/nfs/ofs-llm-ssd/models/openpi/pi05_libero_jax2pt")
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    model = build_model(model_config(action_horizon=10), args.ckpt, args.device).eval()
    obs = observation(args.rows, args.device)
    pad, cache = prefix(model, obs)
    expert = model.paligemma_with_expert.gemma_expert.model
    generator = torch.Generator(device=args.device).manual_seed(0)
    x0 = torch.randn((args.rows, model.config.action_horizon, model.config.action_dim),
                     generator=generator, device=args.device)
    time = torch.ones(args.rows, device=args.device)

    with torch.no_grad():
        expert.config._attn_implementation = "eager"
        eager = denoise_step(model, pad, cache, x0, time).clone()
        again = denoise_step(model, pad, cache, x0, time)
        print(f"eager vs eager            {float((again - eager).abs().max()):.3e}")

        expert.config._attn_implementation = "sdpa"
        sdpa = denoise_step(model, pad, cache, x0, time).clone()
        print(f"eager(eager impl) vs sdpa {float((sdpa - eager).abs().max()):.3e}   "
              f"(mean |action| {float(eager.abs().mean()):.3f})")

        expert.config._attn_implementation = "eager"
        compiled = torch.compile(denoise_step)
        print(f"compiled vs eager         {float((compiled(model, pad, cache, x0, time) - eager).abs().max()):.3e}")

        # does the in-function switch survive the graph? compile while the config says sdpa
        expert.config._attn_implementation = "sdpa"
        compiled_sdpa = torch.compile(denoise_step)
        delta = float((compiled_sdpa(model, pad, cache, x0, time) - eager).abs().max())
        print(f"compiled-from-sdpa vs ea. {delta:.3e}")

        # does one step's error compound over the ten-step Euler loop?
        def path(step_fn):
            x, out = x0.clone(), []
            for index in range(10):
                x = x - step_fn(model, pad, cache, x, time * (1.0 - 0.1 * index))
                out.append(x.clone())
            return out

        eager_path = path(denoise_step)
        compiled_path = path(torch.compile(denoise_step, mode="default"))
        print("  step-by-step |compiled - eager|:",
              " ".join(f"{float((a - b).abs().max()):.2e}"
                       for a, b in zip(compiled_path, eager_path, strict=True)))
        print(f"  final |chunk diff| {float((compiled_path[-1] - eager_path[-1]).abs().max()):.3e}"
              f"  mean |chunk| {float(eager_path[-1].abs().mean()):.3f}")

        # and with the mask in the embedding dtype vs float32
        expert.config._attn_implementation = "eager"
        for name, fn in (("no_grad eager", lambda: denoise_step(model, pad, cache, x0, time)),):
            print(f"{name:26s}{float((fn() - eager).abs().max()):.3e}")

        # full_att mask dtype check
        suffix_len = model.config.action_horizon
        prefix_len = pad.shape[1]
        prefix_pad_2d = pad[:, None, :].expand(args.rows, suffix_len, prefix_len)
        print(f"prefix mask dtype {prefix_pad_2d.dtype}, x dtype {x0.dtype}, "
              f"expert dtype {model.action_in_proj.weight.dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
