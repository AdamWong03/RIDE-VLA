"""Where the serving forward spends its time, and whether compiling the prefix helps.

The evaluation forward is one prefix pass (vision tower + paligemma over ~300 tokens, cached) and
then ``num_steps`` Euler steps over 32 action tokens. docs section 7.1.1 records that a query with
``B`` rows costs ``330 + 36B`` ms, that the ten Euler steps are about 20% of it, and that compiling
``denoise_step`` -- the 20% -- bought nothing. This script splits the other 80% into its parts and
measures each with and without ``torch.compile``, so the next optimisation is aimed at the piece
that actually costs.

Run on one card::

    python -m tools.bench_prefix --ckpt /nfs/.../pi05_libero_jax2pt --rows 8
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
from transformers.models.gemma.modeling_gemma import DynamicCache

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


def timed(call, repeat: int = 5) -> float:
    """Seconds per call, best of ``repeat`` after one warm-up."""
    call()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        call()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="/nfs/ofs-llm-ssd/models/openpi/pi05_libero_jax2pt")
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compile-mode", default="default",
                        help="max-autotune needs room for its autotuning buffers")
    args = parser.parse_args()

    model = build_model(model_config(action_horizon=10), args.ckpt, args.device).eval()
    obs = observation(args.rows, args.device)
    rows = args.rows

    def prefix_eager():
        images, img_masks, lang_tokens, lang_masks, _ = preprocess(model, obs)
        embs, pad, att = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        masks = model._prepare_attention_masks_4d(make_att_2d_masks(pad, att)).to(embs.dtype)
        position_ids = torch.cumsum(pad, dim=1) - 1
        _, cache = model.paligemma_with_expert.forward(
            attention_mask=masks, position_ids=position_ids, past_key_values=None,
            inputs_embeds=[embs, None], use_cache=True)
        return pad, cache

    def embed_only():
        images, img_masks, lang_tokens, lang_masks, _ = preprocess(model, obs)
        return model.embed_prefix(images, img_masks, lang_tokens, lang_masks)

    pad, cache = prefix_eager()

    def steps_fn(noise: torch.Tensor) -> torch.Tensor:
        """The Euler loop as a pure function of the noise, so it can be compiled as one graph."""
        x = noise
        for index in range(args.steps):
            x = x - denoise_step(model, pad, cache, x, time_ * (1.0 - index / args.steps))
        return x

    noise = torch.randn((rows, model.config.action_horizon, model.config.action_dim),
                        dtype=torch.float32, device=args.device)

    time_ = torch.ones(rows, dtype=torch.float32, device=args.device)

    def prefix_and_steps():
        prefix_eager()
        steps_fn(noise)

    print(f"rows {rows} | horizon {model.config.action_horizon} | steps {args.steps}")
    results = {
        "preprocess + embed_prefix": timed(embed_only),
        "prefix (cached LLM pass included)": timed(prefix_eager),
        f"{args.steps} euler steps": timed(lambda: steps_fn(noise)),
        "one full query": timed(prefix_and_steps),
    }
    # The first compiled attempt attends to nothing: dynamo traces into the DynamicCache object and
    # captures its contents, so a graph compiled after the prefix pass still sees an empty cache.
    # Handing the KV tensors in as arguments is the way to make the graph read them.
    kv = tuple(cache.key_cache) + tuple(cache.value_cache)
    depth = len(cache.key_cache)

    def cache_from(kv_tensors: tuple) -> DynamicCache:
        rebuilt = DynamicCache()
        rebuilt.key_cache = list(kv_tensors[:depth])
        rebuilt.value_cache = list(kv_tensors[depth:])
        return rebuilt

    def steps_kv(noise: torch.Tensor, *kv_tensors) -> torch.Tensor:
        past = cache_from(kv_tensors)
        x = noise
        for index in range(args.steps):
            x = x - denoise_step(model, pad, past, x, time_ * (1.0 - index / args.steps))
        return x

    eager_steps = steps_kv(noise, *kv).clone()
    repeat = steps_fn(noise).clone()
    print(f"  eager vs eager:            max|diff| = {float((repeat - eager_steps).abs().max()):.2e}")
    for mode in (args.compile_mode, "reduce-overhead"):
        tag = f"{args.steps} steps compiled ({mode})"
        try:
            compiled = torch.compile(steps_fn, mode=mode)
            results[tag] = timed(lambda fn=compiled: fn(noise))
            delta = float((compiled(noise) - eager_steps).abs().max())
            print(f"  {tag}: max|compiled - eager| = {delta:.2e}")
        except Exception as error:
            print(f"  {tag} unavailable: {type(error).__name__}: {str(error)[:100]}")
    for mode in (args.compile_mode, "reduce-overhead"):
        tag = f"{args.steps} steps compiled with kv args ({mode})"
        try:
            compiled_kv = torch.compile(steps_kv, mode=mode)
            results[tag] = timed(lambda fn=compiled_kv: fn(noise, *kv))
            delta = float((compiled_kv(noise, *kv) - eager_steps).abs().max())
            print(f"  {tag}: max|compiled - eager| = {delta:.2e}")
        except Exception as error:
            print(f"  {tag} unavailable: {type(error).__name__}: {str(error)[:100]}")
    try:
        compiled_prefix = torch.compile(prefix_eager, mode=args.compile_mode)
        results[f"prefix compiled ({args.compile_mode})"] = timed(compiled_prefix)
        # a prefix is only usable if the cache it produces is the same cache: compare every layer
        pad_compiled, cache_compiled = compiled_prefix()
        same_masks = bool(torch.equal(pad_compiled, pad))
        worst = max(float((a - b).abs().max())
                    for a, b in zip(cache.key_cache + cache.value_cache,
                                    cache_compiled.key_cache + cache_compiled.value_cache,
                                    strict=True))
        print(f"  compiled prefix: masks equal {same_masks}, worst |dKV| {worst:.2e}")
    except Exception as error:
        print(f"  compiled prefix unavailable: {type(error).__name__}: {str(error)[:100]}")
    for name, seconds in results.items():
        print(f"  {name:42s} {seconds * 1000:7.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
