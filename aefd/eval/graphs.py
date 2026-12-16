"""Fixed-shape CUDA graphs for pi0.5 policy queries and paired evaluations."""

from __future__ import annotations

import math

import torch
from torch.utils._pytree import tree_map

from aefd.flow import decode_suffix, euler_steps, prefix_cache, preprocess, sample_with_path


def embedded(model, observation, image_keys=None):
    return model.embed_prefix(*preprocess(model, observation, image_keys=image_keys,
                                          trim_masked=image_keys is None)[:4])


def graph_prefix(model, images, masks, tokens, token_mask):
    """OpenPI embed_prefix for inference, constructing the all-zero attention mask on device."""
    tower = model.paligemma_with_expert
    vision = [tower.embed_image(image) for image in images]
    pads = [mask[:, None].expand(*emb.shape[:2]) for mask, emb in zip(masks, vision, strict=True)]
    language = tower.embed_language_tokens(tokens)
    embeddings = torch.cat([*vision, language * math.sqrt(language.shape[-1])], dim=1)
    pad = torch.cat([*pads, token_mask], dim=1)
    return embeddings, pad, torch.zeros_like(pad)


class Sampler:
    """Keep all per-request inputs dynamic, including the attention mask.

    OpenPI constructs constant masks from Python lists, which cannot be captured. In pi0.5
    the two suffix masks and time conditioning only depend on shape and Euler time. Prepare
    these constants with the original model, and keep the action projection inside the graph.
    """

    @torch.inference_mode()
    def __init__(self, model, obs, noise, times, *, paired=False, image_keys=None, pool=None):
        if not model.pi05 or len(times) != 10:
            raise ValueError("Only the ten-step pi0.5 protocol is supported")
        self.model = model
        self.image_keys = image_keys
        self.args = tree_map(torch.clone, self.inputs(obs, noise))
        self.select = torch.zeros_like(noise[::2], dtype=torch.bool) if paired else None
        self.dt = torch.tensor(-0.1, dtype=noise.dtype, device=noise.device)
        self.meta = []
        self.dtype = model.action_in_proj.weight.dtype
        x = noise.to(self.dtype)
        for t in times:
            self.meta.append(model.embed_suffix(None, x, t.expand(len(x)).to(self.dtype))[1:])
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.sample()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.output = self.sample()

    def inputs(self, obs, noise):
        prefix = preprocess(self.model, obs, image_keys=self.image_keys, trim_masked=self.image_keys is None)
        return prefix[:4], noise

    def sample(self):
        prefix, x = self.args
        embs, pad, mask = graph_prefix(self.model, *prefix)
        cache = prefix_cache(self.model, embs, pad, mask)
        for fixed in self.meta:
            actions = self.model.action_in_proj(x.to(self.dtype))
            v = decode_suffix(self.model, pad, cache, actions, *fixed)
            if self.select is not None:
                # Rows (2i, 2i+1) carry different observations but a shared latent state.
                v = torch.where(self.select, v[1::2], v[::2]).repeat_interleave(2, dim=0)
            x = x + self.dt * v
        return x

    def __call__(self, obs, noise, select=None):
        if (select is None) != (self.select is None):
            raise ValueError("Wrong sampler mode")
        if select is not None:
            self.select.copy_(select)
        tree_map(torch.Tensor.copy_, self.args, self.inputs(obs, noise))
        self.graph.replay()
        return self.output


class EvalGraphs:
    """Cache one sampler per selected shape. Never pad, redraw noise or split a request."""

    def __init__(self, model, batches):
        self.model = model
        self.batches = frozenset(batches)
        self.samplers = {}
        # A server runs one request at a time. Static inputs are private to each
        # sampler and outputs are copied before another replay can reuse the pool.
        self.pool = torch.cuda.graph_pool_handle()

    @torch.inference_mode()
    def __call__(self, model, obs, noise, *, num_steps, image_keys, collect_path):
        if model is not self.model or model.training or not model.pi05 or num_steps != 10:
            raise ValueError("Evaluation graphs require one fixed eval-mode pi0.5 model and 10 steps")
        size = noise.shape[0]
        if size not in self.batches or collect_path:
            return sample_with_path(model, obs, noise, num_steps=num_steps, image_keys=image_keys,
                                    collect_path=collect_path)

        # The server has one checkpoint and token limit. Include the layout so a different
        # caller cannot reuse a graph that captured a different camera set.
        key = (tuple(noise.shape), noise.dtype, noise.device, tuple(image_keys) if image_keys else None,
               tuple(obs.tokenized_prompt.shape))
        if key not in self.samplers:
            times = [time for time, _ in euler_steps(num_steps, noise.device)]
            self.samplers[key] = Sampler(model, obs, noise, times, image_keys=image_keys, pool=self.pool)
        # The captured output buffer is overwritten on the next replay.
        return self.samplers[key](obs, noise).clone(), None, None
