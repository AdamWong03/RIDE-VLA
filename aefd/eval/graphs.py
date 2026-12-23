"""Capture one ten-step CUDA policy graph for each requested server batch size."""

from __future__ import annotations

import torch

from aefd.flow import decode_suffix, embed_prefix, euler_steps, prefix_cache, sample_actions


class Sampler:
    """Time embeddings and suffix masks are fixed. Observations and action noise change per request."""

    @torch.inference_mode()
    def __init__(self, model, obs, noise, pool):
        self.model = model
        self.obs = type(obs)(*(x.clone() for x in obs))
        self.noise = noise.clone()
        self.dtype = model.action_in_proj.weight.dtype
        x = noise.to(self.dtype)
        self.constants = []
        for time, dt in euler_steps(10, noise.device):
            suffix = model.embed_suffix(None, x, time.expand(len(x)).to(self.dtype))
            self.constants.append((dt, *suffix[1:]))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.sample()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.output = self.sample()

    def sample(self):
        prefix, valid = embed_prefix(self.model, self.obs, evaluation=True)
        cache = prefix_cache(self.model, prefix, valid, torch.zeros_like(valid))
        x = self.noise
        for dt, *fixed in self.constants:
            actions = self.model.action_in_proj(x.to(self.dtype))
            x = x + dt * decode_suffix(self.model, valid, cache, actions, *fixed)
        return x

    def __call__(self, obs, noise):
        torch._foreach_copy_([*self.obs, self.noise], [*obs, noise])
        self.graph.replay()
        return self.output


class EvalGraphs:
    def __init__(self, model, batches):
        self.model = model
        self.batches = frozenset(batches)
        self.samplers = {}
        self.pool = torch.cuda.graph_pool_handle()

    @torch.inference_mode()
    def __call__(self, obs, noise):
        size = len(noise)
        if size not in self.batches:
            return sample_actions(self.model, obs, noise)
        if size not in self.samplers:
            self.samplers[size] = Sampler(self.model, obs, noise, self.pool)
        # The server transfers this response before the next request reuses the pool.
        return self.samplers[size](obs, noise)
