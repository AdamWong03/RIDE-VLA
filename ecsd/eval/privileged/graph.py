"""Optional fixed-shape CUDA graph for large frozen pi0.5 evaluations."""

from __future__ import annotations

import torch

from ecsd.flow import decode_suffix, prefix_cache, preprocess


def embedded(model, observation):
    return model.embed_prefix(*preprocess(model, observation, trim_masked=True)[:4])


class Sampler:
    """Keep all per-request inputs dynamic, including the attention mask.

    OpenPI constructs constant masks from Python lists, which cannot be captured. In pi0.5
    the two suffix masks and time conditioning only depend on shape and Euler time. Prepare
    these constants with the original model, and keep the action projection inside the graph.
    """

    @torch.inference_mode()
    def __init__(self, model, obs, noise, times, *, paired=False):
        if not model.pi05 or len(times) != 10:
            raise ValueError("Only the ten-step pi0.5 protocol is supported")
        self.model = model
        self.args = [x.clone() for x in (*embedded(model, obs), noise)]
        self.select = torch.zeros_like(noise[::2], dtype=torch.bool) if paired else None
        self.dt = torch.tensor(-0.1, dtype=noise.dtype, device=noise.device)
        self.meta = []
        self.dtype = model.action_in_proj.weight.dtype
        x = noise.to(self.dtype)
        for t in times:
            projection, *params = model.embed_suffix(None, x, t.expand(len(x)).to(self.dtype))
            if not torch.equal(model.action_in_proj(x), projection):
                raise RuntimeError("Incompatible action embedding")
            self.meta.append(params)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.sample()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self.sample()

    def sample(self):
        embs, pad, mask, x = self.args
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
        for buf, value in zip(self.args, (*embedded(self.model, obs), noise), strict=True):
            buf.copy_(value)
        self.graph.replay()
        return self.output
