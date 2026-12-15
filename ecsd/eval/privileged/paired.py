"""Paired policy rows for closed-loop interventions on velocity coordinates."""

from __future__ import annotations

import numpy as np
import torch

from ecsd.eval.libero_plus import unnormalize_actions
from ecsd.eval.privileged.coupling import groups, integrate
from ecsd.eval.privileged.graph import Sampler, embedded
from ecsd.eval.privileged.policy import WIDTH
from ecsd.flow import denoise_step, prefix_cache, sample_with_path


class Paired:
    """Give two views the same state after each Euler update, keeping the ordinary batch shape."""

    def __init__(self, policy):
        self.policy = policy
        self.sampler = None
        self.group = torch.as_tensor(groups(), device=policy.device)

    def initialize(self, queries, obs, noise):
        model = self.policy.model
        _, _, grid = sample_with_path(model, obs, noise)
        self.sampler = Sampler(model, obs, noise, grid, paired=True)

        def independent(side):
            rows = [q for q in queries[side::2] for _ in range(2)]
            single, eps = self.policy.inputs_for(rows)
            if not torch.equal(eps, noise):
                raise ValueError("Unmatched independent draws")
            embs, pad, att = embedded(model, single)
            cache = prefix_cache(model, embs, pad, att)

            def velocity(x, t):
                return denoise_step(model, pad, cache, x, t.expand(len(x)))

            return velocity

        # Check the two-view batch against separate field calls before issuing any command.
        expected = integrate(independent(0), independent(1), noise, grid)
        for k in range(8):
            mask = ((self.group & k) != 0).expand_as(noise[::2])
            if not torch.equal(self.sampler(obs, noise, mask), expected[:, k]):
                raise ValueError(f"Different Euler trajectory for mask {k}")
        print("paired velocity masks verified 8", flush=True)

    @torch.inference_mode()
    def __call__(self, queries):
        if not queries or len(queries) % 2:
            raise ValueError("Expected pairs of views")
        if len(queries) > WIDTH:
            return np.concatenate([self(queries[i : i + WIDTH]) for i in range(0, len(queries), WIDTH)])
        padded = queries + queries[:2] * ((WIDTH - len(queries)) // 2)
        for p, c in zip(padded[::2], padded[1::2], strict=True):
            if (
                len(p) != 5
                or p[2:] != c[2:]
                or p[4] not in (0, 1, 2, 3, 7)
                or not np.array_equal(p[0][1], c[0][1])
                or not np.array_equal(p[1], c[1])
            ):
                raise ValueError("Different inputs for the same intervention")
        obs, noise = self.policy.inputs_for(padded)
        if not torch.equal(noise[::2], noise[1::2]):
            raise ValueError("Different noise in a view pair")
        if self.sampler is None:
            self.initialize(padded, obs, noise)
        codes = torch.tensor([q[4] for q in padded[::2]], device=noise.device)
        selection = (codes[:, None, None] & self.group) != 0
        x = self.sampler(obs, noise, selection)[: len(queries), :, :7].cpu().numpy()
        return np.concatenate((x, unnormalize_actions(x, self.policy.stats)), axis=-1)
