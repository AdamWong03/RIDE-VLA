"""Flat BF16 gradients and sharded FP32 AdamW/EMA for the dense, fixed training graph."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist

from aefd.recipe import RECIPE


def learning_rate(update: int, steps: int) -> float:
    """One-based update, with the peak at the end of warmup and the floor on the last update."""
    if update <= RECIPE.warmup:
        return RECIPE.peak_lr * update / RECIPE.warmup
    fraction = (update - RECIPE.warmup) / (steps - RECIPE.warmup)
    return RECIPE.end_lr + (RECIPE.peak_lr - RECIPE.end_lr) * 0.5 * (1 + math.cos(math.pi * fraction))


class Shards:
    """Bind dense weights and gradients once. AdamW is elementwise, so a shard may cut a tensor."""

    @torch.no_grad()
    def __init__(self, parameters):
        self.params = [p for p in parameters if p.requires_grad]
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        first = self.params[0]
        align = 128 // first.element_size()
        offsets = []
        size = 0
        for p in self.params:
            if p.dtype != first.dtype or p.device != first.device or not p.is_contiguous():
                raise ValueError("training requires contiguous parameters of a single dtype and device")
            offsets.append(size)
            size += math.ceil(p.numel() / align) * align
        width = math.ceil(size / (self.world * align)) * align
        self.weights = first.new_zeros(self.world, width)
        self.grads = torch.zeros_like(self.weights)
        for p, start in zip(self.params, offsets, strict=True):
            region = slice(start, start + p.numel())
            view = self.weights.view(-1)[region].view_as(p)
            view.copy_(p)
            p.set_(view)
            p.grad = self.grads.view(-1)[region].view_as(p)

    @property
    def local(self):
        return self.weights[self.rank]

    def zero_grad(self):
        self.grads.zero_()

    @torch.no_grad()
    def reduce(self) -> torch.Tensor:
        """Reduce before taking norms. Norms of local gradients would overestimate the signal."""
        owned = self.grads[self.rank]
        if self.world > 1:
            dist.reduce_scatter_tensor(owned, self.grads.view(-1))
        return owned

    @torch.no_grad()
    def mean_norm(self, reduced: torch.Tensor) -> torch.Tensor:
        """Norm of the global mean gradient, accumulating in FP32 without copying all elements."""
        square = torch.linalg.vector_norm(reduced, dtype=torch.float32).square_()
        if self.world > 1:
            dist.all_reduce(square)
        return square.sqrt_().div_(self.world)

    def gather(self):
        if self.world > 1:
            dist.all_gather_into_tensor(self.weights.view(-1), self.local)


class Optimizer:
    """The deployment average tracks the updated BF16 student. It is never a training target."""

    def __init__(self, shards: Shards):
        self.shards = shards
        self.master = shards.local.to(dtype=torch.float32, copy=True)
        self.ema = self.master.clone()
        self.adam = torch.optim.AdamW(
            [self.master], lr=RECIPE.peak_lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=RECIPE.weight_decay, fused=True
        )

    @torch.no_grad()
    def step(self, lr: float) -> torch.Tensor:
        reduced = self.shards.reduce()
        norm = self.shards.mean_norm(reduced)
        torch._assert_async(torch.isfinite(norm), "non-finite global gradient")
        scale = (RECIPE.grad_clip / (norm + 1e-6)).clamp_max_(1).div_(self.shards.world)
        self.master.grad = reduced.float().mul_(scale)
        self.adam.param_groups[0]["lr"] = lr
        self.adam.step()
        self.master.grad = None
        self.shards.local.copy_(self.master)
        self.ema.mul_(RECIPE.ema_decay).add_(self.shards.local, alpha=1 - RECIPE.ema_decay)
        self.shards.gather()
        return norm

    @torch.no_grad()
    def finish_with_ema(self):
        """After the student export, reuse the policy buffer for the final EMA export."""
        self.shards.local.copy_(self.ema)
        self.shards.gather()
