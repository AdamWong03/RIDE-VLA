"""FP32 master-weight AdamW, ZeRO-1 sharding and gradient clipping."""
from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch import nn


def _partition_parameters(parameters: list[nn.Parameter], world: int) -> list[int]:
    """Deterministic greedy bin packing of parameters across ranks by element count."""
    if world <= 1:
        return [0] * len(parameters)
    loads = [0] * world
    owners = [0] * len(parameters)
    for index in sorted(range(len(parameters)), key=lambda i: (-parameters[i].numel(), i)):
        rank = min(range(world), key=lambda r: (loads[r], r))
        owners[index] = rank
        loads[rank] += parameters[index].numel()
    return owners


class FlatShards:
    """Co-locate the whole tensors owned by each rank in a contiguous region.

    The action model trains the same BF16 parameters on every update. Bind
    storage once, before constructing EMA or DDP, so the updated model is the
    all-gather destination. No per-step packing or extra full-model copies.
    """

    @torch.no_grad()
    def __init__(self, parameters, *, reduce_scatter: bool) -> None:
        self.params = [p for p in parameters if p.requires_grad]
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        first = self.params[0]
        if any(p.device != first.device or p.dtype != first.dtype or not p.is_contiguous()
               for p in self.params):
            raise ValueError("flat shards require contiguous parameters of a single device and dtype")
        self.owners = _partition_parameters(self.params, self.world)
        loads = [0] * self.world
        offsets = []
        alignment = 128 // first.element_size()
        for p, owner in zip(self.params, self.owners, strict=True):
            offsets.append(loads[owner])
            loads[owner] += (p.numel() + alignment - 1) // alignment * alignment
        stride = max(loads)
        self.weights = first.new_zeros(self.world, stride)
        self.reduce_scatter = reduce_scatter
        self.offsets = offsets
        self.grads = None
        self.owned_indices = torch.tensor([i for i, owner in enumerate(self.owners) if owner == self.rank],
                                          dtype=torch.long, device=first.device)
        for p, view in self._views(self.weights):
            view.copy_(p)
            p.set_(view)
        if self.reduce_scatter:
            # DDP normally performs this initial sync. Base buffers and frozen
            # weights are immutable and loaded from the same checkpoint.
            dist.broadcast(self.weights, src=0)

    def _views(self, buffer):
        for p, owner, start in zip(self.params, self.owners, self.offsets, strict=True):
            yield p, buffer[owner, start:start + p.numel()].view_as(p)

    @torch.no_grad()
    def sync_weights(self) -> None:
        # NCCL supports in-place all-gather with sendbuf at rank * sendcount.
        dist.all_gather_into_tensor(self.weights.view(-1), self.weights[self.rank])

    @torch.no_grad()
    def average_gradients(self) -> None:
        """Reduce the accumulated gradients once, directly to Adam's owners."""
        if self.grads is None:
            # Validate the static graph before reusing the initial gradients'
            # storage. An unused parameter must never acquire a synthetic grad.
            if any(p.grad is None for p in self.params):
                raise RuntimeError("reduce-scatter requires a gradient for every trainable parameter")
            self.grads = torch.zeros_like(self.weights)
            views = [view for _, view in self._views(self.grads)]
            torch._foreach_copy_(views, [p.grad for p in self.params])
            for p, view in zip(self.params, views, strict=True):
                p.grad = view
        if dist.get_backend() == "nccl":
            op = dist.ReduceOp.AVG
        else:
            self.grads.div_(self.world)
            op = dist.ReduceOp.SUM
        dist.reduce_scatter_tensor(self.grads[self.rank], self.grads.view(-1), op=op)

    @torch.no_grad()
    def reset_gradients(self) -> None:
        """Restore the training views after a diagnostic pass clears gradients."""
        if self.grads is None:
            return
        self.grads.zero_()
        for p, view in self._views(self.grads):
            p.grad = view

    @torch.no_grad()
    def clip_grad_norm(self, max_norm: float) -> float:
        # Reassemble the small vector of per-parameter norms in model order,
        # preserving the BF16 norm -> FP32 global reduction used by DDP.
        grads = [p.grad for p, owner in zip(self.params, self.owners, strict=True) if owner == self.rank]
        norms = self.weights.new_zeros(len(self.params), dtype=torch.float32)
        if grads:
            norms.index_copy_(0, self.owned_indices, torch.stack(torch._foreach_norm(grads, 2.0)).float())
        dist.all_reduce(norms)
        return _clip_from_norms([grads] if grads else [], norms, max_norm)


def _bucket_slices(parameters: list[nn.Parameter], max_bytes: int | None):
    """Group whole tensors in order. An oversized tensor occupies a bucket by itself."""
    if max_bytes is None:
        yield slice(None)
        return
    start = size = 0
    for i, parameter in enumerate(parameters):
        nbytes = parameter.numel() * parameter.element_size()
        if i > start and size + nbytes > max_bytes:
            yield slice(start, i)
            start, size = i, 0
        size += nbytes
    if start < len(parameters):
        yield slice(start, None)


def _broadcast_group(group: list[nn.Parameter], owner: int, rank: int) -> None:
    """Synchronize one owner and dtype, releasing its buffer before the next broadcast."""
    # The token embedding alone fills one rank in the eight-GPU partition.
    if len(group) == 1 and group[0].is_contiguous():
        dist.broadcast(group[0].detach(), src=owner)
        return
    if rank == owner:
        flat = torch.cat([p.reshape(-1) for p in group])
        dist.broadcast(flat, src=owner)
    else:
        sizes = [p.numel() for p in group]
        flat = group[0].new_empty(sum(sizes))
        dist.broadcast(flat, src=owner)
        views = [part.view_as(p) for part, p in zip(flat.split(sizes), group, strict=True)]
        torch._foreach_copy_(group, views)


class MasterWeightAdamW:
    """FP32 master-weight AdamW for BF16 models, sharded across DDP ranks."""

    def __init__(
        self,
        parameters,
        *,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 1e-10,
        fused: bool | None = None,
        shard: bool = True,
        max_buffer_bytes: int | None = None,
        flat_shards: FlatShards | None = None,
    ) -> None:
        if max_buffer_bytes is not None and max_buffer_bytes <= 0:
            raise ValueError("max_buffer_bytes must be positive")
        self._max_buffer_bytes = max_buffer_bytes
        seen: set[int] = set()
        params: list[nn.Parameter] = []
        for parameter in parameters:
            if parameter.requires_grad and id(parameter) not in seen:
                seen.add(id(parameter))
                params.append(parameter)
        self._params = params
        distributed = shard and dist.is_initialized() and dist.get_world_size() > 1
        self._world = dist.get_world_size() if distributed else 1
        self._rank = dist.get_rank() if distributed else 0
        self._owners = _partition_parameters(params, self._world)
        self._flat_shards = flat_shards
        if flat_shards is not None and (self._owners != flat_shards.owners
                                        or any(p is not q for p, q in zip(params, flat_shards.params, strict=True))):
            raise ValueError("AdamW and flat buffers must share the same parameters and owners")
        self._owned_indices = [i for i, owner in enumerate(self._owners) if owner == self._rank]
        self._masters = [
            nn.Parameter(params[i].detach().to(dtype=torch.float32, copy=True))
            for i in self._owned_indices
        ]
        self._buckets = tuple(_bucket_slices(self._masters, max_buffer_bytes))
        if fused is None:
            fused = bool(self._masters) and all(master.is_cuda for master in self._masters)
        self._optim = (
            torch.optim.AdamW(self._masters, lr=lr, betas=betas, eps=eps,
                              weight_decay=weight_decay, fused=fused)
            if self._masters else None
        )
        self._fallback_groups: list[dict] = (
            []
            if self._optim is not None
            else [{"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}]
        )

    @property
    def param_groups(self) -> list[dict]:
        return self._optim.param_groups if self._optim is not None else self._fallback_groups

    @torch.no_grad()
    def step(self, *, mark=None) -> None:
        # AdamW keeps a per-parameter step counter and skips grad=None. Expose
        # each gradient exactly once, limiting the lifetime of the FP32 casts.
        for bucket in self._buckets:
            updated = []
            for index, master in zip(self._owned_indices[bucket], self._masters[bucket], strict=True):
                grad = self._params[index].grad
                if grad is not None:
                    master.grad = grad.detach().to(dtype=torch.float32)
                    updated.append((self._params[index], master))
            if updated:
                self._optim.step()
                parameters, masters = zip(*updated, strict=True)
                for master in masters:
                    master.grad = None
                torch._foreach_copy_(parameters, masters)
        if mark is not None:
            mark("local_adam")
        if self._flat_shards is not None:
            self._flat_shards.sync_weights()
        elif self._world > 1:
            groups: dict[tuple[int, torch.dtype], list[nn.Parameter]] = {}
            for index, parameter in enumerate(self._params):
                if parameter.grad is not None:
                    groups.setdefault((self._owners[index], parameter.dtype), []).append(parameter)
            for (owner, _), group in groups.items():
                for bucket in _bucket_slices(group, self._max_buffer_bytes):
                    _broadcast_group(group[bucket], owner, self._rank)
        if mark is not None:
            mark("weight_sync")

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self._optim is not None:
            self._optim.zero_grad(set_to_none=set_to_none)
        if self._flat_shards is not None and self._flat_shards.reduce_scatter:
            # With a single backward, let autograd allocate gradients as it
            # frees activations. Pack once after backward, and drop the flat
            # buffer between updates. Accumulation keeps the views attached.
            if set_to_none:
                self._flat_shards.grads = None
            else:
                if self._flat_shards.grads is not None:
                    self._flat_shards.grads.zero_()
                return
        if set_to_none:
            for parameter in self._params:
                parameter.grad = None
        else:
            gradients = [p.grad for p in self._params if p.grad is not None]
            if gradients:
                torch._foreach_zero_(gradients)

    def state_dict(self) -> dict:
        return {
            "rank": self._rank,
            "world": self._world,
            "owned_indices": list(self._owned_indices),
            "masters": [master.detach().cpu() for master in self._masters],
            "optim": self._optim.state_dict() if self._optim is not None else None,
        }

    def load_state_dict(self, state: dict) -> None:
        if state.get("owned_indices") != self._owned_indices:
            raise ValueError("MasterWeightAdamW state_dict partition mismatch")
        for master, saved in zip(self._masters, state["masters"], strict=True):
            master.data.copy_(saved.to(device=master.device, dtype=torch.float32))
        if self._optim is not None and state["optim"] is not None:
            self._optim.load_state_dict(state["optim"])


@torch.no_grad()
def clip_grad_norm_fp32(parameters, max_norm: float) -> float:
    """Global L2 gradient clipping with the norm reduced in float32."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    by_type: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for grad in grads:
        by_type.setdefault((grad.device, grad.dtype), []).append(grad.detach())
    # Stack first so hundreds of BF16 scalars share a single FP32 conversion.
    norms = [norm for group in by_type.values() for norm in torch._foreach_norm(group, 2.0)]
    return _clip_from_norms(by_type.values(), torch.stack(norms).float(), max_norm)


def _clip_from_norms(groups, norms, max_norm: float) -> float:
    total_norm = float(torch.linalg.vector_norm(norms))
    clip_coef = float(max_norm) / (total_norm + 1e-6)
    if math.isfinite(clip_coef) and clip_coef < 1.0:
        for group in groups:
            torch._foreach_mul_(group, clip_coef)
    return total_norm
