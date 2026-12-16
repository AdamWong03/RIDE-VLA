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
    ) -> None:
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
        self._owned_indices = [i for i, owner in enumerate(self._owners) if owner == self._rank]
        self._masters = [
            nn.Parameter(params[i].detach().to(dtype=torch.float32, copy=True))
            for i in self._owned_indices
        ]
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
        updated: list[tuple[nn.Parameter, nn.Parameter]] = []
        if self._optim is not None:
            for index, master in zip(self._owned_indices, self._masters, strict=True):
                grad = self._params[index].grad
                if grad is None:
                    master.grad = None
                else:
                    master.grad = grad.detach().to(dtype=torch.float32)
                    updated.append((self._params[index], master))
            if updated:
                self._optim.step()
                self._optim.zero_grad(set_to_none=True)
                parameters, masters = zip(*updated, strict=True)
                torch._foreach_copy_(parameters, masters)
        if mark is not None:
            mark("local_adam")
        if self._world > 1:
            groups: dict[tuple[int, torch.dtype], list[nn.Parameter]] = {}
            for index, parameter in enumerate(self._params):
                if parameter.grad is not None:
                    groups.setdefault((self._owners[index], parameter.dtype), []).append(parameter)
            for (owner, _), group in groups.items():
                _broadcast_group(group, owner, self._rank)
        if mark is not None:
            mark("weight_sync")

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self._optim is not None:
            self._optim.zero_grad(set_to_none=set_to_none)
        for parameter in self._params:
            if parameter.grad is not None:
                if set_to_none:
                    parameter.grad = None
                else:
                    parameter.grad.zero_()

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
    total_norm = float(torch.linalg.vector_norm(torch.stack(norms).float()))
    clip_coef = float(max_norm) / (total_norm + 1e-6)
    if math.isfinite(clip_coef) and clip_coef < 1.0:
        for group in by_type.values():
            torch._foreach_mul_(group, clip_coef)
    return total_norm
