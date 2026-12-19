"""Full-model FP32 exponential moving average."""
from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn

from aefd.optim import _partition_parameters


class ModelEMA:
    """FP32 averages, optionally partitioned across ranks for deployment-only EMA."""

    def __init__(self, model: nn.Module, *, shard: bool = False) -> None:
        self.world = dist.get_world_size() if shard and dist.is_initialized() else 1
        self._rank = dist.get_rank() if self.world > 1 else 0
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        owners = _partition_parameters(list(trainable.values()), self.world)
        self._owners = dict(zip(trainable, owners, strict=True))
        self.keys: list[str] = []
        self.source: list[torch.Tensor] = []
        self.shadow: list[torch.Tensor] = []
        for name, parameter in trainable.items():
            if self._owners[name] != self._rank:
                continue
            self.keys.append(name)
            source = parameter.detach()
            self.source.append(source)
            self.shadow.append(source.to(dtype=torch.float32, copy=True))
        self.updates = 0
        self._reference_id: int | None = None
        self._reference_parameters: list[nn.Parameter] = []

    @torch.no_grad()
    def update(self, decay: float, *, reference: nn.Module | None = None, fused: bool = False) -> None:
        """Advance once, refreshing the teacher only when it is active."""
        if self.world > 1 and reference is not None:
            raise ValueError("a sharded deployment EMA cannot supply a teacher")
        if self.shadow and fused:
            from aefd.ema_fused import average_and_copy

            targets = self._targets(reference) if reference is not None else None
            average_and_copy(self.source, self.shadow, targets, decay)
        elif self.shadow:
            torch._foreach_mul_(self.shadow, decay)
            torch._foreach_add_(self.shadow, self.source, alpha=1.0 - decay)
            if reference is not None:
                self.copy_into(reference)
        self.updates += 1

    def _targets(self, model: nn.Module) -> list[nn.Parameter]:
        if self._reference_id != id(model):
            named = dict(model.named_parameters())
            self._reference_parameters = [named[name] for name in self.keys]
            self._reference_id = id(model)
        return self._reference_parameters

    @torch.no_grad()
    def copy_into(self, model: nn.Module) -> None:
        if self.world > 1:
            raise ValueError("a sharded deployment EMA cannot supply a teacher")
        if self.shadow:
            torch._foreach_copy_(self._targets(model), self.shadow)

    @torch.no_grad()
    def iter_checkpoint_shadows(self, model: nn.Module):
        """Broadcast in parameter order. Only the writer receives values from this iterator."""
        local = dict(zip(self.keys, self.shadow, strict=True))
        for name, parameter in model.named_parameters():
            if name not in self._owners:
                continue
            owner = self._owners[name]
            if owner == self._rank:
                value = local[name].to(dtype=parameter.dtype).contiguous()
            else:
                value = torch.empty_like(parameter, memory_format=torch.contiguous_format)
            if self.world > 1:
                dist.broadcast(value, src=owner)
            if self._rank == 0:
                yield name, value
            del value

    @torch.no_grad()
    def checkpoint_shadows(self, model: nn.Module) -> dict[str, torch.Tensor] | None:
        """In-memory reference for callers that need a complete state dict."""
        if self.world == 1:
            return dict(zip(self.keys, self.shadow, strict=True))
        out = {name: value.cpu() for name, value in self.iter_checkpoint_shadows(model)}
        return out if self._rank == 0 else None
