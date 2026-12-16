"""Full-model FP32 exponential moving average."""
from __future__ import annotations

import torch
from torch import nn


class ModelEMA:
    """Keep FP32 averages for trainable parameters and export constants from the student."""

    def __init__(self, model: nn.Module) -> None:
        self.keys: list[str] = []
        self.source: list[torch.Tensor] = []
        self.shadow: list[torch.Tensor] = []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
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
        if self.shadow and reference is not None and fused:
            from aefd.ema_fused import average_and_copy

            average_and_copy(self.source, self.shadow, self._targets(reference), decay)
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
        if self.shadow:
            torch._foreach_copy_(self._targets(model), self.shadow)
