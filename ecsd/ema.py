"""Full-model FP32 exponential moving average."""
from __future__ import annotations

import torch
from torch import nn


class ModelEMA:
    """FP32 shadow of every parameter; frozen parameters stay at their initial average."""

    def __init__(self, model: nn.Module) -> None:
        self.keys: list[str] = []
        self.source: list[torch.Tensor] = []
        self.shadow: list[torch.Tensor] = []
        active_keys: list[str] = []
        for name, parameter in model.named_parameters():
            self.keys.append(name)
            self.source.append(parameter.detach())
            self.shadow.append(parameter.detach().to(dtype=torch.float32, copy=True))
            if parameter.requires_grad:
                active_keys.append(name)
        # Frozen parameters (the unused last-layer head of the flow pass) are constant, so their
        # exact FP32 EMA is their initial value; skip rewriting them every step.
        order = {name: index for index, name in enumerate(self.keys)}
        active = [order[name] for name in active_keys]
        self._active_keys = active_keys
        self._active_source = [self.source[index] for index in active]
        self._active_shadow = [self.shadow[index] for index in active]
        self.updates = 0
        self._reference_id: int | None = None
        self._reference_parameters: list[nn.Parameter] = []

    @torch.no_grad()
    def update(self, decay: float) -> None:
        if self._active_shadow:
            torch._foreach_mul_(self._active_shadow, decay)
            torch._foreach_add_(self._active_shadow, self._active_source, alpha=1.0 - decay)
        self.updates += 1

    @torch.no_grad()
    def copy_into(self, model: nn.Module) -> None:
        if self._reference_id != id(model):
            named = dict(model.named_parameters())
            self._reference_parameters = [named[name] for name in self._active_keys]
            self._reference_id = id(model)
        if self._active_shadow:
            torch._foreach_copy_(self._reference_parameters, self._active_shadow)
