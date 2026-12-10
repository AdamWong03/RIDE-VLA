"""Worker for the F2 acceptance test: run under `torchrun --nproc_per_node=2`.

Accumulates four microbatches per effective batch (as `calibrate(accum=4)` does), reduces the
gradient over ranks exactly once, and compares against the gradient of one effective batch of the
same rows, reduced the same way. Exits non-zero if the two disagree.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.distributed as dist

from ecsd.train import average_full_gradients, average_gradients, grad_norm


def _rows(rank: int, micro: int, rows: int = 8, width: int = 4) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1_000 * rank + micro)
    return torch.randn(rows, width, generator=generator)


def _loss(model: torch.nn.Linear, rows: torch.Tensor) -> torch.Tensor:
    return model(rows).square().mean()


def main() -> int:
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 1, bias=False)
        model.zero_grad(set_to_none=True)
        for micro in range(4):
            (_loss(model, _rows(rank, micro)) / 4).backward()
        average_gradients([model.weight])
        accumulated = model.weight.grad.detach().clone()
        accumulated_norm = grad_norm([model.weight])

        reference = torch.nn.Linear(4, 1, bias=False)
        reference.load_state_dict(model.state_dict())
        reference.zero_grad(set_to_none=True)
        _loss(reference, torch.cat([_rows(rank, micro) for micro in range(4)])).backward()
        dist.all_reduce(reference.weight.grad, op=dist.ReduceOp.SUM)
        reference.weight.grad /= world

        difference = float((accumulated - reference.weight.grad).abs().max())
        if not torch.allclose(accumulated, reference.weight.grad, atol=1e-6):
            if rank == 0:
                print(f"MISMATCH max_abs_diff={difference:.3e}")
            return 1
        if not (accumulated_norm > 0 and math.isfinite(accumulated_norm)):
            if rank == 0:
                print(f"BAD NORM {accumulated_norm}")
            return 1

        # F2: the full-model diagnostic norm is global even though only the VLM scope is reduced
        # explicitly. `average_full_gradients` has to reduce the remainder, and only once.
        full_model = torch.nn.Sequential(torch.nn.Linear(4, 2, bias=False),
                                         torch.nn.Linear(2, 1, bias=False))
        full_reference = copy.deepcopy(full_model)
        full_model.zero_grad(set_to_none=True)
        full_reference.zero_grad(set_to_none=True)
        for micro in range(4):
            rows = _rows(rank, micro)
            (full_model(rows).square().mean() / 4).backward()
            (full_reference(rows).square().mean() / 4).backward()
        vlm = [full_model[0].weight]
        full = list(full_model.parameters())
        average_gradients(vlm)
        average_full_gradients(vlm, full)
        for parameter in full_reference.parameters():
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad /= world
        full_difference = max(float((left.grad - right.grad).abs().max())
                              for left, right in zip(full, full_reference.parameters(), strict=True))
        if full_difference > 1e-6:
            if rank == 0:
                print(f"FULL MISMATCH max_abs_diff={full_difference:.3e}")
            return 1
        if rank == 0:
            print(f"OK max_abs_diff={difference:.3e} full_max_abs_diff={full_difference:.3e} "
                  f"norm={accumulated_norm:.6f}")
        return 0
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
