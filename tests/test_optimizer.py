"""Check the dense, sharded optimizer against PyTorch AdamW on a single logical batch."""

import pytest
import torch
import torch.distributed as dist
from torch import nn

from aefd.calibration import measure
from aefd.optim import Optimizer, Shards, learning_rate
from aefd.recipe import RECIPE, Arm


@pytest.mark.parametrize("arm", list(Arm))
def test_one_based_schedule(arm):
    steps = arm.updates
    assert learning_rate(1, steps) == pytest.approx(1e-5 / 500)
    assert learning_rate(500, steps) == pytest.approx(1e-5)
    assert learning_rate(501, steps) < learning_rate(500, steps)
    assert learning_rate(steps, steps) == pytest.approx(1e-6)


def test_bf16_master_accumulates_updates_and_ema_tracks_rounded_student():
    weight = nn.Parameter(torch.ones(9, dtype=torch.bfloat16))
    shards = Shards([weight])
    optimizer = Optimizer(shards)
    average = weight.detach().float().clone()
    for _ in range(5):
        shards.zero_grad()
        weight.sum().backward()
        optimizer.step(0.001)
        average.mul_(RECIPE.ema_decay).add_(weight.detach(), alpha=1 - RECIPE.ema_decay)
    assert weight.max() < 1
    torch.testing.assert_close(optimizer.ema[:9], average, rtol=0, atol=0)
    optimizer.finish_with_ema()
    torch.testing.assert_close(weight, average.bfloat16())


def distributed_check(rank, init, backend="gloo"):
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(device)
    dist.init_process_group(backend, init_method=init, world_size=2, rank=rank)
    try:
        x = torch.linspace(-0.2, 0.4, 191, device=device)
        p = nn.Parameter(x.clone())
        shards = Shards([p])
        opt = Optimizer(shards)
        ref = nn.Parameter(x.clone())
        baseline = torch.optim.AdamW([ref], lr=1e-3, betas=(0.9, 0.95), weight_decay=RECIPE.weight_decay, fused=True)
        for i in range(3):
            shards.zero_grad()
            # Opposite directions cancel. Averaging local norms would fail on the first batch.
            local = 2 * rank - 1 + i * x
            (p * local).sum().backward()
            norm = opt.step(1e-3)
            expected_gradient = ((1 + i * x) + (-1 + i * x)) / 2
            ref.grad = expected_gradient
            target_norm = nn.utils.clip_grad_norm_([ref], RECIPE.grad_clip)
            baseline.step()
            torch.testing.assert_close(norm, target_norm)
            torch.testing.assert_close(p, ref, rtol=1e-5, atol=1e-6)
        opt.finish_with_ema()
        other = p.detach().clone()
        dist.broadcast(other, 0)
        torch.testing.assert_close(p, other, rtol=0, atol=0)

        bf16 = nn.Parameter(x.bfloat16())
        shards = Shards([bf16])
        value = bf16.float().sum()
        norms = measure(shards, value * (1 + 2 * rank), value * (1 - 2 * rank))
        expected = torch.tensor([2 * len(x) ** 0.5, 0.0], device=device)
        torch.testing.assert_close(norms, expected)
    finally:
        dist.destroy_process_group()


def test_two_rank_reduce_scatter_and_sharded_adamw(tmp_path):
    torch.multiprocessing.spawn(distributed_check, args=((tmp_path / "init").as_uri(),), nprocs=2)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_nccl_shards_match_global_adamw(tmp_path):
    torch.multiprocessing.spawn(distributed_check, args=((tmp_path / "nccl").as_uri(), "nccl"), nprocs=2)
