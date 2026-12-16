"""Tests for FP32 master-weight AdamW, FP32 gradient clipping, and EMA checkpoint saving."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import safetensors.torch
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from openpi.shared import normalize as _normalize
from torch import nn

from aefd.checkpoint import ASSET_ID, save_ema
from aefd.ema import ModelEMA
from aefd.optim import MasterWeightAdamW, _partition_parameters, clip_grad_norm_fp32


def test_master_weight_adamw_moves_bf16_weights_that_pure_bf16_adamw_freezes():
    """At lr=5e-5, pure-BF16 AdamW produces exact zero update on |w|=1.0; FP32 master tracks FP32 AdamW."""
    lr = 5e-5
    steps = 200

    p_bf16_raw = nn.Parameter(torch.full((64,), 1.0, dtype=torch.bfloat16))
    p_bf16_master = nn.Parameter(torch.full((64,), 1.0, dtype=torch.bfloat16))
    p_fp32_ref = nn.Parameter(torch.full((64,), 1.0, dtype=torch.float32))

    opt_raw = torch.optim.AdamW([p_bf16_raw], lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    opt_master = MasterWeightAdamW([p_bf16_master], lr=lr, betas=(0.9, 0.95), eps=1e-8,
                                   weight_decay=1e-10, shard=False)
    opt_ref = torch.optim.AdamW([p_fp32_ref], lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)

    for _ in range(steps):
        p_bf16_raw.grad = torch.ones_like(p_bf16_raw)
        p_bf16_master.grad = torch.ones_like(p_bf16_master)
        p_fp32_ref.grad = torch.ones_like(p_fp32_ref)
        opt_raw.step()
        opt_master.step()
        opt_ref.step()
        opt_raw.zero_grad(set_to_none=True)
        opt_master.zero_grad(set_to_none=True)
        opt_ref.zero_grad(set_to_none=True)

    # Confirm the failure mode: raw BF16 AdamW is completely frozen.
    assert torch.equal(p_bf16_raw.detach(), torch.ones_like(p_bf16_raw))

    # FP32 master AdamW moved smoothly and matches FP32 reference within BF16 rounding (half-ULP ~ 4e-3).
    assert not torch.equal(p_bf16_master.detach(), torch.ones_like(p_bf16_master))
    torch.testing.assert_close(opt_master._masters[0].detach(), p_fp32_ref.detach(), rtol=0, atol=1e-6)
    torch.testing.assert_close(p_bf16_master.detach().float(), p_fp32_ref.detach().to(torch.bfloat16).float(),
                               rtol=0, atol=0)


def test_master_weight_adamw_skips_unused_params_and_deduplicates_tied_weights():
    class TiedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 8, bias=False)
            self.head = nn.Linear(8, 8, bias=False)
            self.head.weight = self.embed.weight  # tied
            self.unused = nn.Parameter(torch.full((4, 4), 2.0))

    model = TiedModel().to(torch.bfloat16)
    unused_before = model.unused.detach().clone()
    opt = MasterWeightAdamW(model.parameters(), lr=1e-2, shard=False)
    assert len(opt._params) == 2  # embed/head deduplicated + unused

    model.embed.weight.grad = torch.ones_like(model.embed.weight)
    opt.step()
    opt.zero_grad(set_to_none=True)

    assert torch.equal(model.unused.detach(), unused_before)
    assert model.embed.weight.data_ptr() == model.head.weight.data_ptr()

    # state_dict round-trip
    saved = opt.state_dict()
    opt.load_state_dict(saved)


def test_partition_parameters_balances_deterministically():
    params = [nn.Parameter(torch.zeros(n)) for n in (100, 90, 80, 70, 60, 50, 40, 30, 20, 10)]
    owners = _partition_parameters(params, world=4)
    assert owners == _partition_parameters(params, world=4)
    totals = [sum(p.numel() for p, o in zip(params, owners, strict=True) if o == r) for r in range(4)]
    assert sum(totals) == sum(p.numel() for p in params)
    assert max(totals) - min(totals) <= 20


def _distributed_worker(rank: int, world: int, out_dir: str) -> None:
    store = (Path(out_dir) / "gloo_store").as_uri()
    dist.init_process_group(backend="gloo", rank=rank, world_size=world, init_method=store)
    try:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(16, 12), nn.LayerNorm(12), nn.Linear(12, 8)).to(torch.bfloat16)
        opt = MasterWeightAdamW(model.parameters(), lr=5e-5, betas=(0.9, 0.95), eps=1e-8,
                                weight_decay=1e-10, fused=False, shard=True)
        for step in range(40):
            # Identical gradients across ranks (simulating post-DDP all-reduce)
            g_rng = torch.Generator().manual_seed(100 + step)
            for p in model.parameters():
                p.grad = torch.randn(p.shape, generator=g_rng, dtype=torch.float32).to(torch.bfloat16)
            for group in opt.param_groups:
                group["lr"] = 5e-5 * (step + 1) / 40
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.save([p.detach().cpu().clone() for p in model.parameters()], os.path.join(out_dir, f"rank_{rank}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_distributed_sharded_master_weight_adamw_matches_unsharded(tmp_path):
    mp.spawn(_distributed_worker, args=(2, str(tmp_path)), nprocs=2, join=True)
    results = {rank: torch.load(tmp_path / f"rank_{rank}.pt", weights_only=True) for rank in (0, 1)}

    # Unsharded reference with exact same init and gradients
    torch.manual_seed(0)
    ref_model = nn.Sequential(nn.Linear(16, 12), nn.LayerNorm(12), nn.Linear(12, 8)).to(torch.bfloat16)
    ref_opt = MasterWeightAdamW(ref_model.parameters(), lr=5e-5, betas=(0.9, 0.95), eps=1e-8,
                                weight_decay=1e-10, fused=False, shard=False)
    for step in range(40):
        g_rng = torch.Generator().manual_seed(100 + step)
        for p in ref_model.parameters():
            p.grad = torch.randn(p.shape, generator=g_rng, dtype=torch.float32).to(torch.bfloat16)
        for group in ref_opt.param_groups:
            group["lr"] = 5e-5 * (step + 1) / 40
        ref_opt.step()
        ref_opt.zero_grad(set_to_none=True)

    ref_params = [p.detach() for p in ref_model.parameters()]
    for rank in (0, 1):
        for sharded_p, ref_p in zip(results[rank], ref_params, strict=True):
            assert torch.equal(sharded_p, ref_p)


def test_clip_grad_norm_fp32_clips_bf16_gradients():
    p1 = nn.Parameter(torch.zeros(1000, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.zeros(1000, dtype=torch.bfloat16))
    p1.grad = torch.full_like(p1, 0.1)
    p2.grad = torch.full_like(p2, 0.1)
    norm_before = clip_grad_norm_fp32([p1, p2], max_norm=1.0)
    expected = (2000 * 0.01) ** 0.5
    assert norm_before == pytest.approx(expected, rel=1e-2)
    norm_after = (p1.grad.float().pow(2).sum() + p2.grad.float().pow(2).sum()).sqrt().item()
    assert norm_after == pytest.approx(1.0, rel=2e-2)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mixed", [False, True])
def test_clip_grad_norm_casts_stacked_norms_without_changing_clipping(device, mixed):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = torch.Generator(device=device).manual_seed(157)
    params = []
    by_dtype = {}
    for n in range(1, 38):
        dtype = torch.float32 if mixed and n % 2 else torch.bfloat16
        p = nn.Parameter(torch.empty(n, device=device, dtype=dtype))
        p.grad = torch.randn(n, generator=rng, device=device, dtype=dtype)
        params.append(p)
        by_dtype.setdefault(dtype, []).append(p.grad)
    # Use the previous reduction order and cast each individual scalar.
    norms = [v.float() for grads in by_dtype.values() for v in torch._foreach_norm(grads, 2.)]
    expected = float(torch.linalg.vector_norm(torch.stack(norms), dtype=torch.float32))
    scaled = [p.grad.clone() for p in params]
    torch._foreach_mul_(scaled, 1.0 / (expected + 1e-6))
    assert clip_grad_norm_fp32(params, 1.0) == expected
    for p, reference in zip(params, scaled, strict=True):
        assert torch.equal(p.grad, reference)


def test_save_ema_writes_evaluable_checkpoint_with_ema_weights(tmp_path):
    torch.manual_seed(1)
    student = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2)).to(torch.bfloat16)
    ema = ModelEMA(student)
    with torch.no_grad():
        for p in student.parameters():
            p.add_(2.0)
    ema.update(0.9)

    norm_stats = {
        "state": _normalize.NormStats(mean=np.zeros(8), std=np.ones(8), q01=-np.ones(8), q99=np.ones(8)),
        "actions": _normalize.NormStats(mean=np.zeros(7), std=np.ones(7), q01=-np.ones(7), q99=np.ones(7)),
    }
    meta = {"objective": "sd", "step": 100, "input_contract": {"discrete_state": False, "action_horizon": 10}}
    ckpt = save_ema(ema, student, tmp_path, "final_ema", norm_stats, meta)

    assert (ckpt / "model.safetensors").is_file()
    assert (ckpt / "assets" / ASSET_ID / "norm_stats.json").is_file()
    saved_meta = json.loads((ckpt / "aefd.json").read_text())
    assert saved_meta["weights"] == "ema"
    assert saved_meta["input_contract"]["discrete_state"] is False

    loaded = safetensors.torch.load_file(str(ckpt / "model.safetensors"))
    for (name, param), shadow in zip(student.named_parameters(), ema.shadow, strict=True):
        assert torch.equal(loaded[name], shadow.to(torch.bfloat16))
        assert not torch.equal(loaded[name], param.detach())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_master_weight_adamw_fused_moves_bf16():
    p = nn.Parameter(torch.full((256,), 1.0, dtype=torch.bfloat16, device="cuda"))
    opt = MasterWeightAdamW([p], lr=5e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10, shard=False)
    for _ in range(200):
        p.grad = torch.ones_like(p)
        opt.step()
        opt.zero_grad(set_to_none=True)
    assert p.detach().float().mean().item() < 0.995
