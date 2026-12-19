"""Tests for FP32 master-weight AdamW, FP32 gradient clipping, and EMA checkpoint saving."""
from __future__ import annotations

import contextlib
import copy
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

from aefd.checkpoint import ASSET_ID, _stream_weights, save_ema, save_student, state_dict_for_ema, state_dict_for_saving
from aefd.ema import ModelEMA
from aefd.model import Inputs, compact_prompt_embeddings
from aefd.optim import FlatShards, MasterWeightAdamW, _partition_parameters, clip_grad_norm_fp32


def _prompt_model():
    model = nn.Module()
    model.paligemma_with_expert = nn.Module()
    pali = model.paligemma_with_expert.paligemma = nn.Module()
    pali.language_model = nn.Module()
    pali.language_model.embed_tokens = nn.Embedding(100, 8, padding_idx=13)
    pali.lm_head = nn.Linear(8, 100, bias=False)
    pali.lm_head.weight = pali.language_model.embed_tokens.weight
    return model.bfloat16()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_compact_embedding_preserves_gradients_student_and_ema(tmp_path, monkeypatch, device):
    class Tokenizer:
        def tokenize(self, prompt, state):
            i = int(prompt)
            return [5, i, i, 13], [True, True, True, False]

    tokenizer = Tokenizer()
    monkeypatch.setattr("aefd.model.make_tokenizer", lambda _: tokenizer)
    dense = _prompt_model().to(device)
    compact = copy.deepcopy(dense)
    inputs = Inputs(norm_stats={}, discrete_state=False)
    bank = {"31": ["65", "97"]}
    lookup = compact_prompt_embeddings(compact, inputs, bank, max_lr=0.003, weight_decay=1e-10)
    table = compact._training_vocabulary
    assert table.rows.tolist() == [5, 13, 31, 65, 97]
    assert compact.paligemma_with_expert.paligemma.lm_head.weight is table.weight
    assert compact.paligemma_with_expert.paligemma.language_model.embed_tokens.padding_idx == 1
    assert list(compact.buffers()) == []
    with pytest.raises(ValueError, match="fixed training prompt bank"):
        lookup.prompt(["95"], device)
    with pytest.raises(ValueError, match="pretrained vocabulary"):
        lookup.prompt(["-1"], device)
    opts = [MasterWeightAdamW(net.parameters(), lr=0.003) for net in (dense, compact)]
    averages = [ModelEMA(net) for net in (dense, compact)]
    untouched = torch.ones(100, dtype=torch.bool, device=device)
    untouched[table.rows] = False
    for step in range(6):
        outputs = []
        for net, encoder in ((dense, inputs), (compact, lookup)):
            ids, _ = encoder.prompt(["31", "65" if step % 2 else "97"], device)
            result = net.paligemma_with_expert.paligemma.language_model.embed_tokens(ids)
            result.float().square().sum().backward()
            outputs.append(result)
        assert torch.equal(*outputs)
        grad = next(dense.parameters()).grad
        assert torch.equal(grad[table.rows], table.weight.grad)
        assert grad[untouched].count_nonzero() == 0
        for opt, average in zip(opts, averages, strict=True):
            opt.step()
            opt.zero_grad()
            average.update(0.999, fused=device == "cuda")
        if step in (2, 5):
            meta = {"fixed_pairing": True}
            saved = save_student(compact, tmp_path, "student", _norm_stats(), meta)
            saved_ema = save_ema(averages[1], compact, tmp_path, "ema", _norm_stats(), meta)
            current = state_dict_for_saving(compact)
            moving = state_dict_for_ema(averages[1], compact)
            for path, actual, expected in ((saved, current, state_dict_for_saving(dense)),
                                           (saved_ema, moving, state_dict_for_ema(averages[0], dense))):
                loaded = safetensors.torch.load_file(str(path / "model.safetensors"))
                assert len(loaded) == 2
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(loaded, expected, rtol=0, atol=0)
                _prompt_model().load_state_dict(loaded, strict=True)


def test_compact_embedding_falls_back_for_open_prompts_or_effective_decay():
    model = _prompt_model()
    for discrete_state, decay in ((True, 1e-10), (False, 0.1)):
        inputs = Inputs(norm_stats={}, discrete_state=discrete_state)
        assert compact_prompt_embeddings(model, inputs, {"a": ["b"]}, max_lr=0.1, weight_decay=decay) is inputs
    assert not hasattr(model, "_training_vocabulary")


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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_bounded_master_gradients_preserve_adam_state_and_skip_missing_grads(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(81)
    reference = [nn.Parameter(torch.randn(n, device=device, dtype=torch.bfloat16))
                 for n in (9, 7, 1025, 5, 21, 12, 2)]
    candidate = [nn.Parameter(p.detach().clone()) for p in reference]
    full = MasterWeightAdamW(reference, lr=5e-5, shard=False)
    chunked = MasterWeightAdamW(candidate, lr=5e-5, shard=False, max_buffer_bytes=64)
    assert len(chunked._buckets) > 1
    for step in range(12):
        for i, (p, q) in enumerate(zip(reference, candidate, strict=True)):
            grad = torch.randn_like(p) if (i + step) % 3 else None
            p.grad = q.grad = grad
        for optimizer in (full, chunked):
            optimizer.param_groups[0]["lr"] = 5e-5 * (step + 1) / 12
            optimizer.step()
            assert all(master.grad is None for master in optimizer._masters)
        for p, q in zip(reference, candidate, strict=True):
            assert torch.equal(p, q)
        torch.testing.assert_close(full.state_dict(), chunked.state_dict(), rtol=0, atol=0)
    full.load_state_dict(chunked.state_dict())
    torch.testing.assert_close(full.state_dict(), chunked.state_dict(), rtol=0, atol=0)


def _compare_accumulation_buffers(model, rank):
    """Compare real no_sync accumulation with and without retained DDP views."""
    from aefd.train import _prepare_accumulation_buckets

    nets = [nn.parallel.DistributedDataParallel(copy.deepcopy(model), gradient_as_bucket_view=True)
            for _ in range(2)]
    opts = [MasterWeightAdamW(net.parameters(), lr=1e-3, max_buffer_bytes=64) for net in nets]
    rng = torch.Generator().manual_seed(300 + rank)
    for step in range(4):
        for micro in range(4):
            x = torch.randn(2, 16, generator=rng).bfloat16()
            for net in nets:
                with net.no_sync() if micro < 3 else contextlib.nullcontext():
                    (net(x).float().square().mean() / 4).backward()
        if step == 0:
            _prepare_accumulation_buckets(nets[1])
        for a, b in zip(nets[0].parameters(), nets[1].parameters(), strict=True):
            assert torch.equal(a.grad, b.grad)
        for i, opt in enumerate(opts):
            opt.step()
            opt.zero_grad(set_to_none=i == 0)
        torch.testing.assert_close(opts[0].state_dict(), opts[1].state_dict(), rtol=0, atol=0)
        for a, b in zip(nets[0].parameters(), nets[1].parameters(), strict=True):
            assert torch.equal(a, b)
            assert a.grad is None
            assert torch.count_nonzero(b.grad) == 0


def _compare_diagnostic_shards(rank, world):
    from aefd.diagnostics import PreparedPair, _paired_gradient_snapshot, paired_gradient_geometry

    torch.manual_seed(179)
    student = nn.Sequential(nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 32))
    for p in student.parameters():
        p.grad = torch.ones_like(p)
    shard = _paired_gradient_snapshot(student, world)
    all_keys = [None] * world
    dist.all_gather_object(all_keys, sorted(shard))
    assert all(all_keys)
    assert sorted(key for keys in all_keys for key in keys) == sorted(dict(student.named_parameters()))
    student.zero_grad()
    batches = [PreparedPair(x_t=torch.randn(3, 4, 32), u_t=torch.randn(3, 4, 32), time=torch.rand(3),
                            actions=torch.zeros(3, 4, 32), observation=torch.randn(6, 4, 32),
                            views=("clean", "perturbed")) for _ in range(world)]

    def predict(obs, x, time):
        return student(x + obs)

    for loss in ("msd", "mse"):
        kwargs = {"paired_loss": loss, "weight": 0.07, "device": "cpu"}
        expected = paired_gradient_geometry(student, predict, batches, world=1, **kwargs)
        actual = paired_gradient_geometry(student, predict, [batches[rank]], world=world, **kwargs)
        for key in ("grad_norm_fm", "grad_norm_sd_raw", "cosine", "ratio_sd_weighted_over_fm", "rows"):
            assert actual[key] == pytest.approx(expected[key], rel=1e-5, abs=1e-7)
        assert all(p.grad is None for p in student.parameters())


def _compare_flat_shards(model, rank, world):
    """Exercise accumulation, clipping, both collectives and the sharded EMA."""
    for reduce_scatter in (False, True):
        reference = copy.deepcopy(model)
        candidate = copy.deepcopy(model)
        flat = FlatShards(candidate.parameters(), reduce_scatter=reduce_scatter)
        opt = MasterWeightAdamW(candidate.parameters(), lr=0.003, flat_shards=flat, max_buffer_bytes=64)
        expected_opt = MasterWeightAdamW(reference.parameters(), lr=0.003, shard=False)
        full = ModelEMA(reference)
        shard = ModelEMA(candidate, shard=True)
        g = torch.Generator().manual_seed(4 + rank)
        for step in range(5):
            for _ in range(3):
                x = torch.randn(4, 16, generator=g).bfloat16()
                for net in (candidate, reference):
                    net(x).float().square().mean().backward()
            for p in reference.parameters():
                dist.all_reduce(p.grad.div_(world))
            if reduce_scatter:
                flat.average_gradients()
                actual_norm = flat.clip_grad_norm(0.2)
            else:
                for p in candidate.parameters():
                    dist.all_reduce(p.grad.div_(world))
                actual_norm = clip_grad_norm_fp32(candidate.parameters(), 0.2)
            assert actual_norm == clip_grad_norm_fp32(reference.parameters(), 0.2)
            for i, (p, q) in enumerate(zip(candidate.parameters(), reference.parameters(), strict=True)):
                if flat.owners[i] == rank:
                    assert torch.equal(p.grad, q.grad)
            drop = step % 2 == 1
            for o in (opt, expected_opt):
                o.step()
                o.zero_grad(set_to_none=drop)
            if reduce_scatter:
                assert (flat.grads is None) == drop
                assert all((p.grad is None) == drop for p in candidate.parameters())
                if not drop:
                    assert flat.grads.count_nonzero() == 0
            if step == 2 and reduce_scatter:
                candidate.zero_grad(set_to_none=True)
                flat.reset_gradients()
            for p, q in zip(candidate.parameters(), reference.parameters(), strict=True):
                assert torch.equal(p, q)
            shard.update(0.95)
            full.update(0.95)
            for i, average in zip(opt._owned_indices, shard.shadow, strict=True):
                assert torch.equal(full.shadow[i], average)
    missing = copy.deepcopy(model)
    missing.zero_grad()
    with pytest.raises(RuntimeError, match="every trainable parameter"):
        FlatShards(missing.parameters(), reduce_scatter=True).average_gradients()


def _distributed_worker(rank: int, world: int, out_dir: str) -> None:
    store = (Path(out_dir) / "gloo_store").as_uri()
    dist.init_process_group(backend="gloo", rank=rank, world_size=world, init_method=store)
    try:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(16, 12), nn.LayerNorm(12), nn.Linear(12, 8)).to(torch.bfloat16)
        opt = MasterWeightAdamW(model.parameters(), lr=5e-5, betas=(0.9, 0.95), eps=1e-8,
                                weight_decay=1e-10, fused=False, shard=True, max_buffer_bytes=64)
        full = ModelEMA(model)
        shard = ModelEMA(model, shard=True)
        assert shard.world == world
        assert shard.keys == [full.keys[i] for i in opt._owned_indices]
        assert 0 < len(shard.keys) < len(full.keys)
        with pytest.raises(ValueError, match="teacher"):
            shard.copy_into(model)
        with pytest.raises(ValueError, match="teacher"):
            shard.update(0.9, reference=model)
        for step in range(40):
            # Identical gradients across ranks (simulating post-DDP all-reduce)
            g_rng = torch.Generator().manual_seed(100 + step)
            for p in model.parameters():
                p.grad = torch.randn(p.shape, generator=g_rng, dtype=torch.float32).to(torch.bfloat16)
            for group in opt.param_groups:
                group["lr"] = 5e-5 * (step + 1) / 40
            opt.step()
            opt.zero_grad(set_to_none=True)
            full.update(0.9)
            shard.update(0.9)
            if step in (8, 39):
                for i, average in zip(opt._owned_indices, shard.shadow, strict=True):
                    assert torch.equal(full.shadow[i], average)
                state = state_dict_for_ema(shard, model)
                if rank == 0:
                    expected = state_dict_for_ema(full, model)
                    assert state.keys() == expected.keys()
                    assert all(torch.equal(v, expected[k]) for k, v in state.items())
                else:
                    assert state is None
        assert shard.updates == full.updates == 40
        saved = save_ema(shard, model, Path(out_dir), "ema", _norm_stats(), {"fixed_pairing": True})
        if rank == 0:
            loaded = safetensors.torch.load_file(str(saved / "model.safetensors"))
            torch.testing.assert_close(loaded, state_dict_for_ema(full, model), rtol=0, atol=0)
        else:
            assert saved is None
        torch.save([p.detach().cpu().clone() for p in model.parameters()], os.path.join(out_dir, f"rank_{rank}.pt"))
        _compare_accumulation_buffers(model, rank)
        _compare_flat_shards(model, rank, world)
        _compare_diagnostic_shards(rank, world)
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


def _norm_stats():
    return {
        key: _normalize.NormStats(mean=np.zeros(n), std=np.ones(n), q01=-np.ones(n), q99=np.ones(n))
        for key, n in (("state", 8), ("actions", 7))
    }


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_streamed_safetensors_roundtrips_ties_buffers_and_chunk_boundaries(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    student = nn.Module()
    student.embed = nn.Embedding(17, 8, device=device, dtype=torch.bfloat16)
    student.head = nn.Linear(8, 17, bias=False, device=device, dtype=torch.bfloat16)
    student.head.weight = student.embed.weight
    student.frozen = nn.Parameter(torch.arange(13, device=device).float(), requires_grad=False)
    student.register_buffer("counter", torch.tensor(8, device=device))
    student.register_buffer("mask", torch.tensor([True, False, False], device=device))
    student.register_buffer("rotation", torch.arange(30, device=device).view(6, 5).T.double())
    student.register_buffer("empty", torch.empty(0, 3, device=device))
    ema = ModelEMA(student)
    with torch.no_grad():
        student.embed.weight.add_(1)
    ema.update(0.75)
    path = tmp_path / "test.safetensors"
    _stream_weights(path, student, ema.iter_checkpoint_shadows(student), chunk_bytes=14)
    with safetensors.safe_open(str(path), framework="pt") as fp:
        assert fp.metadata() == {"format": "pt"}
    loaded = safetensors.torch.load_file(str(path))
    assert loaded["embed.weight"].data_ptr() != loaded["head.weight"].data_ptr()
    assert not torch.equal(loaded["head.weight"], student.head.weight.cpu())
    torch.testing.assert_close(loaded, state_dict_for_ema(ema, student), rtol=0, atol=0)


@pytest.mark.parametrize("paired", [False, True])
def test_save_ema_writes_evaluable_checkpoint_with_ema_weights(tmp_path, paired):
    torch.manual_seed(1)
    student = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2)).to(torch.bfloat16)
    ema = ModelEMA(student)
    with torch.no_grad():
        for p in student.parameters():
            p.add_(2.0)
    ema.update(0.9)

    meta = {"objective": "sd", "step": 100, "fixed_pairing": paired,
            "input_contract": {"discrete_state": False, "action_horizon": 10}}
    raw = save_student(student, tmp_path, "final", _norm_stats(), meta)
    torch.testing.assert_close(safetensors.torch.load_file(str(raw / "model.safetensors")),
                               student.state_dict(), rtol=0, atol=0)
    ckpt = save_ema(ema, student, tmp_path, "final_ema", _norm_stats(), meta)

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
