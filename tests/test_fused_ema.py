"""Standalone tensor math, including a frozen tensor and a tied parameter. No training."""
import copy

import pytest
import torch
from torch import nn

from aefd.ema import ModelEMA


class Weights(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.first = nn.Parameter(torch.randn((1025, 17), dtype=torch.bfloat16, device=device))
        self.tied = self.first
        self.bias = nn.Parameter(torch.randn(103, dtype=torch.bfloat16, device=device))
        self.unused = nn.Parameter(torch.randn(7, dtype=torch.bfloat16, device=device), requires_grad=False)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("decay", [0.999, 0.9995, 0.5])
@torch.no_grad()
def test_fused_ema_matches_every_fp32_and_bf16_entry(device, decay):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(799)
    model = Weights(device)
    reference = copy.deepcopy(model).requires_grad_(False)
    compared = copy.deepcopy(reference)
    old, new, deployment = ModelEMA(model), ModelEMA(model), ModelEMA(model)
    if device == "cuda":
        pytest.importorskip("triton")
        if torch.version.cuda is None or torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("Fused BF16 EMA requires a CUDA device with compute capability 8 or newer")
    for i in range(16):
        model.first.normal_()
        model.bias.normal_()
        model.unused.zero_()
        old.update(decay)
        old.copy_into(reference)
        new.update(decay, reference=compared, fused=device == "cuda")
        deployment.update(decay, fused=device == "cuda")
        assert old.updates == new.updates == deployment.updates == i + 1
        assert old.keys == new.keys
        assert compared.tied is compared.first
        for expected, actual, average in zip(old.shadow, new.shadow, deployment.shadow, strict=True):
            assert torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))
            assert torch.equal(expected.view(torch.uint8), average.view(torch.uint8))
        for expected, actual in zip(reference.parameters(), compared.parameters(), strict=True):
            assert torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@torch.no_grad()
def test_fused_ema_rejects_bad_layout_before_writing():
    pytest.importorskip("triton")
    from aefd.ema_fused import average_and_copy

    source = [torch.randn(42, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    shadow = [s.float() for s in source]
    target = [torch.zeros_like(source[0]), source[1]]
    with pytest.raises(ValueError, match="distinct"):
        average_and_copy(source, shadow, target, 0.999)
    assert torch.count_nonzero(target[0]) == 0
    assert torch.equal(shadow[0], source[0].float())
