"""The fixed-pair FlashAttention path has the same visible tokens as pi0.5."""
from __future__ import annotations

import pytest
import torch
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

from aefd.packed_attention import block_offsets, flow_block_offsets, packed_attention, packed_flow_attention


def test_block_offsets_with_mixed_padding_and_exactly_full_rows():
    mask = torch.arange(8) < torch.tensor([6, 8, 5])[:, None]
    q, k = block_offsets(mask, 3)
    assert q.dtype == k.dtype == torch.int32
    assert q.diff().tolist() == [6, 2, 3, 8, 0, 3, 5, 3, 3]
    assert k.diff().tolist() == [6, 4, 9, 8, 0, 11, 5, 6, 8]
    assert q[-1] == 3 * (8 + 3)
    assert k[-1] == 3 * (16 + 3)


def test_two_flow_samples_have_independent_offsets():
    mask = torch.arange(8) < torch.tensor([6, 8])[:, None]
    q, k = flow_block_offsets(mask, 3, 2)
    assert q.dtype == k.dtype == torch.int32
    assert q.diff().tolist() == [6, 2, 3, 0, 3, 0, 8, 0, 3, 0, 3, 0]
    assert k.diff().tolist() == [6, 2, 9, 2, 9, 2, 8, 0, 11, 0, 11, 0]


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8
                    or not torch.backends.cuda.is_flash_attention_available(), reason="requires CUDA FlashAttention")
@pytest.mark.parametrize(("prefix", "suffix", "heads", "width"), [(288, 10, 8, 256), (32, 3, 2, 32)])
@pytest.mark.parametrize("samples", [1, 2])
def test_packed_prefix_and_action_outputs_and_gradients_match_masked_attention(prefix, suffix, heads, width, samples):
    generator = torch.Generator(device="cuda").manual_seed(91)
    lengths = torch.tensor([prefix - 12, prefix, prefix - 1], device="cuda")
    mask = torch.arange(prefix, device="cuda") < lengths[:, None]
    valid = torch.nn.functional.pad(mask, (0, samples * suffix), value=True)
    blocks = torch.zeros_like(valid)
    blocks[:, prefix] = True
    visible = make_att_2d_masks(valid, blocks)
    if samples == 2:
        visible[:, prefix:prefix + suffix, prefix + suffix:] = False
        visible[:, prefix + suffix:, prefix:prefix + suffix] = False
    shape = (len(lengths), prefix + samples * suffix)
    q, k, v = [torch.randn(*shape, h, width, device="cuda", generator=generator,
                           dtype=torch.bfloat16, requires_grad=True) for h in (heads, 1, 1)]
    scale = 0.8 * width ** -0.5

    def attention(q, k, v):
        if samples == 1:
            return packed_attention(q, k, v, block_offsets(mask, suffix), prefix, scale)
        offsets = flow_block_offsets(mask, suffix, samples)
        return packed_flow_attention(q, k, v, offsets, prefix, scale, samples)

    actual = attention(q, k, v)
    # Compute the reference in float32 and include a fully padded query row.
    score = q.float().transpose(1, 2) @ k.float().transpose(1, 2).transpose(2, 3) * scale
    score = score.masked_fill(~visible[:, None], -2.38e38)
    expected = (score.softmax(-1) @ v.float().transpose(1, 2)).transpose(1, 2)
    upstream = torch.randn(*q.shape, device="cuda", generator=generator, dtype=q.dtype)
    upstream *= valid[:, :, None, None]
    grads = torch.autograd.grad(actual, (q, k, v), upstream)
    reference_grads = torch.autograd.grad(expected, (q, k, v), upstream.float())
    for x, y in zip((actual[valid], *grads), (expected[valid], *reference_grads), strict=True):
        assert torch.isfinite(x).all()
        assert (x.float() - y.float()).norm() < 0.012 * y.float().norm()
    for g in grads:
        assert g[~valid].count_nonzero() == 0
    # The last action block cannot affect the prefix or any other action block.
    with torch.no_grad():
        k[:, -suffix:] += 10
        v[:, -suffix:] -= 10
        changed = attention(q, k, v)
    assert torch.equal(changed[:, :-suffix], actual[:, :-suffix])
    assert not torch.equal(changed[:, -suffix:], actual[:, -suffix:])
