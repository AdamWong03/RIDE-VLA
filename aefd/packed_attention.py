"""Variable-length FlashAttention for pi0.5's two bidirectional blocks.

Only the fixed training protocol supplies this layout. Image tokens are all
valid, text is right-padded, and every action can see the whole valid prefix
and every other action. The model's rotary positions are applied before packing.
"""
from __future__ import annotations

import torch


class _FlashAttention(torch.autograd.Function):
    """PyTorch 2.7.1's variable-length CUDA kernels, with no dropout or causal mask."""

    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, max_q, max_k, scale):
        out, lse, rng, unused, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_q, cu_k, max_q, max_k, 0.0, False, False, scale=scale)
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k, rng, unused)
        ctx.max_q, ctx.max_k, ctx.scale = max_q, max_k, scale
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, lse, cu_q, cu_k, rng, unused = ctx.saved_tensors
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad.contiguous(), q, k, v, out, lse, cu_q, cu_k, ctx.max_q, ctx.max_k,
            0.0, False, rng, unused, scale=ctx.scale)
        return dq, dk, dv, None, None, None, None, None


def block_offsets(prefix_mask, suffix_length):
    """Three sequences per observation, with static storage and GPU-resident lengths."""
    batch, prefix = prefix_mask.shape
    length = prefix_mask.sum(dim=1, dtype=torch.int32)
    rows = torch.arange(batch + 1, dtype=torch.int32, device=prefix_mask.device)

    def offsets(stride, boundary):
        start = rows * stride
        groups = torch.stack((start[:-1], start[:-1] + length, start[:-1] + boundary), dim=1)
        return torch.cat((groups.flatten(), start[-1:]))

    return offsets(prefix + suffix_length, prefix), offsets(2 * prefix + suffix_length, 2 * prefix - length)


def packed_attention(query, key, value, offsets, prefix, scale):
    """All inputs are [batch, tokens, heads, width]. Keep grouped KV heads.

    Queries are [valid | pad | action]. Concatenating a reversed prefix puts
    both copies of padding together. Keys and values then split naturally as
    [valid | pad + pad | reversed valid + action]. Padding only talks to
    padding and never contributes to the action loss. Backward adds the two
    contributions to each prefix KV through the ordinary cat/flip operations.
    """
    def pack(x):
        p = x[:, :prefix]
        return torch.cat((p, p.flip(1), x[:, prefix:]), dim=1).flatten(0, 1)

    cu_q, cu_k = offsets
    total = query.shape[1]
    out = _FlashAttention.apply(query.flatten(0, 1), pack(key), pack(value), cu_q, cu_k,
                                max(prefix, total - prefix), max(total, 2 * prefix), scale)
    return out.view_as(query)


def flow_block_offsets(prefix_mask, suffix_length, samples):
    """Build static-storage sequence boundaries for K independent flow samples.

    Each observation has one bidirectional prefix and K bidirectional action
    blocks. A separate, empty query range consumes each block's trailing text
    padding. Lengths stay on-device even when different prompts share a batch.
    """
    batch, prefix = prefix_mask.shape
    valid = prefix_mask.sum(dim=1, dtype=torch.int32)
    rows = torch.arange(batch, dtype=torch.int32, device=prefix_mask.device)

    def offsets(*, keys):
        stride = suffix_length + (prefix if keys else 0)
        width = prefix + samples * stride
        start = rows * width
        groups = [start, start + valid]
        for k in range(samples):
            action = start + prefix + k * stride
            end = action + suffix_length
            groups.extend((action, end + valid if keys else end))
        tail = torch.full((1,), batch * width, dtype=torch.int32, device=rows.device)
        return torch.cat((torch.stack(groups, dim=1).flatten(), tail))

    return offsets(keys=False), offsets(keys=True)


def packed_flow_attention(query, key, value, offsets, prefix, scale, samples):
    """One FlashAttention call for the prefix and all K independent action blocks.

    Q order is [prefix, suffix_0, ...]. K/V order is [prefix, suffix_0, prefix,
    suffix_1, prefix, ...]. Each suffix sees its own actions and just the valid
    prefix. RoPE is applied before packing. Autograd sums all prefix gradients.
    """
    def pack(x):
        p = x[:, :prefix]
        parts = [p]
        for suffix in x[:, prefix:].chunk(samples, dim=1):
            parts.extend((suffix, p))
        return torch.cat(parts, dim=1).flatten(0, 1)

    suffix_length = (query.shape[1] - prefix) // samples
    out = _FlashAttention.apply(query.flatten(0, 1), pack(key), pack(value), *offsets,
                                max(prefix, suffix_length), prefix + suffix_length, scale)
    return out.view_as(query)
