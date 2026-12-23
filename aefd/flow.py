"""π0.5 velocity prediction and ten-step policy inference for two valid cameras."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, create_sinusoidal_pos_embedding, make_att_2d_masks
from transformers.models.gemma import modeling_gemma

from aefd.packed_attention import block_offsets, packed_attention


class Observation(NamedTuple):
    pixels: torch.Tensor  # [B, 2, 3, 224, 224], agentview then wrist
    tokens: torch.Tensor
    mask: torch.Tensor


def embed_prefix(model, obs: Observation, *, evaluation=False):
    """Train with a fused vision batch. Preserve OpenPI's per-camera BF16 rounding during rollouts."""
    tower = model.paligemma_with_expert
    if evaluation:
        vision = torch.cat([tower.embed_image(view) for view in obs.pixels.unbind(1)], dim=1)
    else:
        encoded = tower.embed_image(obs.pixels.flatten(0, 1))
        vision = encoded.unflatten(0, (len(obs.pixels), 2)).flatten(1, 2)
    language = tower.embed_language_tokens(obs.tokens)
    embeddings = torch.cat((vision, language * math.sqrt(language.shape[-1])), dim=1)
    valid = torch.ones(vision.shape[:2], dtype=torch.bool, device=vision.device)
    return embeddings, torch.cat((valid, obs.mask), dim=1)


def _joint_layers(model, prefix, valid, suffix, condition):
    """Run each VLM/expert pair once with separate prefix and action attention blocks."""
    pali = model.paligemma_with_expert.paligemma
    expert = model.paligemma_with_expert.gemma_expert.model
    towers = (pali.language_model, expert)
    batch, prefix_len = valid.shape
    suffix_len = suffix.shape[1]
    positions = torch.nn.functional.pad(valid, (0, suffix_len), value=True).cumsum(dim=1) - 1
    cos, sin = pali.language_model.rotary_emb(prefix, positions)
    offsets = block_offsets(valid, suffix_len)
    last = len(towers[0].layers) - 1

    def layer_pair(index, pair, cond):
        layers = (towers[0].layers[index], towers[1].layers[index])
        queries, keys, values, gates = [], [], [], []
        for layer, hidden, c in zip(layers, pair, (None, cond), strict=True):
            x, gate = layer.input_layernorm(hidden, cond=c)
            gates.append(gate)
            attn = layer.self_attn
            shape = (batch, x.shape[1], -1, attn.head_dim)
            queries.append(attn.q_proj(x).view(shape))
            keys.append(attn.k_proj(x).view(shape))
            values.append(attn.v_proj(x).view(shape))
        query, key = modeling_gemma.apply_rotary_pos_emb(
            torch.cat(queries, 1), torch.cat(keys, 1), cos, sin, unsqueeze_dim=2
        )
        attended = packed_attention(query, key, torch.cat(values, 1), offsets, prefix_len, layers[0].self_attn.scaling)
        chunks = attended.flatten(2).split((prefix_len, suffix_len), dim=1)
        outputs = []
        for side, layer in enumerate(layers):
            # The action head never reads the final VLM residual or MLP.
            if side == 0 and index == last:
                outputs.append(pair[side])
                continue
            # Strided chunks dispatch different BF16 matmuls for frozen and trainable weights.
            update = layer.self_attn.o_proj(chunks[side].contiguous())
            residual = modeling_gemma._gated_residual(pair[side], update, gates[side])
            x, gate = layer.post_attention_layernorm(residual, cond=cond if side else None)
            outputs.append(
                modeling_gemma._gated_residual(residual, layer.mlp(x.to(layer.mlp.up_proj.weight.dtype)), gate)
            )
        return tuple(outputs)

    hidden = (prefix, suffix)
    for index in range(last + 1):
        hidden = layer_pair(index, hidden, condition)
    return expert.norm(hidden[1], cond=condition)[0]


def velocity(model: PI0Pytorch, obs: Observation, x_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    """Evaluate the vector field at exactly one shared flow coordinate per row."""
    prefix, valid = embed_prefix(model, obs)
    dtype = model.action_in_proj.weight.dtype
    # π0.5 only needs the action projection and AdaRMS conditioning. Constructing
    # OpenPI's two unused suffix masks from Python lists would break CUDA graph capture.
    suffix = model.action_in_proj(x_t.to(dtype))
    phase = create_sinusoidal_pos_embedding(time.to(dtype), suffix.shape[-1], 4e-3, 4.0, time.device)
    hidden = torch.nn.functional.silu(model.time_mlp_in(phase.to(dtype)))
    condition = torch.nn.functional.silu(model.time_mlp_out(hidden))
    out = _joint_layers(model, prefix.to(dtype), valid, suffix, condition)
    return model.action_out_proj(out).float()


def denoise_step(
    model: PI0Pytorch, prefix_pad_masks, past_key_values, x_t: torch.Tensor, timestep: torch.Tensor
) -> torch.Tensor:
    """Keep the Euler recurrence in FP32 and the action head in BF16."""
    action_dtype = model.action_in_proj.weight.dtype
    suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = model.embed_suffix(
        None, x_t.to(dtype=action_dtype), timestep.to(dtype=action_dtype)
    )
    return decode_suffix(
        model, prefix_pad_masks, past_key_values, suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond
    )


def decode_suffix(
    model: PI0Pytorch, prefix_pad_masks, past_key_values, suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond
):
    """Decode one embedded action chunk, with the sampler's exact masks and positions."""
    suffix_len = suffix_pad_masks.shape[1]
    batch_size = prefix_pad_masks.shape[0]
    prefix_len = prefix_pad_masks.shape[1]
    prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
    full_att_2d_masks = torch.cat([prefix_pad_2d_masks, make_att_2d_masks(suffix_pad_masks, suffix_att_masks)], dim=2)
    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
    position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

    outputs_embeds, _ = model.paligemma_with_expert.forward(
        attention_mask=model._prepare_attention_masks_4d(full_att_2d_masks),
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=[None, suffix_embs],
        use_cache=False,
        adarms_cond=[None, adarms_cond],
    )
    suffix_out = outputs_embeds[1][:, -model.config.action_horizon :]
    return model.action_out_proj(suffix_out.to(dtype=model.action_out_proj.weight.dtype)).to(dtype=torch.float32)


@torch.inference_mode()
def prefix_cache(model: PI0Pytorch, prefix_embs, prefix_pad_masks, prefix_att_masks):
    """Build the sampler's prefix KV cache for reuse at arbitrary inference flow states."""
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks).to(prefix_embs.dtype)
    _, past_key_values = model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )
    return past_key_values


def euler_steps(num_steps: int, device):
    """Share the original FP32 recurrence between eager sampling and graph capture."""
    dt = torch.full((), -1.0 / num_steps, dtype=torch.float32, device=device)
    time = torch.ones((), dtype=torch.float32, device=device)
    for _ in range(num_steps):
        yield time, dt
        time = time + dt


@torch.inference_mode()
def sample_actions(model: PI0Pytorch, obs: Observation, noise: torch.Tensor) -> torch.Tensor:
    prefix, valid = embed_prefix(model, obs, evaluation=True)
    cache = prefix_cache(model, prefix, valid, torch.zeros_like(valid))
    x = noise
    for t, dt in euler_steps(10, noise.device):
        x = x + dt * denoise_step(model, valid, cache, x, t.expand(len(x)))
    return x
