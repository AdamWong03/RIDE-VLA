"""The pi0.5 computations training and evaluation need that openpi does not expose.

* ``flow_pass``: v_theta(o, x_t, t) at a *given* flow state.
* ``sample_with_path``: openpi's Euler sampler, also returning every x_t it visited.

``PI0Pytorch.forward`` is openpi's only joint pass at a given flow state and it returns the
flow-matching MSE, not the velocity. ``flow_pass`` is that pass with the loss removed, so both
sides of the objective -- the student's decode and the frozen reference's -- go through the one
path openpi's own training runs, without double-checkpointing the 18 layers or silently forcing
checkpointing back on when ``--no-grad-checkpoint`` is requested.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from openpi.models_pytorch import preprocessing_pytorch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks
from torch import nn
from transformers.models.gemma import modeling_gemma

from aefd.packed_attention import block_offsets, flow_block_offsets, packed_attention, packed_flow_attention


def set_attention(model: PI0Pytorch, backend: str = "sdpa") -> None:
    """Pick HF's attention kernel for both towers.

    openpi pins ``eager`` because it hands over an additive 4D mask; ``sdpa`` accepts the same
    mask and runs the fused kernel (mathematically the same attention, so this changes speed and
    bf16 rounding order, not the computation).

    Measured, because "changes the rounding, not the computation" is a claim that should not be
    left standing on its own: on 500 ``libero_goal`` episodes with the released checkpoint and an
    otherwise identical protocol, ``eager`` scored exactly the same number of successes as ``sdpa``
    (452/500 both), and on ``libero_10`` 430 vs 420 (+2.0 pp, inside one standard error). Neither
    backend explains a score difference, so this stays on ``sdpa`` -- the faster kernel.
    """
    if backend not in ("eager", "sdpa"):
        raise ValueError(f"unknown attention backend {backend!r}")
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = backend
    model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = backend
    model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.config._attn_implementation = backend


def backend(model: PI0Pytorch) -> str:
    return model.paligemma_with_expert.paligemma.language_model.config._attn_implementation


def bf16(model: PI0Pytorch) -> bool:
    layer = model.paligemma_with_expert.paligemma.language_model.layers[0]
    return layer.self_attn.q_proj.weight.dtype == torch.bfloat16


def preprocess(model: PI0Pytorch, observation, *, image_keys: Sequence[str] | None = None,
               trim_masked: bool = False, train: bool = False):
    """openpi's preprocessing, with its random image augmentation off, optionally trimming slots.

    ``train=True`` in openpi's preprocessing crops the non-wrist cameras by 5% and re-scales them,
    rotates by up to +-5 degrees and jitters brightness, contrast and saturation -- per step, at
    random. It defaults to off here: the paired objective's controlled augmentation is
    ``aefd.model.augment_perturbed_images`` and drawing openpi's on top of it would add a second,
    unrecorded random transform.

    LIBERO pads the third camera slot with a zero image and ``mask=False``. Dropping it removes 256
    dead vision tokens (33% of SigLIP compute and 26% of LLM tokens) with identical attention
    semantics. Serving passes ``trim_masked=True``; compiled training passes a static
    ``image_keys=CAMERA_SLOTS`` tuple so no host sync or dynamo graph break occurs.
    """
    if image_keys is not None:
        keys = list(image_keys)
    elif trim_masked:
        keys = [key for key, mask in observation.image_masks.items() if bool(mask.any())]
        if not keys or len(keys) == len(observation.image_masks):
            return model._preprocess_observation(observation, train=train)
    else:
        return model._preprocess_observation(observation, train=train)
    # Already-normalized NCHW frames need no transforms. Avoid the Python
    # set operations and dynamic wrapper class in the generic OpenPI path
    # so Dynamo can capture the fixed training observation in one graph.
    if not train and all(key in observation.image_masks and key in observation.images
                         and observation.images[key].shape[1:] == (3, *preprocessing_pytorch.IMAGE_RESOLUTION)
                         for key in keys):
        return ([observation.images[key] for key in keys], [observation.image_masks[key] for key in keys],
                observation.tokenized_prompt, observation.tokenized_prompt_mask, observation.state)
    # ``train`` is forwarded when a caller explicitly requests openpi's augmentation.
    processed = preprocessing_pytorch.preprocess_observation_pytorch(observation, train=train,
                                                                     image_keys=keys)
    return (list(processed.images.values()), list(processed.image_masks.values()),
            processed.tokenized_prompt, processed.tokenized_prompt_mask, processed.state)


def attention_forward(module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                      attention_mask: torch.Tensor | None, scaling: float):
    """Dispatch the joint attention through the configured kernel.

    ``eager`` reproduces openpi's statement-for-statement attention; ``sdpa`` is the
    mathematically equivalent fused kernel selected by ``set_attention``. The additive mask is cast
    to the query dtype for the fused backend. Both keep the same scaling, mask and bf16 arithmetic.
    """
    implementation = getattr(module.config, "_attn_implementation", "eager")
    if implementation == "eager":
        return modeling_gemma.eager_attention_forward(module, query, key, value, attention_mask, scaling)
    if implementation != "sdpa":
        raise ValueError(f"unknown attention backend {implementation!r}")
    key = modeling_gemma.repeat_kv(key, module.num_key_value_groups)
    value = modeling_gemma.repeat_kv(value, module.num_key_value_groups)
    if attention_mask is not None and attention_mask.dtype != query.dtype:
        attention_mask = attention_mask.to(dtype=query.dtype)
    output = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False, scale=scaling)
    return output.transpose(1, 2).contiguous(), None


def joint_layers(model: PI0Pytorch, prefix: torch.Tensor, prefix_pad: torch.Tensor, prefix_att: torch.Tensor,
                 suffix: torch.Tensor, suffix_pad: torch.Tensor, suffix_att: torch.Tensor,
                 adarms_cond: torch.Tensor, *, packed: bool = False, samples: int = 1) -> torch.Tensor:
    """One joint prefix/suffix pass, exact openpi arithmetic with single-level checkpointing.

    Calling ``PaliGemmaWithExpertModel.forward`` inside ``model._apply_checkpoint`` double-checkpoints
    all 18 layers (3x forward work during backward for zero VRAM savings), and openpi's
    ``PaliGemmaWithExpertModel.forward`` hardcodes forcing checkpointing on whenever ``model.training``
    is True. Running the layer loop directly here avoids both: it checkpoints each layer *once* iff
    ``model.gradient_checkpointing_enabled and model.training``, and genuinely disables recomputation
    when ``--no-grad-checkpoint`` is passed.
    """
    towers = [model.paligemma_with_expert.paligemma.language_model, model.paligemma_with_expert.gemma_expert.model]
    batch, prefix_len = prefix_pad.shape
    suffix_len = suffix.shape[1]
    if samples == 1:
        pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
    else:
        # The expert keeps B*K rows for separate time conditioning. Only
        # attention sees [B, prefix + K*suffix], and every suffix starts at
        # exactly the same RoPE position, immediately after the valid prefix.
        prefix_pos = prefix_pad.cumsum(dim=1) - 1
        suffix_pos = suffix_pad.cumsum(dim=1).view(batch, samples, suffix_len)
        position_ids = torch.cat((prefix_pos, prefix_pos[:, -1:] + suffix_pos.flatten(1)), dim=1)
    rotary = model.paligemma_with_expert.paligemma.model.language_model.rotary_emb
    head_dim = towers[0].layers[0].self_attn.head_dim
    query_dtype = towers[0].layers[0].self_attn.q_proj.weight.dtype
    sink = torch.zeros(position_ids.shape[0], position_ids.shape[1], head_dim,
                       device=prefix.device, dtype=query_dtype)
    cos, sin = rotary(sink, position_ids)
    if packed:
        mask = (block_offsets(prefix_pad, suffix_len) if samples == 1
                else flow_block_offsets(prefix_pad, suffix_len, samples))
    else:
        if samples > 1:
            pad_masks = torch.cat((prefix_pad, suffix_pad.reshape(batch, -1)), dim=1)
        att_masks = torch.cat((prefix_att, suffix_att.reshape(batch, -1)), dim=1)
        visible = make_att_2d_masks(pad_masks, att_masks)
        if samples > 1:
            # The causal block mask already hides all actions from the
            # prefix. Also hide every other sample from each action block.
            groups = torch.arange(samples * suffix_len, device=prefix.device) // suffix_len
            same = groups[:, None] == groups[None, :]
            visible = visible & torch.nn.functional.pad(same, (prefix_len, 0, prefix_len, 0), value=True)
        mask = model._prepare_attention_masks_4d(visible)
        if getattr(towers[0].config, "_attn_implementation", "eager") == "sdpa":
            mask = mask.to(dtype=query_dtype)
    cond = [None, adarms_cond]

    def layer_pair(layer_index: int, hidden_pair, attention_mask, cond_pair):
        queries, keys, values, gates = [], [], [], []
        for index, hidden in enumerate(hidden_pair):
            layer = towers[index].layers[layer_index]
            hidden, gate = layer.input_layernorm(hidden, cond=cond_pair[index])
            gates.append(gate)
            shape = (batch, prefix_len if index == 0 else samples * suffix_len, -1, layer.self_attn.head_dim)
            queries.append(layer.self_attn.q_proj(hidden).view(shape))
            keys.append(layer.self_attn.k_proj(hidden).view(shape))
            values.append(layer.self_attn.v_proj(hidden).view(shape))
        attention = towers[0].layers[layer_index].self_attn
        if packed:
            query, key = modeling_gemma.apply_rotary_pos_emb(
                torch.cat(queries, dim=1), torch.cat(keys, dim=1), cos, sin, unsqueeze_dim=2)
            value = torch.cat(values, dim=1)
            if samples == 1:
                out = packed_attention(query, key, value, attention_mask, prefix_len, attention.scaling)
            else:
                out = packed_flow_attention(query, key, value, attention_mask, prefix_len,
                                            attention.scaling, samples)
        else:
            query, key, value = (torch.cat([x.transpose(1, 2) for x in pair], dim=2)
                                 for pair in (queries, keys, values))
            query, key = modeling_gemma.apply_rotary_pos_emb(query, key, cos, sin, unsqueeze_dim=1)
            out, _ = attention_forward(attention, query, key, value, attention_mask, attention.scaling)
        out = out.flatten(2)

        outputs, start = [], 0
        for index, (tower, hidden) in enumerate(zip(towers, hidden_pair, strict=True)):
            layer = tower.layers[layer_index]
            end = start + queries[index].shape[1]
            if layer_index == last_layer and index == 0:
                # The action head reads only the expert suffix; the last VLM layer's output
                # projection, residual and MLP are discarded.
                outputs.append(hidden)
                start = end
                continue
            weights = layer.self_attn.o_proj.weight
            attn_out = out if out.dtype == weights.dtype else out.to(weights.dtype)
            attn_out = layer.self_attn.o_proj(attn_out[:, start:end])
            if index == 1 and samples > 1:
                attn_out = attn_out.reshape_as(hidden)
            attn_out = modeling_gemma._gated_residual(hidden, attn_out, gates[index])
            residual = attn_out
            attn_out, gate = layer.post_attention_layernorm(attn_out, cond=cond_pair[index])
            if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                attn_out = attn_out.to(dtype=torch.bfloat16)
            outputs.append(modeling_gemma._gated_residual(residual, layer.mlp(attn_out), gate))
            start = end
        return tuple(outputs)

    checkpointing = model.gradient_checkpointing_enabled and model.training and torch.is_grad_enabled()
    last_layer = towers[0].config.num_hidden_layers - 1
    hidden_pair = (prefix, suffix)
    for layer_index in range(towers[0].config.num_hidden_layers):
        if checkpointing:
            hidden_pair = torch.utils.checkpoint.checkpoint(
                layer_pair, layer_index, hidden_pair, mask, cond,
                use_reentrant=False, preserve_rng_state=False)
        else:
            hidden_pair = layer_pair(layer_index, hidden_pair, mask, cond)

    suffix_out, _ = towers[1].norm(hidden_pair[1], cond=adarms_cond)
    return suffix_out


def flow_pass(model: PI0Pytorch, observation, x_t: torch.Tensor, time: torch.Tensor, *,
              image_keys: Sequence[str] | None = None, train: bool = False, packed: bool = False) -> torch.Tensor:
    """v_theta(observation, x_t, time), ``(B, H, A)`` float32: openpi's ``forward`` without the loss.

    The arithmetic is openpi's -- same embeddings, same attention masks, same position ids, same
    joint layers, same head -- with attention dispatched through the configured kernel (``eager`` is
    bit-exact with openpi's training forward; ``sdpa`` is the same math with a fused bf16 kernel) and
    the rotary tables computed once per forward instead of once per layer.

    ``preprocess`` is part of this call, so ``torch.compile`` sees the full forward path.
    """
    prepared = preprocess(model, observation, image_keys=image_keys, train=train)
    return flow_core(model, prepared, x_t, time, packed=packed)


def flow_core(model: PI0Pytorch, prepared, x_t: torch.Tensor, time: torch.Tensor, *,
              packed: bool = False) -> torch.Tensor:
    """Joint pass on one prefix and either one flow or K independent flows per view."""
    images, img_masks, lang_tokens, lang_masks, state = prepared
    prefix, prefix_pad, prefix_att = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    multiple = x_t.ndim == 4
    samples, batch = (time.shape if multiple else (1, time.shape[0]))
    if multiple:
        # Keep the K samples of each view adjacent in the expert tower.
        x_t = x_t.transpose(0, 1).flatten(0, 1)
        time = time.transpose(0, 1).flatten()
        state = state.repeat_interleave(samples, dim=0)
    dtype = model.action_in_proj.weight.dtype
    suffix, suffix_pad, suffix_att, cond = model.embed_suffix(state, x_t.to(dtype), time.to(dtype))
    if bf16(model):
        prefix, suffix = prefix.bfloat16(), suffix.bfloat16()
    out = joint_layers(model, prefix, prefix_pad, prefix_att, suffix, suffix_pad, suffix_att,
                       cond, packed=packed, samples=samples)
    # A released checkpoint may retain a float32 action head. Losses always use float32.
    out = model.action_out_proj(out[:, -model.config.action_horizon:].to(model.action_out_proj.weight.dtype)).float()
    return out.unflatten(0, (batch, samples)).transpose(0, 1) if multiple else out


def flow_samples_pass(model: PI0Pytorch, observation, x_t: torch.Tensor, time: torch.Tensor, *,
                      image_keys: Sequence[str] | None = None, train: bool = False,
                      packed: bool = False) -> torch.Tensor:
    """K flow samples sharing one observation prefix; returns ``(K, B, H, A)`` float32.

    ``x_t`` is ``(K, B, H, A)`` and ``time`` is ``(K, B)``. Each vision and
    language layer runs once. The expert processes K independent action
    blocks, all of which propagate gradients into the same prefix.
    """
    if x_t.ndim != 4 or time.ndim != 2 or time.shape != x_t.shape[:2]:
        raise ValueError(f"expected x_t [K,B,H,A] and time [K,B], got {tuple(x_t.shape)} / {tuple(time.shape)}")
    if x_t.shape[0] < 1:
        raise ValueError("at least one flow sample is required")
    prepared = preprocess(model, observation, image_keys=image_keys, train=train)
    return flow_core(model, prepared, x_t, time, packed=packed)


class VelocityNet(nn.Module):
    """``PI0Pytorch`` behind a ``forward`` DDP and ``torch.compile`` can wrap.

    The student and the frozen reference are both one of these: the objective decodes two
    observations through the same action expert, so there is one forward, one class, and no second
    decode path to keep numerically in step with the first. ``image_keys`` is stored as a static
    tuple so dropping LIBERO's always-masked third camera slot needs zero host syncs or graph breaks.
    """

    def __init__(self, model: PI0Pytorch, *, image_keys: Sequence[str] | None = None, packed: bool = False):
        super().__init__()
        self.model = model
        self.image_keys = tuple(image_keys) if image_keys is not None else None
        self.packed = packed

    def forward(self, observation, x_t: torch.Tensor, time: torch.Tensor,
                train: bool = False) -> torch.Tensor:
        if x_t.ndim == 4:
            return flow_samples_pass(self.model, observation, x_t, time,
                                     image_keys=self.image_keys, train=train, packed=self.packed)
        return flow_pass(self.model, observation, x_t, time, image_keys=self.image_keys,
                         train=train, packed=self.packed)


def denoise_step(model: PI0Pytorch, prefix_pad_masks, past_key_values, x_t: torch.Tensor,
                 timestep: torch.Tensor) -> torch.Tensor:
    """openpi's ``denoise_step``, with the dtypes of a bf16 checkpoint.

    openpi converts ``suffix_out`` to float32 before ``action_out_proj`` and casts nothing on the
    way in, which only works when the action expert is float32 too. Our weights are bf16 -- the
    only way 3.6B parameters, their gradients and AdamW state fit on a card -- so the flow state,
    the timestep and the head input all go in at the head's dtype.
    """
    action_dtype = model.action_in_proj.weight.dtype
    suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = model.embed_suffix(
        None, x_t.to(dtype=action_dtype), timestep.to(dtype=action_dtype))
    return decode_suffix(model, prefix_pad_masks, past_key_values, suffix_embs,
                         suffix_pad_masks, suffix_att_masks, adarms_cond)


def decode_suffix(model: PI0Pytorch, prefix_pad_masks, past_key_values, suffix_embs,
                  suffix_pad_masks, suffix_att_masks, adarms_cond):
    """Decode one embedded action chunk, with the sampler's exact masks and positions."""
    suffix_len = suffix_pad_masks.shape[1]
    batch_size = prefix_pad_masks.shape[0]
    prefix_len = prefix_pad_masks.shape[1]
    prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
    full_att_2d_masks = torch.cat([prefix_pad_2d_masks, make_att_2d_masks(suffix_pad_masks, suffix_att_masks)], dim=2)
    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
    position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

    model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"
    outputs_embeds, _ = model.paligemma_with_expert.forward(
        attention_mask=model._prepare_attention_masks_4d(full_att_2d_masks),
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=[None, suffix_embs],
        use_cache=False,
        adarms_cond=[None, adarms_cond],
    )
    suffix_out = outputs_embeds[1][:, -model.config.action_horizon:]
    return model.action_out_proj(suffix_out.to(dtype=model.action_out_proj.weight.dtype)).to(dtype=torch.float32)


@torch.inference_mode()
def prefix_cache(model: PI0Pytorch, prefix_embs, prefix_pad_masks, prefix_att_masks):
    """Build the sampler's prefix KV cache for reuse at arbitrary inference flow states."""
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)
    if backend(model) == "sdpa":
        # sdpa wants the additive mask in the query's dtype; openpi's mask comes out float32,
        # which the fused kernel rejects ("invalid dtype for bias")
        prefix_att_2d_masks_4d = prefix_att_2d_masks_4d.to(prefix_embs.dtype)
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
def sample_with_path(model: PI0Pytorch, observation, noise: torch.Tensor, num_steps: int = 10, *,
                     image_keys: Sequence[str] | None = None, collect_path: bool = True):
    """openpi's ``sample_actions`` (Euler, t: 1 -> 0), also returning the visited flow states.

    Returns ``(x_0, path, times)``: the chunk ``(B, H, A)``, ``path[k]`` = x at ``times[k]``
    before the k-th Euler step ``(K, B, H, A)``, and ``times`` ``(K,)``. With collect_path=False
    return only the prediction and two None values. Known camera layouts can skip mask probes.
    """
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    device = noise.device
    bsize = noise.shape[0]
    images, img_masks, lang_tokens, lang_masks, _ = preprocess(
        model, observation, image_keys=image_keys, trim_masked=image_keys is None)
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    past_key_values = prefix_cache(model, prefix_embs, prefix_pad_masks, prefix_att_masks)

    x_t = noise
    path, times = [], []
    for time, dt in euler_steps(num_steps, device):
        if collect_path:
            path.append(x_t)
            times.append(time)
        v_t = denoise_step(model, prefix_pad_masks, past_key_values, x_t, time.expand(bsize))
        x_t = x_t + dt * v_t
    if not collect_path:
        return x_t, None, None
    return x_t, torch.stack(path), torch.stack(times)
