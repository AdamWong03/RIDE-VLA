"""The pi0.5 computations AEFD needs and openpi does not expose.

* ``flow_pass``: v_theta(o, x_t, t) at a *given* flow state, optionally also returning the VLM
  prefix it was conditioned on, layer by layer.
* ``cross_velocity``: the same action expert, decoding *another* model's prefix.
* ``sample_with_path``: openpi's Euler sampler, also returning every x_t it visited.

openpi's ``PaliGemmaWithExpertModel.forward`` runs the two towers layer by layer and hands back the
last hidden states only, and it takes the prefix from its own model. AEFD needs both other things.
``joint_layers`` is openpi's ``compute_layer_complete`` with the per-layer prefix states kept, and
``prefix_cache`` rebuilds the key/value cache openpi's sampler would have built -- from a prefix
another model produced. ``tests/test_cross_expert.py`` pins the first against openpi's loop and the
second against the joint pass.
"""
from __future__ import annotations

import torch
from openpi.models_pytorch import preprocessing_pytorch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks
from torch import nn
from transformers.models.gemma import modeling_gemma
from transformers.models.gemma.modeling_gemma import DynamicCache, rotate_half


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


def backend(model: PI0Pytorch) -> str:
    return model.paligemma_with_expert.paligemma.language_model.config._attn_implementation


def bf16(model: PI0Pytorch) -> bool:
    layer = model.paligemma_with_expert.paligemma.language_model.layers[0]
    return layer.self_attn.q_proj.weight.dtype == torch.bfloat16


def preprocess(model: PI0Pytorch, observation, *, trim_masked: bool = True):
    """openpi's preprocessing, with its random image augmentation off, optionally trimming slots.

    ``train=True`` in openpi's preprocessing crops the non-wrist cameras by 5% and re-scales them,
    rotates by up to +-5 degrees and jitters brightness, contrast and saturation -- per step, at
    random. Every branch here is either the clean side of a pair or the perturbed side, and AEFD's
    whole signal is the difference between the two prefixes, so an augmentation drawn on one side
    only would be a third difference inside the pair, larger than several of the perturbations of
    docs §2 (a mild camera re-render moves the frame by MAE 7.8-15.5 at 224 px). Nothing in this
    repository may draw it: ``preprocess`` is the only door to the vision tower and it always
    passes ``train=False``.

    LIBERO pads the third camera slot with a zero image and ``mask=False``. A masked-out slot
    contributes nothing -- its embedding is multiplied by zero and no token is allowed to attend to
    it -- but openpi still runs the vision tower over it and drags its 256 tokens through every
    transformer layer. Dropping it is exact, and it removes ~25% of the prefix tokens, which is why
    serving does it.

    Training must not, for two reasons. A slot masked for the whole batch is still a *shape* that
    changes if the mask ever moves, and a graph whose number of image slots changes between steps
    recompiles from scratch (43-93 s/step, docs §4.6). And the student's prefix and the teacher's
    prefix have to go through the same preprocessing, or AEFD would compare two decodes of prefixes
    that differ by the camera list rather than by the observation.
    """
    if not trim_masked:
        return model._preprocess_observation(observation, train=False)
    keys = [key for key, mask in observation.image_masks.items() if bool(mask.any())]
    if not keys or len(keys) == len(observation.image_masks):
        return model._preprocess_observation(observation, train=False)
    processed = preprocessing_pytorch.preprocess_observation_pytorch(observation, train=False, image_keys=keys)
    return (list(processed.images.values()), list(processed.image_masks.values()),
            processed.tokenized_prompt, processed.tokenized_prompt_mask, processed.state)


def joint_layers(model: PI0Pytorch, prefix: torch.Tensor, prefix_pad: torch.Tensor, prefix_att: torch.Tensor,
                 suffix: torch.Tensor, suffix_pad: torch.Tensor, suffix_att: torch.Tensor,
                 cond: list, *, keep_prefix: bool = False):
    """One joint prefix/suffix pass, the way ``PaliGemmaWithExpertModel.forward`` runs it.

    Returns ``(prefix_out, suffix_out, states)``. ``states`` is the per-layer prefix input stack --
    ``states[l]`` is what layer ``l`` of the VLM consumed, so it has ``depth + 1`` entries and is
    ``None`` unless ``keep_prefix``. Layer ``l`` of the action expert attends to it (§3 of
    docs/ECSD.md), which is the AEFD interface.

    Keeping the stack costs no memory: the values are the tensors that gradient checkpointing has
    to retain anyway, being the next layer's inputs.

    The arithmetic is openpi's, statement for statement -- same per-stream norm and projections,
    same concatenation, same rotary call, same eager attention, same dtype casts. openpi's loop
    hardcodes 8 heads when it flattens the attention output; the head count is read here.
    """
    towers = [model.paligemma_with_expert.paligemma.language_model, model.paligemma_with_expert.gemma_expert.model]
    pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
    att_masks = torch.cat([prefix_att, suffix_att], dim=1)
    att_2d_masks_4d = model._prepare_attention_masks_4d(make_att_2d_masks(pad_masks, att_masks))
    position_ids = torch.cumsum(pad_masks, dim=1) - 1
    rotary = model.paligemma_with_expert.paligemma.model.language_model.rotary_emb

    def layer_pair(layer_index: int, hidden_pair, attention_mask, positions, adarms_cond):
        queries, keys, values, gates = [], [], [], []
        for index, hidden in enumerate(hidden_pair):
            layer = towers[index].layers[layer_index]
            hidden, gate = layer.input_layernorm(hidden, cond=adarms_cond[index])
            gates.append(gate)
            shape = (*hidden.shape[:-1], -1, layer.self_attn.head_dim)
            queries.append(layer.self_attn.q_proj(hidden).view(shape).transpose(1, 2))
            keys.append(layer.self_attn.k_proj(hidden).view(shape).transpose(1, 2))
            values.append(layer.self_attn.v_proj(hidden).view(shape).transpose(1, 2))
        query, key, value = torch.cat(queries, dim=2), torch.cat(keys, dim=2), torch.cat(values, dim=2)

        sink = torch.zeros(query.shape[0], query.shape[2], query.shape[-1], device=query.device, dtype=query.dtype)
        cos, sin = rotary(sink, positions)
        query, key = modeling_gemma.apply_rotary_pos_emb(query, key, cos, sin, unsqueeze_dim=1)

        attention = towers[0].layers[layer_index].self_attn
        out, _ = modeling_gemma.eager_attention_forward(attention, query, key, value, attention_mask,
                                                        attention.scaling)
        out = out.reshape(query.shape[0], -1, query.shape[1] * attention.head_dim)

        outputs, start = [], 0
        for index, (tower, hidden) in enumerate(zip(towers, hidden_pair, strict=True)):
            layer = tower.layers[layer_index]
            end = start + hidden.shape[1]
            weights = layer.self_attn.o_proj.weight
            attn_out = out if out.dtype == weights.dtype else out.to(weights.dtype)
            attn_out = layer.self_attn.o_proj(attn_out[:, start:end])
            attn_out = modeling_gemma._gated_residual(hidden, attn_out, gates[index])
            residual = attn_out.clone()
            attn_out, gate = layer.post_attention_layernorm(attn_out, cond=adarms_cond[index])
            if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                attn_out = attn_out.to(dtype=torch.bfloat16)
            outputs.append(modeling_gemma._gated_residual(residual, layer.mlp(attn_out), gate))
            start = end
        return tuple(outputs)

    checkpointing = model.gradient_checkpointing_enabled and model.training
    states = [prefix] if keep_prefix else None
    hidden_pair = (prefix, suffix)
    for layer_index in range(towers[0].config.num_hidden_layers):
        if checkpointing:
            hidden_pair = torch.utils.checkpoint.checkpoint(
                layer_pair, layer_index, hidden_pair, att_2d_masks_4d, position_ids, cond,
                use_reentrant=False, preserve_rng_state=False)
        else:
            hidden_pair = layer_pair(layer_index, hidden_pair, att_2d_masks_4d, position_ids, cond)
        if keep_prefix:
            states.append(hidden_pair[0])

    prefix_out, _ = towers[0].norm(hidden_pair[0], cond=cond[0])
    suffix_out, _ = towers[1].norm(hidden_pair[1], cond=cond[1])
    return prefix_out, suffix_out, states


def flow_pass(model: PI0Pytorch, observation, x_t: torch.Tensor, time: torch.Tensor, *,
              keep_prefix: bool = False, trim_masked: bool = False):
    """v_theta(observation, x_t, time) and, on request, the prefix stack it read.

    Returns ``(velocity, states, prefix_pad_masks)``: ``(B, H, A)`` float32, the ``depth + 1``
    prefix states or ``None``, and the prefix padding the caller needs to rebuild a key/value cache
    from them.
    """
    images, img_masks, lang_tokens, lang_masks, state = preprocess(model, observation, trim_masked=trim_masked)
    prefix, prefix_pad, prefix_att = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    # ``embed_suffix`` does not cast: openpi's loader leaves the action expert in whatever dtype
    # the checkpoint has, so the flow state and time go in at that dtype (float32 here only for
    # a float32 checkpoint, bf16 for the bf16 weights we train)
    emb_dtype = model.action_in_proj.weight.dtype
    suffix, suffix_pad, suffix_att, adarms_cond = model.embed_suffix(
        state, x_t.to(dtype=emb_dtype), time.to(dtype=emb_dtype))
    if bf16(model):
        prefix = prefix.to(dtype=torch.bfloat16)
        suffix = suffix.to(dtype=torch.bfloat16)

    _, suffix_out, states = joint_layers(model, prefix, prefix_pad, prefix_att, suffix, suffix_pad, suffix_att,
                                        [None, adarms_cond], keep_prefix=keep_prefix)
    suffix_out = suffix_out[:, -model.config.action_horizon:]
    # the head keeps the checkpoint's dtype (openpi's loader converts only the
    # paligemma, so a released checkpoint has it in float32); the caller wants float32
    head = model.action_out_proj.weight.dtype
    out = model._apply_checkpoint(lambda x: model.action_out_proj(x.to(head)), suffix_out)
    return out.to(dtype=torch.float32), states, prefix_pad


def velocity(model: PI0Pytorch, observation, x_t: torch.Tensor, time: torch.Tensor, *,
             trim_masked: bool = False) -> torch.Tensor:
    """v_theta(observation, x_t, time), ``(B, H, A)`` float32. Mirrors ``PI0Pytorch.forward``."""
    out, _, _ = flow_pass(model, observation, x_t, time, trim_masked=trim_masked)
    return out


class VelocityNet(nn.Module):
    """``PI0Pytorch`` behind a ``forward`` DDP can wrap: ``(observation, x_t, t) -> (v, states, pad)``.

    One forward serves both of the student's terms: the demonstration flow-matching velocity and
    the prefix stack the teacher's action expert decodes. Two forwards over the same batch would
    double the most expensive part of the step to recompute what the first one already had.
    """

    def __init__(self, model: PI0Pytorch):
        super().__init__()
        self.model = model

    def forward(self, observation, x_t: torch.Tensor, time: torch.Tensor):
        return flow_pass(self.model, observation, x_t, time, keep_prefix=True)


class PrefixNet(nn.Module):
    """``PI0Pytorch``'s trunk behind a ``forward``: observation -> the prefix stack a decode reads.

    The teacher runs this once per step on the clean view, under ``inference_mode``. It is the
    second most expensive term of the step and its shapes are constant, so the trainer compiles it
    with the student. The cross decode stays eager: it builds a key/value cache and sets an
    attention backend on the config, neither of which belongs in a graph, and neither is where the
    time is (measured: 0.046 s of a 0.88 s step at batch 32 on 8xA100).
    """

    def __init__(self, model: PI0Pytorch):
        super().__init__()
        self.model = model

    def forward(self, observation, x_t: torch.Tensor, time: torch.Tensor):
        _, states, prefix_pad = flow_pass(self.model, observation, x_t, time, keep_prefix=True)
        return states, prefix_pad


def prefix_cache(model: PI0Pytorch, states, prefix_pad: torch.Tensor) -> DynamicCache:
    """The (key, value) cache per layer from prefix states, in ``model``'s own VLM projections.

    This is the half of the joint pass the action expert sees of the prefix: layer ``l``'s norm,
    key and value projections and rotary embedding applied to someone else's layer-``l`` states,
    with the positions the same prefix padding gives the joint loop.
    """
    positions = torch.cumsum(prefix_pad, dim=1) - 1
    layers = model.paligemma_with_expert.paligemma.language_model.layers
    sink = torch.zeros(states[0].shape[0], positions.shape[1], layers[0].self_attn.head_dim,
                       device=positions.device, dtype=states[0].dtype)
    cos, sin = model.paligemma_with_expert.paligemma.model.language_model.rotary_emb(sink, positions)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    cache = DynamicCache()
    for layer_index, hidden in enumerate(states[:-1]):
        layer = layers[layer_index]
        hidden, _ = layer.input_layernorm(hidden, cond=None)
        shape = (*hidden.shape[:-1], -1, layer.self_attn.head_dim)
        key = layer.self_attn.k_proj(hidden).view(shape).transpose(1, 2)
        value = layer.self_attn.v_proj(hidden).view(shape).transpose(1, 2)
        cache.update((key * cos) + (rotate_half(key) * sin), value, layer_index)
    return cache


def cross_velocity(model: PI0Pytorch, states, prefix_pad: torch.Tensor, x_t: torch.Tensor,
                   time: torch.Tensor) -> torch.Tensor:
    """v = D_model(states, x_t, t): ``model``'s action expert decoding someone else's prefix.

    The expert sees the prefix through its key/value cache only, and the prefix tokens cannot
    attend to the suffix (docs §3), so no part of the other model's stack has to be recomputed.
    """
    if states is None:
        raise ValueError("cross_velocity needs the prefix stack: flow_pass(..., keep_prefix=True)")
    return denoise_step(model, prefix_pad, prefix_cache(model, states, prefix_pad), x_t, time)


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


@torch.no_grad()
def sample_with_path(model: PI0Pytorch, observation, noise: torch.Tensor, num_steps: int = 10):
    """openpi's ``sample_actions`` (Euler, t: 1 -> 0), also returning the visited flow states.

    Returns ``(x_0, path, times)``: the chunk ``(B, H, A)``, ``path[k]`` = x at ``times[k]``
    before the k-th Euler step ``(K, B, H, A)``, and ``times`` ``(K,)``.
    """
    device = noise.device
    bsize = noise.shape[0]
    images, img_masks, lang_tokens, lang_masks, _ = preprocess(model, observation)
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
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

    dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
    x_t = noise
    time = torch.tensor(1.0, dtype=torch.float32, device=device)
    path, times = [], []
    while time >= -dt / 2:
        path.append(x_t)
        times.append(time.clone())
        v_t = denoise_step(model, prefix_pad_masks, past_key_values, x_t, time.expand(bsize))
        x_t = x_t + dt * v_t
        time = time + dt
    return x_t, torch.stack(path), torch.stack(times)
