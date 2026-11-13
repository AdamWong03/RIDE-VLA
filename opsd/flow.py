"""The two pi0.5 computations OPSD needs and openpi does not expose.

* ``velocity``: v_theta(o, x_t, t) at a *given* flow state. openpi's ``PI0Pytorch.forward``
  draws its own x_t from (noise, actions) and returns the loss against u_t, but distillation
  must evaluate both teacher and student at the flow state the *student's sampler visited*.
* ``sample_with_path``: openpi's Euler sampler, also returning every x_t it visited.

Both reuse openpi's own layers and masks (``embed_prefix``, ``embed_suffix``,
``make_att_2d_masks``), so they compute exactly what ``forward``/``sample_actions`` compute;
``tests/opsd/test_flow.py`` checks that against openpi on a small model.
"""
from __future__ import annotations

import torch
from torch import nn

from openpi.models_pytorch import preprocessing_pytorch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks


def set_attention(model: PI0Pytorch, backend: str = "sdpa") -> None:
    """Pick HF's attention kernel for both towers.

    openpi pins ``eager`` because it hands over an additive 4D mask; ``sdpa`` accepts the same
    mask and runs the fused kernel (mathematically the same attention, so this changes speed and
    bf16 rounding order, not the computation).
    """
    if backend not in ("eager", "sdpa"):
        raise ValueError(f"unknown attention backend {backend!r}")
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = backend  # noqa: SLF001
    model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = backend  # noqa: SLF001


def _backend(model: PI0Pytorch) -> str:
    return model.paligemma_with_expert.paligemma.language_model.config._attn_implementation  # noqa: SLF001


def preprocess(model: PI0Pytorch, observation, *, train: bool):
    """openpi's preprocessing, minus the camera slots that are masked out for every row.

    LIBERO pads the third camera slot with a zero image and ``mask=False``, and OPSD reuses that
    slot for the optional reference frame. A masked-out slot contributes nothing -- its embedding
    is multiplied by zero and no token is allowed to attend to it -- but openpi still runs the
    vision tower over it and drags its 256 tokens through every transformer layer. Dropping it is
    exact, and it removes ~25% of the prefix tokens whenever the reference is off, which is every
    evaluation, every student rollout, and the ``sft``/``rft`` arms.
    """
    if not _TRIM_MASKED_SLOTS:
        # Training must not vary the number of image slots: dropping a slot that happens to be
        # masked for the whole batch changes ``len(images)`` (and the type of ``image_keys``) from
        # step to step, which invalidates dynamo's guards and recompiles the entire graph -- 50 s
        # per step instead of 3 s on two GPUs. A masked slot costs one vision tower pass and its
        # prefix tokens, and is cheaper than that.
        return model._preprocess_observation(observation, train=train)
    keys = [key for key, mask in observation.image_masks.items() if bool(mask.any())]
    if not keys or len(keys) == len(observation.image_masks):
        return model._preprocess_observation(observation, train=train)
    processed = preprocessing_pytorch.preprocess_observation_pytorch(observation, train=train, image_keys=keys)
    return (list(processed.images.values()), list(processed.image_masks.values()),
            processed.tokenized_prompt, processed.tokenized_prompt_mask, processed.state)


#: Serving drops the camera slots an observation masks out (there is no reference frame there, so
#: the shape is constant anyway); training turns this off -- see ``preprocess``.
_TRIM_MASKED_SLOTS = True


def set_mask_trimming(on: bool) -> None:
    global _TRIM_MASKED_SLOTS
    _TRIM_MASKED_SLOTS = bool(on)


def _bf16(model: PI0Pytorch) -> bool:
    layer = model.paligemma_with_expert.paligemma.language_model.layers[0]
    return layer.self_attn.q_proj.weight.dtype == torch.bfloat16


def velocity(model: PI0Pytorch, observation, x_t: torch.Tensor, time: torch.Tensor, *, train: bool) -> torch.Tensor:
    """v_theta(observation, x_t, time), ``(B, H, A)`` float32. Mirrors ``PI0Pytorch.forward``."""
    images, img_masks, lang_tokens, lang_masks, state = preprocess(model, observation, train=train)
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    # ``embed_suffix`` does not cast: openpi's loader leaves the action expert in whatever dtype
    # the checkpoint has, so the flow state and time go in at that dtype (float32 here only for
    # a float32 checkpoint, bf16 for the bf16 weights we train)
    emb_dtype = model.action_in_proj.weight.dtype
    suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = model.embed_suffix(
        state, x_t.to(dtype=emb_dtype), time.to(dtype=emb_dtype))
    if _bf16(model):
        suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
        prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

    pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
    att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
    att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
    position_ids = torch.cumsum(pad_masks, dim=1) - 1
    att_2d_masks_4d = model._prepare_attention_masks_4d(att_2d_masks)

    def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
        (_, suffix_out), _ = model.paligemma_with_expert.forward(
            attention_mask=att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )
        return suffix_out

    suffix_out = model._apply_checkpoint(forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids,
                                         adarms_cond)
    suffix_out = suffix_out[:, -model.config.action_horizon:]
    # the head keeps the checkpoint's dtype (openpi's loader converts only the
    # paligemma, so a released checkpoint has it in float32); the caller wants float32
    out = model._apply_checkpoint(model.action_out_proj, suffix_out.to(model.action_out_proj.weight.dtype))
    return out.to(dtype=torch.float32)


class VelocityNet(nn.Module):
    """``PI0Pytorch`` behind a ``forward`` that DDP can wrap: ``(observation, x_t, t) -> v``."""

    def __init__(self, model: PI0Pytorch):
        super().__init__()
        self.model = model

    def forward(self, observation, x_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        return velocity(self.model, observation, x_t, time, train=self.training)



def denoise_step(model: PI0Pytorch, state, prefix_pad_masks, past_key_values, x_t: torch.Tensor,
                 timestep: torch.Tensor) -> torch.Tensor:
    """openpi's ``denoise_step``, with the dtypes of a bf16 checkpoint.

    openpi converts ``suffix_out`` to float32 before ``action_out_proj`` and casts nothing on the
    way in, which only works when the action expert is float32 too. Our weights are bf16 -- the
    only way 3.6B parameters, their gradients and AdamW state fit on a card -- so the flow state,
    the timestep and the head input all go in at the head's dtype.
    """
    action_dtype = model.action_in_proj.weight.dtype
    suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = model.embed_suffix(
        state, x_t.to(dtype=action_dtype), timestep.to(dtype=action_dtype))

    suffix_len = suffix_pad_masks.shape[1]
    batch_size = prefix_pad_masks.shape[0]
    prefix_len = prefix_pad_masks.shape[1]
    prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
    full_att_2d_masks = torch.cat([prefix_pad_2d_masks, make_att_2d_masks(suffix_pad_masks, suffix_att_masks)], dim=2)
    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
    position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

    model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001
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
    images, img_masks, lang_tokens, lang_masks, state = preprocess(model, observation, train=False)
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)
    if _backend(model) == "sdpa":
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
        v_t = denoise_step(model, state, prefix_pad_masks, past_key_values, x_t, time.expand(bsize))
        x_t = x_t + dt * v_t
        time = time + dt
    return x_t, torch.stack(path), torch.stack(times)
