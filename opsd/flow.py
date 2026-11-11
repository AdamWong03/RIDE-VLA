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

from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks


def _bf16(model: PI0Pytorch) -> bool:
    layer = model.paligemma_with_expert.paligemma.language_model.layers[0]
    return layer.self_attn.q_proj.weight.dtype == torch.bfloat16


def velocity(model: PI0Pytorch, observation, x_t: torch.Tensor, time: torch.Tensor, *, train: bool) -> torch.Tensor:
    """v_theta(observation, x_t, time), ``(B, H, A)`` float32. Mirrors ``PI0Pytorch.forward``."""
    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=train)
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = model.embed_suffix(state, x_t, time)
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
    suffix_out = suffix_out[:, -model.config.action_horizon:].to(dtype=torch.float32)
    return model._apply_checkpoint(model.action_out_proj, suffix_out)


class VelocityNet(nn.Module):
    """``PI0Pytorch`` behind a ``forward`` that DDP can wrap: ``(observation, x_t, t) -> v``."""

    def __init__(self, model: PI0Pytorch):
        super().__init__()
        self.model = model

    def forward(self, observation, x_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        return velocity(self.model, observation, x_t, time, train=self.training)


@torch.no_grad()
def sample_with_path(model: PI0Pytorch, observation, noise: torch.Tensor, num_steps: int = 10):
    """openpi's ``sample_actions`` (Euler, t: 1 -> 0), also returning the visited flow states.

    Returns ``(x_0, path, times)``: the chunk ``(B, H, A)``, ``path[k]`` = x at ``times[k]``
    before the k-th Euler step ``(K, B, H, A)``, and ``times`` ``(K,)``.
    """
    device = noise.device
    bsize = noise.shape[0]
    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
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
        v_t = model.denoise_step(state, prefix_pad_masks, past_key_values, x_t, time.expand(bsize))
        x_t = x_t + dt * v_t
        time = time + dt
    return x_t, torch.stack(path), torch.stack(times)
