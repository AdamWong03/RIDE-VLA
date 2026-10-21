"""ECSD's minimal model-facing primitives.

Uses only PyTorch and a GR00T-compatible action head: no global monkey patches,
no new attention backbone, and no action-head source edit. The action-token
cross-attention response is measured at the actual DiT attention modules.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn.functional as F


@dataclass
class FlowInputs:
    actions: torch.Tensor
    state: Optional[torch.Tensor]
    noise: torch.Tensor
    time: torch.Tensor  # [B], normalized flow time in [0, 1]


@dataclass
class EvidenceForwardResult:
    action_loss: torch.Tensor
    predicted_velocity: torch.Tensor
    evidence: tuple[torch.Tensor, ...]  # selected cross-attn responses [B,horizon,D]


def _spans(indices: torch.Tensor) -> list[torch.Tensor]:
    """Separate consecutive IMAGE_TOKEN_INDEX positions into distinct runs."""
    positions = indices.tolist()
    if not positions:
        return []
    result = []
    start = 0
    for i in range(1, len(positions)):
        if positions[i] != positions[i - 1] + 1:
            result.append(indices[start:i])
            start = i
    result.append(indices[start:])
    return result


def _uniform_positions(indices: torch.Tensor, n: int) -> torch.Tensor:
    """Uniform spatial-order subsampling; repeats nearest patches if necessary."""
    if n <= 0:
        return indices[:0]
    if indices.numel() == 1:
        return indices.expand(n)
    positions = torch.linspace(0, indices.numel() - 1, n, device=indices.device)
    return indices[positions.round().long()]


def build_visual_action_memory(
    action_queries: torch.Tensor,
    full_hidden: torch.Tensor,
    input_ids: torch.Tensor,
    image_token_id: int,
    visual_budget: int = 96,
) -> torch.Tensor:
    """Produce fixed-size [B,K+visual_budget,H] memory for the existing DiT.

    The first K tokens are legacy VLA action queries (kept unmodified); the
    next tokens are spatially ordered image token hidden states. Depending
    on prompt layout, these may precede the task instruction and need not
    themselves be language-conditioned.
    The budget is allocated approximately equally to consecutive image spans
    to prevent a high-resolution static camera from displacing a wrist view.
    Since all slots are filled, the stock DiT needs no version-sensitive masks.
    """
    if action_queries.ndim != 3 or full_hidden.ndim != 3 or input_ids.ndim != 2:
        raise ValueError('Expected action_queries[B,K,H], full_hidden[B,L,H], input_ids[B,L].')
    b, _, h = action_queries.shape
    if full_hidden.shape[0] != b or full_hidden.shape[2] != h or input_ids.shape != full_hidden.shape[:2]:
        raise ValueError('VLM outputs and input_ids have incompatible lengths or dimensions.')
    if visual_budget < 1:
        raise ValueError('visual_budget must be positive.')
    if not isinstance(image_token_id, int) or image_token_id < 0:
        raise ValueError('image_token_id must be a valid nonnegative token ID.')
    selected = []
    for i in range(b):
        positions = (input_ids[i] == image_token_id).nonzero(as_tuple=True)[0]
        spans = _spans(positions)
        if not spans:
            raise ValueError(
                f'Sample {i}: no expanded image tokens (IMAGE_TOKEN_INDEX={image_token_id}). '
                'Verify Qwen image-token expansion; do not replace with text or padding tokens.'
            )
        # If more spans than budget, fall back to covering the whole sequence.
        if len(spans) > visual_budget:
            ids = _uniform_positions(positions, visual_budget)
        else:
            quota, extra = divmod(visual_budget, len(spans))
            indices = []
            for j, span in enumerate(spans):
                indices.append(_uniform_positions(span, quota + (j < extra)))
            ids = torch.cat(indices)
        selected.append(full_hidden[i].index_select(0, ids))
    visual = torch.stack(selected, 0)
    return torch.cat([action_queries, visual], dim=1)


def validate_action_head(head) -> tuple[int, ...]:
    """Fail fast on unsupported local StarVLA variants instead of silent fallback."""
    required = ('model', 'future_tokens', 'action_encoder', 'action_decoder', 'num_timestep_buckets', 'sample_time')
    missing = [name for name in required if not hasattr(head, name)]
    if missing:
        raise RuntimeError(f'Unsupported GR00T action head, missing {missing}.')
    model = head.model
    if not hasattr(model, 'transformer_blocks'):
        raise RuntimeError('DiT does not expose transformer_blocks; cannot locate cross attention.')
    cross_indices = []
    for i, block in enumerate(model.transformer_blocks):
        if not hasattr(block, 'attn1') or not hasattr(block, 'cross_attention_dim'):
            raise RuntimeError('Unrecognized BasicTransformerBlock: expected attn1 and cross_attention_dim.')
        if block.cross_attention_dim is not None:
            cross_indices.append(i)
    if not cross_indices:
        raise RuntimeError('No cross-attention blocks found in action DiT.')
    return tuple(cross_indices)


class EvidenceRecorder(AbstractContextManager):
    """Capture genuine cross-attention *output* at action-token positions.

    Two hooks only; no hooks on weights, Softmax probabilities, or FFN output.
    The hooks are scoped to one DiT call and always removed, including errors.
    """
    def __init__(self, head, action_horizon: int, layers: int = 2):
        if action_horizon <= 0 or layers <= 0:
            raise ValueError('action_horizon and layers must be positive.')
        indices = validate_action_head(head)
        self.head = head
        self.action_horizon = action_horizon
        self.indices = indices[-layers:]
        self.handles = []
        self.outputs = {}

    def __enter__(self):
        for layer_idx in self.indices:
            module = self.head.model.transformer_blocks[layer_idx].attn1
            def record(_module, _args, output, *, idx=layer_idx):
                if isinstance(output, tuple):
                    output = output[0]
                if not torch.is_tensor(output) or output.ndim != 3:
                    raise RuntimeError('Attention output must be [B,T,D].')
                if output.shape[1] < self.action_horizon:
                    raise RuntimeError('DiT sequence shorter than action horizon.')
                self.outputs[idx] = output[:, -self.action_horizon:, :]
            self.handles.append(module.register_forward_hook(record))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def tensors(self) -> tuple[torch.Tensor, ...]:
        if set(self.outputs) != set(self.indices):
            raise RuntimeError(
                f'Evidence hooks not reached: expected layers {self.indices}, got {tuple(self.outputs)}.'
            )
        return tuple(self.outputs[idx] for idx in self.indices)


def shared_flow_inputs(head, actions: torch.Tensor, state=None, repetitions: int = 1) -> FlowInputs:
    """Exactly the SAME noisy actions/time/state will feed teacher and student."""
    if repetitions < 1 or actions.ndim != 3:
        raise ValueError('actions must be [B,horizon,A] and repetitions >= 1.')
    a = actions.repeat(repetitions, 1, 1)
    s = state.repeat(repetitions, 1, 1) if state is not None else None
    noise = torch.randn_like(a)
    time = head.sample_time(a.size(0), device=a.device, dtype=a.dtype)
    if time.shape != (a.size(0),):
        raise RuntimeError('head.sample_time must return [B].')
    return FlowInputs(a, s, noise, time)


def _expand_memory(memory: torch.Tensor, target_batch: int) -> torch.Tensor:
    if target_batch % memory.size(0) != 0:
        raise ValueError('shared flow batch must be an integer multiple of VLM batch.')
    return memory.repeat(target_batch // memory.size(0), 1, 1)


def action_evidence_forward(head, memory: torch.Tensor, shared: FlowInputs, *, evidence_layers: int = 2):
    """GR00T-compatible FM forward with shared randomness and evidence recording.

    It explicitly builds the standard action/state/future-token DiT input and
    executes the ORIGINAL DiT and decoder. This does not replace GR00T layers
    or rely on `predict_velocity`, which differs across StarVLA versions.
    """
    validate_action_head(head)
    actions, state, noise, time = shared.actions, shared.state, shared.noise, shared.time
    if actions.shape != noise.shape or actions.size(0) != time.numel():
        raise ValueError('Mismatched flow inputs.')
    horizon = actions.size(1)
    configured_horizon = getattr(head, 'action_horizon', None)
    if configured_horizon is not None and int(configured_horizon) != horizon:
        raise ValueError(f'Action target horizon {horizon} != head horizon {configured_horizon}.')
    dtype = next(head.parameters()).dtype
    device = next(head.parameters()).device
    if actions.device != device or memory.device != device:
        raise ValueError('Student/teacher action head, memory and noisy actions must be on the same device.')
    actions, noise = actions.to(dtype), noise.to(dtype)
    time = time.to(dtype)
    memory = _expand_memory(memory, actions.size(0)).to(dtype)
    x_t = (1 - time[:, None, None]) * noise + time[:, None, None] * actions
    t_ids = (time * int(head.num_timestep_buckets)).long().clamp(0, int(head.num_timestep_buckets) - 1)
    action_features = head.action_encoder(x_t, t_ids)
    if getattr(head.config, 'add_pos_embed', False):
        idx = torch.arange(horizon, device=device)
        action_features = action_features + head.position_embedding(idx).unsqueeze(0)
    future = head.future_tokens.weight.unsqueeze(0).expand(actions.size(0), -1, -1)
    if state is not None:
        if head.state_encoder is None:
            raise ValueError('Robot state was supplied but this action head has no state_encoder.')
        state_tokens = head.state_encoder(state.to(device=device, dtype=dtype))
        if state_tokens.ndim != 3:
            raise ValueError('Expected state tokens [B,N,D], not flattened state.')
        trajectory_input = torch.cat([state_tokens, future, action_features], dim=1)
    else:
        trajectory_input = torch.cat([future, action_features], dim=1)
    with EvidenceRecorder(head, horizon, layers=evidence_layers) as recorder:
        hidden = head.model(
            hidden_states=trajectory_input,
            encoder_hidden_states=memory,
            timestep=t_ids,
            return_all_hidden_states=False,
        )
    predicted = head.action_decoder(hidden)[:, -horizon:]
    true_velocity = actions - noise
    loss = F.mse_loss(predicted.float(), true_velocity.float())
    return EvidenceForwardResult(loss, predicted, recorder.tensors())


def evidence_distillation_loss(
    student: Sequence[torch.Tensor],
    teacher: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Normalize after actual cross-attention; gradients go only to student."""
    if not student or len(student) != len(teacher):
        raise ValueError('Student/teacher evidence layer count mismatch.')
    terms = []
    for s, t in zip(student, teacher):
        if s.shape != t.shape:
            raise ValueError('Student/teacher evidence shapes differ.')
        terms.append((1 - F.cosine_similarity(s.float(), t.detach().float(), dim=-1)).mean())
    return torch.stack(terms).mean()


@torch.no_grad()
def ema_update_modules(teacher, student, decay: float):
    """EMA of identical modules, including non-floating buffers and checkpoint state."""
    if not (0 <= decay < 1):
        raise ValueError('EMA decay must be in [0,1).')
    tp, sp = dict(teacher.named_parameters()), dict(student.named_parameters())
    if tp.keys() != sp.keys():
        raise RuntimeError('EMA teacher/student parameter names diverged.')
    for name in tp:
        dst, src = tp[name], sp[name]
        if dst.shape != src.shape or dst.device != src.device:
            raise RuntimeError(f'EMA param shape/device mismatch: {name}')
        if hasattr(dst, 'ds_id') or hasattr(src, 'ds_id'):
            raise RuntimeError('ZeRO-3 sharded parameters require gather-aware EMA; aborting unsafe local EMA.')
        if dst.is_floating_point():
            dst.mul_(decay).add_(src.detach().to(dtype=dst.dtype), alpha=1.0-decay)
        else:
            dst.copy_(src)
    tb, sb = dict(teacher.named_buffers()), dict(student.named_buffers())
    if tb.keys() != sb.keys():
        raise RuntimeError('EMA teacher/student buffer names diverged.')
    for name in tb:
        if tb[name].shape != sb[name].shape or tb[name].device != sb[name].device:
            raise RuntimeError(f'EMA buffer shape/device mismatch: {name}')
        if tb[name].is_floating_point():
            tb[name].mul_(decay).add_(sb[name].detach().to(dtype=tb[name].dtype), alpha=1-decay)
        else:
            tb[name].copy_(sb[name])
