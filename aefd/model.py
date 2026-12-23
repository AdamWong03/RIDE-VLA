"""Load the released π0.5 LIBERO policy and prepare the fixed training vocabulary."""

from __future__ import annotations

import copy
import functools
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
from openpi.models.pi0_config import Pi0Config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

from aefd.data.pairs import COLOR_TERMS, tokens
from aefd.recipe import ACTION_DIM, HORIZON, INPUT_CONTRACT, RECIPE

MAX_TOKENS = INPUT_CONTRACT["max_token_len"]


def policy_config() -> Pi0Config:
    return Pi0Config(
        pi05=True,
        action_horizon=HORIZON,
        action_dim=ACTION_DIM,
        discrete_state_input=INPUT_CONTRACT["discrete_state"],
        max_token_len=MAX_TOKENS,
        pytorch_compile_mode=None,
    )


def build_model(checkpoint: Path, device: torch.device) -> PI0Pytorch:
    """Map the safetensors file on CPU and copy directly into the BF16 policy."""
    config = policy_config()
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            model = PI0Pytorch(config).bfloat16()
    finally:
        torch.set_default_dtype(previous)
    towers = model.paligemma_with_expert
    towers.paligemma.tie_weights()
    safetensors.torch.load_model(model, checkpoint / "model.safetensors", strict=True)
    towers.paligemma.language_model.config._attn_implementation = "sdpa"
    towers.paligemma.model.vision_tower.vision_model.config._attn_implementation = "sdpa"
    towers.gemma_expert.model.config._attn_implementation = "eager"
    return model


def trainable_policy(model: PI0Pytorch) -> None:
    """Exclude only heads and final VLM operations that cannot affect the action prediction."""
    model.train()
    towers = model.paligemma_with_expert
    vlm = towers.paligemma.language_model
    last = vlm.layers[-1]
    for module in (
        vlm.norm,
        last.self_attn.o_proj,
        last.mlp,
        last.post_attention_layernorm,
        towers.gemma_expert.lm_head,
    ):
        module.requires_grad_(False)


def frozen_copy(model):
    return copy.deepcopy(model).requires_grad_(False).eval()


@torch.no_grad()
def fingerprint(model) -> str:
    """Hash parameter bytes on the host in bounded chunks at the two run boundaries."""
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        digest.update(name.encode())
        for chunk in p.detach().view(-1).split(8 << 20):
            digest.update(chunk.view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


@functools.lru_cache(maxsize=4096)
def _encode(prompt: str):
    ids, mask = _tokenizer().tokenize(prompt, None)
    if mask[MAX_TOKENS]:
        raise ValueError(f"LIBERO instruction exceeds {MAX_TOKENS} tokens: {prompt!r}")
    return ids[:MAX_TOKENS], mask[:MAX_TOKENS]


@functools.cache
def _tokenizer():
    return PaligemmaTokenizer(MAX_TOKENS + 1)


def tokenize(prompts):
    ids, masks = zip(*map(_encode, prompts), strict=True)
    return np.stack(ids), np.stack(masks)


@dataclass
class Vocabulary:
    """The original table is retained only for export. Optimize the reachable rows."""

    full: torch.Tensor
    rows: torch.Tensor
    weight: torch.nn.Parameter

    @torch.no_grad()
    def expand(self):
        return self.full.index_copy_(0, self.rows, self.weight)


@dataclass
class Prompts:
    ids: torch.Tensor
    masks: torch.Tensor
    protected: torch.Tensor


def prepare_prompts(model, prompts: list[str]) -> tuple[Prompts, Vocabulary]:
    """Tokenize once per task and remove padding past the longest instruction."""
    ids, masks = tokenize(prompts)
    if np.any(masks[:, 1:] & ~masks[:, :-1]):
        raise ValueError("packed attention requires right-padded token sequences")
    width = int(masks.sum(axis=1).max())
    ids, masks = ids[:, :width], masks[:, :width]
    pali = model.paligemma_with_expert.paligemma
    embed, head = pali.language_model.embed_tokens, pali.lm_head
    if head.weight is not embed.weight or head.bias is not None:
        raise ValueError("expected the tied PaliGemma embedding")
    # Unseen rows have zero gradient. Their AdamW decay must be exactly one in FP32.
    if np.float32(1 - RECIPE.peak_lr * RECIPE.weight_decay) != 1:
        raise ValueError("weight decay would affect unobserved rows")
    full = embed.weight.detach()
    active = np.unique(ids if embed.padding_idx is None else np.append(ids, embed.padding_idx))
    rows = torch.as_tensor(active, device=full.device, dtype=torch.long)
    weight = torch.nn.Parameter(full.index_select(0, rows))
    embed.weight = head.weight = weight
    embed.num_embeddings = head.out_features = len(rows)
    if embed.padding_idx is not None:
        embed.padding_idx = int(np.searchsorted(active, embed.padding_idx))
    bank = Prompts(
        torch.as_tensor(np.searchsorted(active, ids), device=full.device, dtype=torch.long),
        torch.as_tensor(masks, device=full.device, dtype=torch.bool),
        torch.tensor([bool(tokens(p) & COLOR_TERMS) for p in prompts], device=full.device),
    )
    return bank, Vocabulary(full, rows, weight)
