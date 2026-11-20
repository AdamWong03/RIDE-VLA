"""The pi0.5 model AEFD trains, plus the two calls the objective needs from it.

``PI0Pytorch`` built from openpi's ``pi05_libero`` config with a PyTorch checkpoint loaded by
assignment (the dtype trick that makes 3.6b parameters fit is kept verbatim from the previous
trainer), the model calls re-exported from :mod:`ecsd.flow` so the trainer has one model import --
``PrefixNet`` for the frozen teacher's trunk, ``VelocityNet`` for the student (it also returns the
prefix stack the teacher's action expert decodes), ``cross_velocity`` for that decode -- and
``sample_actions``, which evaluation uses.
"""
from __future__ import annotations

import dataclasses
import functools
from pathlib import Path

import jax
import numpy as np
import safetensors.torch
import torch
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.shared import normalize as _normalize
from openpi.training import config as _config

from ecsd.flow import (  # noqa: F401  (re-exported)
    PrefixNet,
    VelocityNet,
    cross_velocity,
    flow_pass,
    joint_layers,
    prefix_cache,
    sample_with_path,
    set_attention,
    velocity,
)

#: the two cameras of a §6 batch, in the slots openpi's pi05_libero fills (`agentview`, then wrist)
CAMERA_SLOTS = ("base_0_rgb", "left_wrist_0_rgb")
#: LIBERO's unused third camera slot: openpi feeds it a zero image with mask False, ECSD never fills it
PAD_SLOT = "right_wrist_0_rgb"
#: real action width: a §6 chunk is (H, 7), the model's action width is 32 (openpi pads with zeros)
ACTION_DIM_REAL = 7
#: the two views of a §6 batch
CLEAN = "images_clean"
PERTURBED = "images_perturbed"


def model_config(*, action_horizon: int = 8, paligemma_variant: str = "gemma_2b",
                 action_expert_variant: str = "gemma_300m", dtype: str = "bfloat16",
                 discrete_state_input: bool = True) -> pi0_config.Pi0Config:
    """openpi's ``pi05_libero`` model config, with the torch sampler left uncompiled.

    ``discrete_state_input`` is **on**, which is not what openpi's ``pi05_libero`` entry says. pi0.5
    has no ``state_proj`` at all (``pi0_pytorch.py:107`` builds it only when ``not pi05``, and
    ``embed_suffix`` reads the state only in that branch), so the *only* way proprioception reaches
    pi0.5 is the discretised ``State:`` block inside the prompt. With the flag off the model is
    blind to the arm: zeroing the state left the predicted chunk bit-for-bit identical. Measured on
    the released checkpoint over the 112-instance coverage protocol of docs §7, the flag is worth
    +4.4 points (80.4% -> 84.8%), and the per-track pattern moves onto the published one
    (Robot-Initial-States and Camera are exactly where a proprio-blind policy loses most).

    Two changes from openpi's entry: the action horizon is the data contract's 8 (docs §6 stores
    ``(H, 7)`` chunks and §7 executes 8 open-loop; openpi's own pi05_libero trains on 10), and
    ``pytorch_compile_mode=None`` -- openpi's default wraps ``PI0Pytorch.sample_actions`` in
    ``torch.compile(mode="max-autotune")``, a method nothing here calls (``sample_actions`` below
    is the batched one) and whose start-up cost §4.4 already paid for once.
    """
    base = _config.get_config("pi05_libero").model
    return dataclasses.replace(base, action_horizon=action_horizon, paligemma_variant=paligemma_variant,
                               action_expert_variant=action_expert_variant, dtype=dtype,
                               discrete_state_input=discrete_state_input,
                               pytorch_compile_mode=None)


def load_norm_stats(path: str | Path) -> dict:
    """``norm_stats.json``, or the directory holding it."""
    path = Path(path)
    return _normalize.load(path if path.is_dir() else path.parent)


def save_norm_stats(directory: str | Path, norm_stats: dict) -> Path:
    """Write ``norm_stats.json`` where ``serve_policy.py`` looks for it."""
    _normalize.save(directory, norm_stats)
    return Path(directory) / "norm_stats.json"


def build_model(config: pi0_config.Pi0Config, weights: str | Path, device, *, attention: str = "sdpa",
                precision: str = "bf16") -> PI0Pytorch:
    """``PI0Pytorch`` with ``weights`` (a checkpoint directory or file) loaded by assignment.

    Parameters are created in the checkpoint's own dtype and the checkpoint tensors are *assigned*
    rather than copied into them: copying would upcast a bf16 checkpoint into float32 parameters,
    and 3.6b parameters need ~52 GB once gradients and AdamW state are added, which does not fit a
    48 GB card. ``assign`` also hands the outer projections the checkpoint's dtype, so the whole
    model keeps one dtype (pi0.5 feeds the timestep MLP's output into the adaRMS norms, which then
    have to share it).
    """
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"unknown precision {precision!r}")
    path = Path(weights)
    path = path / "model.safetensors" if path.is_dir() else path
    device = torch.device(device)
    default = torch.get_default_dtype()
    if precision == "bf16":
        torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(device):
            model = PI0Pytorch(config)
    finally:
        torch.set_default_dtype(default)
    state = safetensors.torch.load_file(str(path), device=str(device))
    missing, unexpected = model.load_state_dict(state, strict=False, assign=precision == "bf16")
    if unexpected:
        raise ValueError(f"unexpected keys in {path}: {unexpected[:5]}...")
    if missing:
        # pi0.5 ties the paligemma's `lm_head` to its `embed_tokens`, and a checkpoint is free to
        # store only one half. The other half is the same tensor by construction, so a missing twin
        # is filled from the one that is present -- and only a twin: anything else is a real gap.
        # the two spellings the two savers produce for the same tied pair
        twins = {}
        for name in missing:
            if name.endswith("paligemma.model.language_model.embed_tokens.weight"):
                twins[name] = name.replace("model.language_model.embed_tokens", "lm_head")
            elif name.endswith("paligemma.lm_head.weight"):
                twins[name] = name.replace("paligemma.lm_head", "paligemma.model.language_model.embed_tokens")
        if len(twins) != len(missing) or any(twin not in state for twin in twins.values()):
            raise ValueError(f"{path} does not define {missing[:5]}...")
        parameters = dict(model.named_parameters())
        with torch.no_grad():
            for name, twin in twins.items():
                parameters[name].copy_(state[twin].to(dtype=parameters[name].dtype))
    # assigning replaces the shared storage the constructor set up; pi0.5 never uses either lm_head,
    # but an untied copy is a 0.5b-parameter tensor that only costs memory and DDP bookkeeping
    model.paligemma_with_expert.paligemma.tie_weights()
    model.to(dtype=torch.bfloat16 if precision == "bf16" else torch.float32)
    set_attention(model, attention)
    return model


@functools.lru_cache(maxsize=2)
def make_tokenizer(max_token_len: int) -> PaligemmaTokenizer:
    return PaligemmaTokenizer(max_token_len)


def device_tensor(value, device, dtype: torch.dtype | None = None) -> torch.Tensor:
    """A §6 batch value (a numpy array, docs §6) as a tensor on ``device``."""
    return torch.as_tensor(np.asarray(value), dtype=dtype, device=device)


def pad_to_action_width(tensor: torch.Tensor, action_dim: int) -> torch.Tensor:
    """Zeros out to the model's action width, as openpi's ``PadStatesAndActions`` does."""
    return torch.nn.functional.pad(tensor, (0, action_dim - tensor.shape[-1]))


@dataclasses.dataclass(frozen=True)
class Inputs:
    """A §6 batch dict as openpi model inputs.

    Every number comes from the batch exactly as the data path wrote it (§6): uint8 224² frames in
    the two camera slots plus the masked zero slot pi05_libero leaves empty, the state in dataset
    space (quantile-normalised here, which is openpi's ``Normalize(use_quantiles=True)``), and
    actions already q99-normalised, which only get padded to the model's action width.
    """

    norm_stats: dict
    action_dim: int = 32
    max_token_len: int = 200
    #: pi0.5 carries proprioception as discrete tokens inside the prompt ("Task: ..., State: ...").
    #: This must agree with ``model_config(discrete_state_input=...)``: the weights were trained on
    #: that prompt format, and the model has no other path for the state (see ``model_config``).
    discrete_state: bool = True

    def observation(self, batch: dict, *, image_key: str, device) -> _model.Observation:
        """The batch's ``image_key`` view (``images_clean`` or ``images_perturbed``) as an Observation."""
        pixels = device_tensor(batch[image_key], device, torch.float32).div_(127.5).sub_(1.0)
        rows = pixels.shape[0]
        images = {slot: pixels[:, index] for index, slot in enumerate(CAMERA_SLOTS)}
        images[PAD_SLOT] = torch.zeros_like(images[CAMERA_SLOTS[0]])
        masks = {slot: torch.ones(rows, dtype=torch.bool, device=device) for slot in CAMERA_SLOTS}
        masks[PAD_SLOT] = torch.zeros(rows, dtype=torch.bool, device=device)
        normalised = self.normalised_state(batch["state"], device)
        tokens, token_mask = self.prompt(batch["prompt"], device,
                                         normalised.cpu().numpy() if self.discrete_state else None)
        return _model.Observation.from_dict({
            "image": images,
            "image_mask": masks,
            "state": pad_to_action_width(normalised, self.action_dim),
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_mask,
        })

    def actions(self, batch: dict, device) -> torch.Tensor:
        """``(B, H, 7)`` q99-normalised §6 actions as ``(B, H, action_dim)`` float32."""
        return pad_to_action_width(device_tensor(batch["actions"], device, torch.float32), self.action_dim)

    def normalised_state(self, state, device) -> torch.Tensor:
        """openpi's quantile normalisation of the state, at the state's own width."""
        raw = device_tensor(state, device, torch.float32)
        stats = self.norm_stats["state"]
        q01 = device_tensor(stats.q01[: raw.shape[-1]], device, torch.float32)
        q99 = device_tensor(stats.q99[: raw.shape[-1]], device, torch.float32)
        return (raw - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0

    def state(self, state, device) -> torch.Tensor:
        """The normalised state, padded to the model's action width."""
        return pad_to_action_width(self.normalised_state(state, device), self.action_dim)

    def prompt(self, prompts, device, states=None) -> tuple[torch.Tensor, torch.Tensor]:
        """openpi's ``TokenizePrompt``.

        ``states`` is the normalised state, one row per prompt, and is only consumed when
        ``discrete_state`` is set: the tokenizer then writes ``Task: ..., State: <8 numbers>;`` into
        the prompt, which is what pi0.5's discrete-state format is.
        """
        tokenizer = make_tokenizer(self.max_token_len)
        rows = states if states is not None else [None] * len(prompts)
        tokens, masks = zip(*[tokenizer.tokenize(prompt, state) for prompt, state in zip(prompts, rows, strict=True)],
                              strict=True)
        return (device_tensor(np.stack(tokens), device, torch.int64),
                device_tensor(np.stack(masks), device, torch.bool))


def repeat_observation(observation: _model.Observation, count: int) -> _model.Observation:
    """Every row of ``observation`` repeated ``count`` times in order (row ``b`` -> rows ``b*count`` on)."""
    return jax.tree.map(lambda x: x.repeat_interleave(count, dim=0), observation)


def sample_actions(model: PI0Pytorch, observation: _model.Observation, *, seeds: int = 8, num_steps: int = 10,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """``seeds`` action chunks per row: ``(B, K, H, 7)`` normalised, from ONE forward of B*K rows.

    Evaluation calls this with one seed per row; the K tiling is what ``ecsd.audit`` samples the
    teacher's conditional distribution with (docs §8, Gate B). Each row is tiled ``seeds`` times,
    so the prefix of the whole batch is one call and the Euler loop runs once over B*K rows -- K
    sequential calls of B rows would launch the same kernels K times on a K-th of the data. The
    visited flow states are dropped: nothing here contracts the flow path (§1).
    """
    rows = observation.state.shape[0]
    action_horizon, action_dim = model.config.action_horizon, model.config.action_dim
    noise = torch.randn((rows * seeds, action_horizon, action_dim), dtype=torch.float32,
                        device=observation.state.device, generator=generator)
    chunks, _, _ = sample_with_path(model, repeat_observation(observation, seeds), noise, num_steps=num_steps)
    return chunks[..., :ACTION_DIM_REAL].reshape(rows, seeds, action_horizon, ACTION_DIM_REAL)
