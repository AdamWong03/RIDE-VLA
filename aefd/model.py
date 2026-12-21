"""The pi0.5 model shared by training and evaluation, plus its input contract.

``PI0Pytorch`` built from openpi's ``pi05_libero`` config with a PyTorch checkpoint loaded by
assignment (the dtype trick that makes 3.6b parameters fit is kept verbatim from the previous
trainer), the model calls re-exported from :mod:`aefd.flow` so the trainer has one model import --
``VelocityNet`` for the student and for the frozen reference, ``flow_pass`` behind it -- and
``sample_actions``, which evaluation uses.
"""
from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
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

from aefd.data.pairs import COLOR_TERMS, tokens
from aefd.flow import (  # noqa: F401  (re-exported)
    VelocityNet,
    flow_pass,
    sample_with_path,
    set_attention,
)

#: the two cameras of a §6 batch, in the slots openpi's pi05_libero fills (`agentview`, then wrist)
CAMERA_SLOTS = ("base_0_rgb", "left_wrist_0_rgb")
#: the wrist slot the paired protocol arms clear and mask (docs/experiments/2026-12-18-...)
WRIST_SLOT = CAMERA_SLOTS[1]
#: the slot set a wrist-masked arm keeps; equivalent to a zero wrist image with mask False
WRIST_MASKED_SLOTS = (CAMERA_SLOTS[0],)
#: LIBERO's unused third camera slot: openpi feeds it a zero image with mask False, AEFD never fills it
PAD_SLOT = "right_wrist_0_rgb"


def camera_keys(wrist_mask: bool) -> tuple[str, ...]:
    """The image keys ``preprocess`` should read for this wrist setting."""
    return WRIST_MASKED_SLOTS if wrist_mask else CAMERA_SLOTS
#: real action width: a §6 chunk is (H, 7), the model's action width is 32 (openpi pads with zeros)
ACTION_DIM_REAL = 7
#: the two views of a §6 batch
CLEAN = "images_clean"
PERTURBED = "images_perturbed"

# Online photometric ranges, mirroring OpenPI's ``preprocess_observation_pytorch(train=True)``
# (brightness 0.7-1.3, contrast 0.6-1.4, saturation 0.5-1.5) but drawn PER ROW instead of per
# batch, so one row of a DDP micro-batch cannot anchor the draw of the others. Gamma is the
# extra power-law term OpenPI leaves to its own training config.
BRIGHTNESS = (0.7, 1.3)
CONTRAST = (0.6, 1.4)
GAMMA = (0.8, 1.25)
SATURATION = (0.5, 1.5)
#: additive Gaussian noise, sigma on the [-1, 1] scale, for the ``NOISE_PROB`` share of augmented rows
NOISE_SIGMA = 0.02
NOISE_PROB = 0.3
#: index of ``CAMERA_SLOTS[0]`` (agentview): the wrist camera keeps its sensor clean
NOISE_CAMERA = 0


def model_config(*, action_horizon: int = 10, paligemma_variant: str = "gemma_2b",
                 action_expert_variant: str = "gemma_300m", dtype: str = "bfloat16",
                 discrete_state_input: bool | None = None) -> pi0_config.Pi0Config:
    """The pinned pi05_libero config, leaving ``None`` meaning "whatever OpenPI's entry says".

    ``Pi0Config(pi05=True)`` defaults ``discrete_state_input`` to ``self.pi05``, so pi0.5 turns
    the state prompt *on* unless told otherwise, while OpenPI's own ``pi05_libero`` entry turns it
    off explicitly. An override here re-decided that question for every checkpoint this repository
    staged, which is how released weights ended up carrying a contract the released entry does not
    use. ``None`` keeps the official choice; pass a bool only to study the prompt itself, and
    remember that the choice is saved into ``aefd.json`` and honoured unchanged at evaluation.
    """
    base = _config.get_config("pi05_libero").model
    overrides = {"action_horizon": action_horizon, "paligemma_variant": paligemma_variant,
                 "action_expert_variant": action_expert_variant, "dtype": dtype,
                 "pytorch_compile_mode": None}
    if discrete_state_input is not None:
        overrides["discrete_state_input"] = discrete_state_input
    return dataclasses.replace(base, **overrides)


def load_norm_stats(path: str | Path) -> dict:
    """``norm_stats.json``, or the directory holding it."""
    path = Path(path)
    return _normalize.load(path if path.is_dir() else path.parent)


def save_norm_stats(directory: str | Path, norm_stats: dict) -> Path:
    """Write ``norm_stats.json`` where ``serve_policy.py`` looks for it."""
    _normalize.save(directory, norm_stats)
    return Path(directory) / "norm_stats.json"


def strip_root_prefix(state: dict[str, torch.Tensor], model: PI0Pytorch) -> dict[str, torch.Tensor]:
    """``state`` with a single enclosing root removed when that is what its saver wrote.

    OpenPI's own converter writes bare parameter names. ``lerobot/pi05_libero*`` holds the very
    same pi0.5 under one ``model.`` root, because in LeRobot the policy is an ``nn.Module``
    attribute named ``model``. Only a checkpoint whose every key carries the prefix *and* whose
    stripped names actually hit the model is re-rooted; anything else is handed back untouched, so
    ``load_state_dict`` still reports it as a genuine mismatch instead of a silent zero match.
    """
    expected = set(model.state_dict())
    if expected & set(state):
        return state
    for prefix in ("model.",):
        if state and all(name.startswith(prefix) for name in state):
            stripped = {name[len(prefix):]: value for name, value in state.items()}
            if expected & set(stripped):
                return stripped
    return state


def build_model(config: pi0_config.Pi0Config, weights: str | Path, device, *, attention: str = "sdpa",
                precision: str = "bf16") -> PI0Pytorch:
    """Load a CPU-mapped checkpoint into the model's preallocated device tensors.

    The constructor sets the parameter dtypes. Loading by copy casts mixed
    checkpoint tensors as needed without allocating a second model on the GPU.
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
    state = strip_root_prefix(safetensors.torch.load_file(str(path), device="cpu"), model)
    # Base stores the tied embedding as lm_head. Some EMA files store both.
    # Restore the embedding once and let PaliGemma tie the unused head below.
    head = "paligemma_with_expert.paligemma.lm_head.weight"
    embedding = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    if head in state:
        state.setdefault(embedding, state.pop(head))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"unexpected keys in {path}: {unexpected[:5]}...")
    missing = [name for name in missing if name != head]
    if missing:
        raise ValueError(f"{path} does not define {missing[:5]}...")
    model.paligemma_with_expert.paligemma.tie_weights()
    # One dtype for the whole model, as openpi's *training* runs one dtype: `scripts/train.py` casts
    # the parameters to bfloat16 and `restore_params(..., dtype=bfloat16)` restores them that way.
    # The mixed-precision list in `to_bfloat16_for_selected_params` (vision patch/position
    # embeddings and the normalisations back to float32) belongs to their *PyTorch inference* port:
    # there the images arrive as float32, so the vision patch embedding has to be float32 to run at
    # all. Applying it to a training run with bf16 inputs mixes the vision path's dtypes and the
    # encoder's bf16 matmuls reject the float32 activations.
    model.to(dtype=torch.bfloat16 if precision == "bf16" else torch.float32)
    set_attention(model, attention)
    return model


def freeze_unused_parameters(model) -> list[str]:
    """Freeze parameters the action-expert flow pass never reaches.

    The action head reads only the expert suffix, so the last VLM layer's attention output
    projection and MLP, its post-attention norm, the VLM final norm and the expert ``lm_head``
    never receive a gradient.  Freezing them is mathematically identical (their gradient was
    already absent) and lets DDP disable its per-step unused-parameter graph search.
    """
    prefix = "paligemma_with_expert.paligemma.model.language_model"
    layers = set()
    for name, _ in model.named_parameters():
        if name.startswith(prefix + ".layers."):
            index = name[len(prefix) + len(".layers."):].split(".", 1)[0]
            if index.isdigit():
                layers.add(int(index))
    if not layers:
        raise RuntimeError("could not locate the VLM layers to freeze unused parameters")
    last = max(layers)
    frozen = []
    for name, parameter in model.named_parameters():
        if (name in {f"{prefix}.norm.weight", "paligemma_with_expert.gemma_expert.lm_head.weight"}
                or name.startswith((f"{prefix}.layers.{last}.self_attn.o_proj.",
                                    f"{prefix}.layers.{last}.mlp.",
                                    f"{prefix}.layers.{last}.post_attention_layernorm."))):
            parameter.requires_grad_(False)
            frozen.append(name)
    return sorted(frozen)


@functools.lru_cache(maxsize=4096)
def _tokenize_cached(tokenizer: PaligemmaTokenizer, prompt: str) -> tuple[np.ndarray, np.ndarray]:
    """Cache canonical/paraphrased prompt tokenization when discrete state is off."""
    tokens, mask = tokenizer.tokenize(prompt, None)
    return np.asarray(tokens), np.asarray(mask)


@functools.lru_cache(maxsize=2)
def make_tokenizer(max_token_len: int) -> PaligemmaTokenizer:
    return PaligemmaTokenizer(max_token_len)


def device_tensor(value, device, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Transfer loader tensors at their storage dtype and cast pixels on the destination."""
    target = torch.device(device)
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(np.asarray(value))
    if value.device.type == "cpu" and target.type == "cuda":
        value = value.to(device=target, non_blocking=True)
    return value.to(device=target, dtype=dtype)


def pad_to_action_width(tensor: torch.Tensor, action_dim: int) -> torch.Tensor:
    """Zeros out to the model's action width, as openpi's ``PadStatesAndActions`` does."""
    return torch.nn.functional.pad(tensor, (0, action_dim - tensor.shape[-1]))


def color_protected(prompts: Sequence[str], device) -> torch.Tensor:
    """``(B,)`` bool: rows whose instruction names a colour.

    A saturation shift on "the red mug" changes the referent of the label, so such a row is
    never desaturated -- the offline cache makes the same exception, and a policy taught to
    call a now-cyan mug "red" carries a language error the loss cannot see.
    """
    return device_tensor([bool(tokens(prompt) & COLOR_TERMS) for prompt in prompts], device, torch.bool)


def _uniform(shape: tuple[int, ...], bounds: tuple[float, float], *, device: torch.device,
             generator: torch.Generator | None) -> torch.Tensor:
    """``shape`` draws from ``U[bounds]`` in one op; a scalar range is passed as ``(x, x)``."""
    low, high = bounds
    return torch.rand(shape, device=device, generator=generator) * (high - low) + low


def augment_perturbed_images(pixels: torch.Tensor, *, apply_mask: torch.Tensor,
                             color_protected: torch.Tensor,
                             generator: torch.Generator | None = None) -> torch.Tensor:
    """Photometric/sensor augmentation of ``(B, 2, 3, H, W)`` pixels in ``[-1, 1]``.

    Every row gets its own parameters, but only rows whose ``apply_mask`` is True are
    augmented: the final ``torch.where`` hands the rest back bit-for-bit. Nothing here
    calls ``.item()``, syncs, or branches on a tensor value -- it runs inside the training step,
    where one host sync stalls the step for longer than the augmentation costs, and a
    data-dependent ``if`` is a graph break for ``torch.compile``.
    """
    shape = (pixels.shape[0], 1, 1, 1, 1)
    device = pixels.device
    brightness = _uniform(shape, BRIGHTNESS, device=device, generator=generator)
    contrast = _uniform(shape, CONTRAST, device=device, generator=generator)
    gamma = _uniform(shape, GAMMA, device=device, generator=generator)
    # drawn even when every row is protected: skipping a draw would move every later draw of the
    # stream, so the same seed would stop reproducing the same batch
    saturation = _uniform(shape, SATURATION, device=device, generator=generator)
    saturation = torch.where(color_protected.view(shape), torch.ones_like(saturation), saturation)
    sigma = _uniform(shape, (0.0, NOISE_SIGMA), device=device, generator=generator)
    sigma = sigma * (torch.rand(shape, device=device, generator=generator) < NOISE_PROB).to(pixels.dtype)

    x = (pixels + 1.0) / 2.0
    x = x * brightness
    mean = x.mean(dim=(2, 3, 4), keepdim=True)
    x = (x - mean) * contrast + mean
    x = x.clamp(0.0, 1.0).pow(gamma)
    gray = x.mean(dim=2, keepdim=True)
    x = gray + (x - gray) * saturation
    x = x * 2.0 - 1.0
    noise = torch.randn(x.shape, device=device, dtype=x.dtype, generator=generator) * sigma
    camera = (torch.arange(x.shape[1], device=device) == NOISE_CAMERA).to(x.dtype).view(1, -1, 1, 1, 1)
    x = (x + noise * camera).clamp(-1.0, 1.0)
    return torch.where(apply_mask.view(shape), x, pixels)


def color_jitter_images(pixels: torch.Tensor, *, generator: torch.Generator | None = None) -> torch.Tensor:
    """Independent per-row RGB color jitter on ``(B, 3, H, W)`` pixels in ``[-1, 1]``.

    The v3 paired protocol applies this to every row of both branches separately:
    brightness +/-0.3, contrast +/-0.4, saturation +/-0.5, no gamma, noise,
    crop, rotation or sensor transform.  Each row (and therefore each view of a
    pair) draws its own three factors; no host sync or value-dependent branch.
    """
    if pixels.ndim != 4 or pixels.shape[1] != 3:
        raise ValueError(f"color jitter requires [N, 3, H, W] pixels, got {tuple(pixels.shape)}")
    shape = (pixels.shape[0], 1, 1, 1)
    device = pixels.device
    brightness = _uniform(shape, BRIGHTNESS, device=device, generator=generator)
    contrast = _uniform(shape, CONTRAST, device=device, generator=generator)
    saturation = _uniform(shape, SATURATION, device=device, generator=generator)
    x = (pixels + 1.0) / 2.0
    x = x * brightness
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * contrast + mean
    x = x.clamp(0.0, 1.0)
    gray = x.mean(dim=1, keepdim=True)
    x = gray + (x - gray) * saturation
    return (x.clamp(0.0, 1.0) * 2.0 - 1.0).to(dtype=pixels.dtype)


@dataclasses.dataclass(frozen=True)
class Augmentation:
    """Row masks and an optional per-microbatch seed for replaying the same pixels in calibration."""

    rows: torch.Tensor
    color_protected: torch.Tensor
    replay_seed: int | None = None

    def __call__(self, pixels: torch.Tensor) -> torch.Tensor:
        generator = None
        if self.replay_seed is not None:
            # Reset a local generator on every call. Reusing a generator object would
            # advance its state between the two gradient measurements.
            generator = torch.Generator(device=pixels.device).manual_seed(self.replay_seed)
        return augment_perturbed_images(pixels, apply_mask=self.rows, color_protected=self.color_protected,
                                        generator=generator)


def online_augmentation(clean: torch.Tensor, prompts: Sequence[str], prob: float,
                        device, *, replay: bool = False) -> Augmentation | None:
    """The batch's online row draw, or ``None`` when it is off; True in ``clean`` suppresses rows."""
    if prob <= 0.0:
        return None
    return Augmentation(rows=(~clean) & (torch.rand(clean.shape, device=device) < prob),
                        color_protected=color_protected(prompts, device),
                        replay_seed=int(torch.randint(2**63 - 1, (), device="cpu")) if replay else None)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _TorchObservation(_model.Observation[torch.Tensor]):
    """OpenPI observation with fixed PyTorch field checks for the LIBERO batch.

    OpenPI's generic jaxtyping constructor inspects the Python stack and compiles
    a type checker on every call. These tensors already have known dtypes and
    layouts. Validate the batch dimensions locally, without changing OpenPI's
    global type checking or its pytree interface.
    """

    def __post_init__(self):
        rows = self.state.shape[0]
        if self.state.ndim != 2 or self.tokenized_prompt.ndim != 2 or self.tokenized_prompt.shape[0] != rows:
            raise ValueError("state and prompt must be matrices with the same batch size")
        if self.tokenized_prompt_mask.shape != self.tokenized_prompt.shape:
            raise ValueError("prompt and token mask shapes differ")
        for key, pixels in self.images.items():
            if pixels.ndim != 4 or pixels.shape[:2] != (rows, 3) or self.image_masks[key].shape != (rows,):
                raise ValueError(f"expected [B, 3, H, W] pixels and [B] mask for {key}")


@dataclasses.dataclass(frozen=True)
class Inputs:
    """A §6 batch dict as openpi model inputs.

    Every number comes from the batch exactly as the data path wrote it (§6): uint8 224² frames in
    the two camera slots plus the masked zero slot pi05_libero leaves empty, the state in dataset
    raw simulator space (quantile-normalised once here, as in evaluation), and
    actions already q99-normalised, which only get padded to the model's action width.
    """

    norm_stats: dict
    action_dim: int = 32
    max_token_len: int = 200
    #: pi0.5 carries proprioception as discrete tokens inside the prompt ("Task: ..., State: ...").
    #: Must match the checkpoint's input contract; pi0.5 has no other state input path.
    discrete_state: bool = True
    #: wrist-masked protocol: the wrist slot is zeroed and marked invalid (training and eval)
    wrist_mask: bool = False
    #: training-only guard: raise rather than silently truncate a prompt at a short token limit
    reject_truncation: bool = False
    #: Closed prompt bank only. Remap before H2D, including padded positions.
    token_lookup: np.ndarray | None = dataclasses.field(default=None, repr=False, compare=False)
    packed_token_len: int | None = None

    def _raw_pixels(self, value) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(np.asarray(value))
        # A wrist-masked input never carries the wrist plane past the host; a two-camera batch
        # still works, the second plane is simply never copied to the device.
        if self.wrist_mask and value.ndim == 5 and value.shape[1] > 1:
            value = value[:, :1]
        return value

    def _view_pixels(self, value, device) -> torch.Tensor:
        return device_tensor(self._raw_pixels(value), device, torch.float32).div_(127.5).sub_(1.0)

    def _images(self, pixels: torch.Tensor):
        """Per-slot images and masks from ``(rows, cameras, 3, H, W)`` pixels in ``[-1, 1]``."""
        rows = pixels.shape[0]
        base = pixels[:, 0]
        images = {CAMERA_SLOTS[0]: base}
        masks = {CAMERA_SLOTS[0]: torch.ones(rows, dtype=torch.bool, device=pixels.device)}
        # The cleared wrist and padding slots are never mutated; one zero tensor and one
        # empty mask serve both slots, halving the per-microbatch zero-fill allocations.
        zero = torch.zeros_like(base)
        empty = torch.zeros(rows, dtype=torch.bool, device=pixels.device)
        if self.wrist_mask:
            # A zero wrist image with mask False is the paired protocol's cleared input; the
            # wrist-masked VelocityNet also drops the slot from preprocessing entirely.
            images[WRIST_SLOT] = zero
            masks[WRIST_SLOT] = empty
        else:
            if pixels.shape[1] < len(CAMERA_SLOTS):
                raise ValueError(
                    f"wrist inputs are enabled but the batch carries {pixels.shape[1]} camera(s)")
            images[WRIST_SLOT] = pixels[:, 1]
            masks[WRIST_SLOT] = torch.ones(rows, dtype=torch.bool, device=pixels.device)
        images[PAD_SLOT] = zero
        masks[PAD_SLOT] = empty
        return images, masks

    def observation(self, batch: dict, *, image_key: str, device,
                    augment: Augmentation | None = None) -> _model.Observation:
        """The batch's ``image_key`` view (``images_clean`` or ``images_perturbed``) as an Observation.

        ``augment`` is ``None`` for every evaluation and clean-reference call, which leaves those
        inputs bit-for-bit what they were before online augmentation existed.
        """
        pixels = self._view_pixels(batch[image_key], device)
        if augment is not None:
            pixels = augment(pixels)
        images, masks = self._images(pixels)
        normalised = self.normalised_state(batch["state"], device)
        tokens, token_mask = self.prompt(batch["prompt"], device,
                                         normalised.cpu().numpy() if self.discrete_state else None)
        return _TorchObservation(images=images, image_masks=masks,
                                 state=pad_to_action_width(normalised, self.action_dim),
                                 tokenized_prompt=tokens, tokenized_prompt_mask=token_mask)

    def paired_observation(self, batch: dict, *, device) -> _model.Observation:
        """Both branches as one ``(2 * B,)`` observation: clean rows first, perturbed rows second.

        The two rows of a pair share the normalised state tensor and padded action-width layout,
        each encodes its own instruction (canonical for clean, the fixed paraphrase for
        perturbed) and each carries its own images.  One host-to-device copy and one
        normalisation kernel cover both branches, which is what lets the whole pair run as one
        batched model forward.
        """
        if "images_paired" in batch:
            pixels = self._view_pixels(batch["images_paired"], device)
        else:
            raw = torch.cat((self._raw_pixels(batch[CLEAN]), self._raw_pixels(batch[PERTURBED])), dim=0)
            pixels = self._view_pixels(raw, device)
        images, masks = self._images(pixels)
        normalised = self.normalised_state(batch["state"], device)
        states = pad_to_action_width(normalised, self.action_dim).repeat(2, 1)
        tokens, token_mask = self._paired_prompt(
            batch["prompt"], batch["prompt_perturbed"], device,
            normalised.cpu().numpy() if self.discrete_state else None)
        return _TorchObservation(images=images, image_masks=masks, state=states,
                                 tokenized_prompt=tokens, tokenized_prompt_mask=token_mask)

    def paired_camera_observation(self, batch: dict, *, device, color_jitter: bool = True,
                                  generator: torch.Generator | None = None,
                                  dual_prompt: bool = False) -> _model.Observation:
        """V3 observations share one sampled instruction and draw independent color jitter.

        Clean rows come first and perturbed rows second (the paired loader's order).
        By default the instruction is built from ``batch["prompt"]`` twice, never from
        ``prompt_perturbed``, preserving the v3 shared-prompt contract even if a caller
        supplies a different second prompt.  ``dual_prompt=True`` opts into the
        single-factor language axis, encoding clean prompts first and perturbed prompts
        second (matching the packed image order).  Color jitter runs once over all
        ``2B`` rows when enabled; single-factor axis mode disables it per-axis.
        """
        if "images_paired" in batch:
            pixels = self._view_pixels(batch["images_paired"], device)
        else:
            raw = torch.cat((self._raw_pixels(batch[CLEAN]), self._raw_pixels(batch[PERTURBED])), dim=0)
            pixels = self._view_pixels(raw, device)
        if pixels.ndim != 5 or pixels.shape[1] != 1 or not self.wrist_mask:
            raise ValueError("v3 requires wrist-masked [2B, 1, 3, H, W] images")
        if color_jitter:
            # Remove the camera axis before drawing [2B, 1, 1, 1] factors.
            # Broadcasting those over 5-D pixels would mix the views.
            pixels = color_jitter_images(pixels[:, 0], generator=generator).unsqueeze(1)
        images, masks = self._images(pixels)
        normalised = self.normalised_state(batch["state"], device)
        states = pad_to_action_width(normalised, self.action_dim).repeat(2, 1)
        states_for_prompt = normalised.cpu().numpy() if self.discrete_state else None
        if dual_prompt and batch["prompt"] != batch["prompt_perturbed"]:
            tokens, token_mask = self._paired_prompt(
                batch["prompt"], batch["prompt_perturbed"], device, states_for_prompt)
        else:
            tokens, token_mask = self.prompt(batch["prompt"], device, states_for_prompt)
            tokens, token_mask = tokens.repeat(2, 1), token_mask.repeat(2, 1)
        return _TorchObservation(images=images, image_masks=masks, state=states,
                                 tokenized_prompt=tokens, tokenized_prompt_mask=token_mask)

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

    def _prompt_arrays(self, prompts, states=None, *, check_limit=True) -> tuple[np.ndarray, np.ndarray]:
        # A completely full mask can be an exact fit. Ask for one extra
        # position so truncation is distinguishable without a second encode.
        tokenizer = make_tokenizer(self.max_token_len + int(self.reject_truncation))
        if states is None:
            tokens, masks = zip(*[_tokenize_cached(tokenizer, prompt) for prompt in prompts], strict=True)
        else:
            pairs = [tokenizer.tokenize(prompt, state)
                     for prompt, state in zip(prompts, states, strict=True)]
            tokens, masks = zip(*pairs, strict=True)
        ids, valid = np.stack(tokens), np.stack(masks)
        if self.reject_truncation:
            if check_limit and valid[:, self.max_token_len:].any():
                raise ValueError(f"prompt exceeds the {self.max_token_len}-token training limit")
            ids, valid = ids[:, :self.max_token_len], valid[:, :self.max_token_len]
        if self.packed_token_len is not None:
            width = self.packed_token_len
            if valid[:, width:].any() or (valid[:, 1:] & ~valid[:, :-1]).any():
                raise ValueError("packed attention requires right-padded prompts within the fixed bank width")
            ids, valid = ids[:, :width], valid[:, :width]
        if self.token_lookup is not None:
            if ids.min() < 0 or ids.max() >= len(self.token_lookup):
                raise ValueError("token outside the pretrained vocabulary")
            ids = self.token_lookup[ids]
            if ids.min() < 0:
                raise ValueError("token outside the fixed training prompt bank")
        return np.ascontiguousarray(ids), np.ascontiguousarray(valid)

    def prompt(self, prompts, device, states=None) -> tuple[torch.Tensor, torch.Tensor]:
        """openpi's ``TokenizePrompt``.

        ``states`` is the normalised state, one row per prompt, and is only consumed when
        ``discrete_state`` is set: the tokenizer then writes ``Task: ..., State: <8 numbers>;`` into
        the prompt, which is what pi0.5's discrete-state format is.
        """
        tokens, masks = self._prompt_arrays(prompts, states)
        return (device_tensor(tokens, device, torch.int64),
                device_tensor(masks, device, torch.bool))

    def _paired_prompt(self, canonical, paraphrased, device, states=None):
        """Canonical prompt rows followed by paraphrased rows, in one host-to-device copy."""
        if len(canonical) != len(paraphrased):
            raise ValueError("each clean prompt requires a perturbed prompt")
        paired_states = None if states is None else [*states, *states]
        return self.prompt([*canonical, *paraphrased], device, paired_states)

    def bank_arrays(self, bank: dict[str, list[str]], *, check_limit: bool = False) -> tuple[np.ndarray, np.ndarray]:
        # Unused rewrites are allowed. Enforce the truncation guard on actual
        # sampled training and diagnostic prompts, just as in dense training.
        prompts = [*bank, *(text for rewrites in bank.values() for text in rewrites)]
        return self._prompt_arrays(prompts, check_limit=check_limit)

    def with_packed_prompts(self, bank: dict[str, list[str]]) -> Inputs:
        """Trim only all-padding columns, keeping one static width for every rank."""
        _, mask = self.bank_arrays(bank)
        width = (int(mask.sum(axis=1).max()) + 15) // 16 * 16
        return dataclasses.replace(self, packed_token_len=min(width, self.max_token_len))


@dataclasses.dataclass(eq=False)
class TrainingVocabulary:
    """The action loss only uses the tied embedding as a lookup, never for logits.

    Keep the full pretrained table outside parameters and buffers so DDP doesn't
    reduce or broadcast it. The exporter replaces the active rows on each save.
    """

    full: torch.Tensor
    rows: torch.Tensor
    weight: torch.nn.Parameter

    @torch.no_grad()
    def expand(self, values: torch.Tensor) -> torch.Tensor:
        return self.full.index_copy_(0, self.rows, values.to(self.full))


def compact_prompt_embeddings(model, inputs: Inputs, bank: dict[str, list[str]], *,
                              max_lr: float, weight_decay: float) -> Inputs:
    """Use all reachable rows, preserving their order, gradients and Adam history.

    Only valid from Base with a fixed bank and no discrete state. Unused rows
    have zero moments and the AdamW decay multiplier must round to one in FP32.
    """
    if inputs.discrete_state or not bank or np.float32(1 - max_lr * weight_decay) != 1:
        return inputs
    if inputs.token_lookup is not None or hasattr(model, "_training_vocabulary"):
        raise ValueError("prompt vocabulary already compacted")
    pali = model.paligemma_with_expert.paligemma
    embedding = pali.language_model.embed_tokens
    head = pali.lm_head
    if head.weight is not embedding.weight or head.bias is not None or not embedding.weight.requires_grad:
        return inputs
    ids, _ = inputs.bank_arrays(bank)
    if embedding.padding_idx is not None:
        ids = np.append(ids, embedding.padding_idx)
    active = np.unique(ids)
    full = embedding.weight.detach()
    if active[0] < 0 or active[-1] >= len(full):
        raise ValueError("prompt bank exceeds pretrained vocabulary")
    if len(active) == len(full):
        return inputs
    lookup = np.full(len(full), -1, dtype=np.int64)
    lookup[active] = np.arange(len(active))
    rows = torch.as_tensor(active, dtype=torch.long, device=full.device)
    weight = torch.nn.Parameter(full.index_select(0, rows))
    embedding.weight = head.weight = weight
    embedding.num_embeddings = head.out_features = len(active)
    if embedding.padding_idx is not None:
        embedding.padding_idx = int(lookup[embedding.padding_idx])
    model._training_vocabulary = TrainingVocabulary(full, rows, weight)
    return dataclasses.replace(inputs, token_lookup=lookup)


def repeat_observation(observation: _model.Observation, count: int) -> _model.Observation:
    """Every row of ``observation`` repeated ``count`` times in order (row ``b`` -> rows ``b*count`` on)."""
    return jax.tree.map(lambda x: x.repeat_interleave(count, dim=0), observation)


def sample_actions(model: PI0Pytorch, observation: _model.Observation, *, seeds: int = 8, num_steps: int = 10,
                   generator: torch.Generator | None = None,
                   image_keys: Sequence[str] | None = None, sampler=None) -> torch.Tensor:
    """``seeds`` action chunks per row: ``(B, K, H, 7)`` normalised, from ONE forward of B*K rows.

    Evaluation uses one seed per row. Repeated draws are batched into B*K rows;
    the visited flow states are dropped. No action sampling occurs during training.
    """
    rows = observation.state.shape[0]
    action_horizon, action_dim = model.config.action_horizon, model.config.action_dim
    noise = torch.randn((rows * seeds, action_horizon, action_dim), dtype=torch.float32,
                        device=observation.state.device, generator=generator)
    # Keep the existing image layout, even for one seed. Camera slices can be strided.
    obs = repeat_observation(observation, seeds)
    generate = sample_with_path if sampler is None else sampler
    chunks, _, _ = generate(model, obs, noise, num_steps=num_steps, image_keys=image_keys, collect_path=False)
    return chunks[..., :ACTION_DIM_REAL].reshape(rows, seeds, action_horizon, ACTION_DIM_REAL)
