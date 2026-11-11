"""openpi's pi05_libero model inputs, with the reference frame in the third image slot.

``LiberoRefInputs`` is openpi's ``LiberoInputs`` followed by one change: when a sample carries
``observation/reference``, that frame goes into ``right_wrist_0_rgb`` (the slot LIBERO leaves
as a masked zero image) and its mask is set by ``observation/reference_on``. Without a
reference the output is byte-identical to ``LiberoInputs``, which is what makes a trained
student an ordinary ``pi05_libero`` checkpoint that the official server and client can run.

The teacher and the student of one sample differ only in that mask, so the trainer builds
the teacher observation by flipping it (``with_reference_mask``).
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.policies import libero_policy
from openpi.shared import normalize as _normalize
from openpi.training import config as _config

from opsd import REFERENCE_SLOT

#: openpi's asset id for LIBERO norm stats; the official server looks for it in a checkpoint.
ASSET_ID = "physical-intelligence/libero"
ACTION_DIM_REAL = 7


def model_config(action_horizon: int = 10, *, paligemma_variant: str = "gemma_2b",
                 action_expert_variant: str = "gemma_300m", dtype: str = "bfloat16") -> pi0_config.Pi0Config:
    """openpi's ``pi05_libero`` model: horizon 10, state not in the prompt, max_token_len 200.

    ``pytorch_compile_mode=None``: openpi's default ("max-autotune") wraps ``sample_actions`` in
    ``torch.compile``; nothing here calls it (``flow.sample_with_path`` replaces it), and the
    compile would only cost start-up time in the tests that compare against it.
    """
    return pi0_config.Pi0Config(pi05=True, action_horizon=action_horizon, discrete_state_input=False,
                                paligemma_variant=paligemma_variant, action_expert_variant=action_expert_variant,
                                dtype=dtype, pytorch_compile_mode=None)


@dataclasses.dataclass(frozen=True)
class LiberoRefInputs(_transforms.DataTransformFn):
    model_type: _model.ModelType = _model.ModelType.PI05

    def __call__(self, data: dict) -> dict:
        reference = data.get("observation/reference")
        reference_on = bool(data.get("observation/reference_on", reference is not None))
        inputs = libero_policy.LiberoInputs(model_type=self.model_type)(data)
        if reference is not None:
            inputs["image"][REFERENCE_SLOT] = libero_policy._parse_image(reference)  # noqa: SLF001
            inputs["image_mask"][REFERENCE_SLOT] = np.bool_(reference_on)
        return inputs


def load_norm_stats(path: str | Path) -> dict[str, _transforms.NormStats]:
    """Norm stats from a ``norm_stats.json`` file or a directory containing one."""
    path = Path(path)
    return _normalize.load(path if path.is_dir() else path.parent)


def save_norm_stats(directory: str | Path, stats: dict[str, _transforms.NormStats]) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _normalize.save(directory, stats)
    return directory / "norm_stats.json"


def norm_stats_digest(stats: dict[str, _transforms.NormStats]) -> str:
    """Short fingerprint, stored with every rollout: recorded flow states live in the normalised
    space, so a rollout may only be trained on with the statistics it was sampled under."""
    import hashlib

    payload = {k: {f: np.asarray(getattr(v, f)).round(6).tolist() for f in ("mean", "std", "q01", "q99")
                   if getattr(v, f) is not None} for k, v in sorted(stats.items())}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def compute_norm_stats(states: np.ndarray, actions: np.ndarray) -> dict[str, _transforms.NormStats]:
    """Exact per-dimension mean/std/q01/q99 (openpi's ``RunningStats`` approximates the quantiles
    with histograms; on a few-shot subset the exact values are cheap)."""
    def stats(x):
        x = np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1])
        return _transforms.NormStats(mean=x.mean(0), std=x.std(0), q01=np.quantile(x, 0.01, axis=0),
                                     q99=np.quantile(x, 0.99, axis=0))

    return {"state": stats(states), "actions": stats(actions)}


def input_transform(cfg: pi0_config.Pi0Config, norm_stats) -> _transforms.DataTransformFn:
    """Raw LIBERO sample -> model input dict, exactly openpi's pi05_libero chain."""
    return _transforms.compose([
        LiberoRefInputs(model_type=cfg.model_type),
        _transforms.Normalize(norm_stats, use_quantiles=True),
        *_config.ModelTransformFactory()(cfg).inputs,
    ])


def output_transform(norm_stats) -> _transforms.DataTransformFn:
    return _transforms.compose([
        _transforms.Unnormalize(norm_stats, use_quantiles=True),
        libero_policy.LiberoOutputs(),
    ])


def collate(items: list[dict]) -> dict:
    """Stack a list of (nested) sample dicts into torch tensors."""
    def stack(*xs):
        return torch.from_numpy(np.stack([np.asarray(x) for x in xs]))

    import jax

    return jax.tree.map(stack, *items)


def to_observation(batch: dict, device) -> _model.Observation:
    """A collated batch (uint8 images) -> openpi ``Observation`` on ``device``."""
    data = {
        "image": {k: v.to(device, non_blocking=True) for k, v in batch["image"].items()},
        "image_mask": {k: v.to(device, non_blocking=True) for k, v in batch["image_mask"].items()},
        "state": batch["state"].to(device, non_blocking=True).float(),
        "tokenized_prompt": batch["tokenized_prompt"].to(device, non_blocking=True),
        "tokenized_prompt_mask": batch["tokenized_prompt_mask"].to(device, non_blocking=True),
    }
    return _model.Observation.from_dict(data)


def with_reference_mask(observation: _model.Observation, mask: torch.Tensor) -> _model.Observation:
    """The same observation with the reference slot's mask replaced (the teacher's view)."""
    masks = dict(observation.image_masks)
    masks[REFERENCE_SLOT] = mask.to(device=masks[REFERENCE_SLOT].device, dtype=torch.bool)
    return dataclasses.replace(observation, image_masks=masks)


def select(observation: _model.Observation, index: torch.Tensor) -> _model.Observation:
    """Rows ``index`` of an observation."""
    import jax

    return jax.tree.map(lambda x: x[index], observation)
