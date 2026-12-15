"""OpenPI-compatible student and EMA checkpoint export."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import safetensors.torch
import torch

from ecsd.model import save_norm_stats

#: openpi's asset id for LIBERO; the evaluation client reads norm stats under it
ASSET_ID = "physical-intelligence/libero"


def state_dict_for_saving(model) -> dict[str, torch.Tensor]:
    """Every tensor, with tied pairs un-shared, so a strict loader sees all keys."""
    seen: set[int] = set()
    out: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        shared = tensor.data_ptr() in seen
        seen.add(tensor.data_ptr())
        out[name] = (tensor.detach().cpu().clone() if shared else tensor.detach().cpu()).contiguous()
    return out


def state_dict_for_ema(ema, template) -> dict[str, torch.Tensor]:
    """Un-shared CPU state dict from FP32 shadows plus the template's non-averaged tensors."""
    shadows = dict(zip(ema.keys, ema.shadow, strict=True))
    parameter_ptrs = {p.data_ptr(): shadows[name]
                      for name, p in template.named_parameters() if name in shadows}
    seen: set[int] = set()
    out: dict[str, torch.Tensor] = {}
    for name, tensor in template.state_dict().items():
        if name in shadows:
            value = shadows[name].to(dtype=tensor.dtype).detach().cpu().contiguous()
        elif tensor.data_ptr() in parameter_ptrs:
            value = parameter_ptrs[tensor.data_ptr()].to(dtype=tensor.dtype).detach().cpu().contiguous()
        else:
            shared = tensor.data_ptr() in seen
            value = (tensor.detach().cpu().clone() if shared else tensor.detach().cpu()).contiguous()
        seen.add(tensor.data_ptr())
        out[name] = value
    return out


def save_checkpoint(state: dict[str, torch.Tensor], out: Path, name: str, norm_stats, meta: dict) -> Path:
    """Write an OpenPI PyTorch checkpoint directory atomically."""
    final = out / name
    tmp = out / f".tmp_{name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    safetensors.torch.save_file(state, str(tmp / "model.safetensors"), metadata={"format": "pt"})
    save_norm_stats(tmp / "assets" / ASSET_ID, norm_stats)
    (tmp / "aefd.json").write_text(json.dumps(meta, indent=1, default=str))
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return final


def save_student(model, out: Path, name: str, norm_stats, meta: dict) -> Path:
    return save_checkpoint(state_dict_for_saving(model), out, name, norm_stats, meta)


def save_ema(ema, template, out: Path, name: str, norm_stats, meta: dict) -> Path:
    return save_checkpoint(state_dict_for_ema(ema, template), out, name, norm_stats,
                           meta | {"weights": "ema"})
