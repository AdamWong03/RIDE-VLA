"""OpenPI-compatible student and EMA checkpoint export."""
from __future__ import annotations

import json
import shutil
import struct
import sys
from collections import defaultdict
from pathlib import Path

import safetensors.torch
import torch

from aefd.model import save_norm_stats

#: openpi's asset id for LIBERO; the evaluation client reads norm stats under it
ASSET_ID = "physical-intelligence/libero"


def state_dict_for_saving(model, *, shadows: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """Every tensor, with tied pairs un-shared, so a strict loader sees all keys."""
    averages = ({p.data_ptr(): shadows[name] for name, p in model.named_parameters() if name in shadows}
                if shadows is not None else {})
    seen: set[int] = set()
    out: dict[str, torch.Tensor] = {}
    vocabulary = getattr(model, "_training_vocabulary", None)
    for name, tensor in model.state_dict(keep_vars=True).items():
        ptr = tensor.data_ptr()
        value = averages.get(ptr, tensor)
        if vocabulary is not None and tensor is vocabulary.weight:
            value = vocabulary.expand(value)
            # Subsequent exports overwrite the staging rows in the full table.
            if value.device.type == "cpu":
                value = value.clone()
        cpu = value.detach().to(dtype=tensor.dtype).cpu().contiguous()
        # A gathered EMA can already be on the CPU at the checkpoint dtype.
        # In that case .cpu() would leave tied keys sharing storage.
        if cpu.data_ptr() in seen:
            cpu = cpu.clone()
        seen.add(cpu.data_ptr())
        out[name] = cpu
    return out


def state_dict_for_ema(ema, template) -> dict[str, torch.Tensor] | None:
    """Return the complete CPU state dict on the writer and None on other EMA shards."""
    shadows = ema.checkpoint_shadows(template)
    return None if shadows is None else state_dict_for_saving(template, shadows=shadows)


@torch.no_grad()
def _stream_weights(path: Path, model, shadows=(), *, chunk_bytes: int = 32 * 2**20) -> None:
    """Write one safetensors file without staging the entire model twice on the host.

    The installed safetensors.save_file builds a Python bytes object per tensor
    before writing anything. Here only the JSON index and one CPU chunk are live.
    Frozen parameters and buffers come from the template. Tied keys get separate
    file ranges but share a single broadcast.
    """
    if sys.byteorder != "little":
        raise RuntimeError("streaming safetensors requires a little-endian host")
    types = {torch.float64: "F64", torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16",
             torch.int64: "I64", torch.int32: "I32", torch.int16: "I16", torch.int8: "I8",
             torch.uint8: "U8", torch.bool: "BOOL"}
    # keep_vars retains parameter identity across tied keys, including empty
    # tensors and views with the same starting address but different shapes.
    state = model.state_dict(keep_vars=True)
    vocabulary = getattr(model, "_training_vocabulary", None)
    header = {"__metadata__": {"format": "pt"}}
    aliases = defaultdict(list)
    offset = 0
    for key in sorted(state, key=lambda k: -state[k].element_size()):
        tensor = state[key]
        aliases[id(tensor)].append(key)
        if vocabulary is not None and tensor is vocabulary.weight:
            tensor = vocabulary.full
        end = offset + tensor.nbytes
        header[key] = {"dtype": types[tensor.dtype], "shape": list(tensor.shape), "data_offsets": [offset, end]}
        offset = end
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(encoded)))
        stream.write(encoded)
        start = stream.tell()

        def write(key, value):
            if vocabulary is not None and state[key] is vocabulary.weight:
                value = vocabulary.expand(value)
            position = start + header[key]["data_offsets"][0]
            if stream.tell() != position:
                stream.seek(position)
            flat = value.detach().contiguous().view(-1)
            for part in flat.split(max(1, chunk_bytes // flat.element_size())):
                stream.write(memoryview(part.cpu().view(torch.uint8).numpy()))

        for name, shadow in shadows:
            for key in aliases.pop(id(state[name])):
                write(key, shadow)
            del shadow
        for names in aliases.values():
            for key in names:
                write(key, state[key])
        if stream.seek(0, 2) != start + offset:
            raise OSError("unexpected safetensors output size")


def _save(write_weights, out: Path, name: str, norm_stats, meta: dict) -> Path:
    """Write an OpenPI PyTorch checkpoint directory atomically."""
    final = out / name
    tmp = out / f".tmp_{name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    write_weights(tmp / "model.safetensors")
    save_norm_stats(tmp / "assets" / ASSET_ID, norm_stats)
    (tmp / "aefd.json").write_text(json.dumps(meta, indent=1, default=str))
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return final


def save_checkpoint(state: dict[str, torch.Tensor], out: Path, name: str, norm_stats, meta: dict) -> Path:
    return _save(lambda path: safetensors.torch.save_file(state, str(path), metadata={"format": "pt"}),
                 out, name, norm_stats, meta)


def save_student(model, out: Path, name: str, norm_stats, meta: dict) -> Path:
    if meta.get("fixed_pairing"):
        return _save(lambda path: _stream_weights(path, model), out, name, norm_stats, meta)
    return save_checkpoint(state_dict_for_saving(model), out, name, norm_stats, meta)


def save_ema(ema, template, out: Path, name: str, norm_stats, meta: dict) -> Path | None:
    if meta.get("fixed_pairing"):
        shadows = ema.iter_checkpoint_shadows(template)
        if ema.world > 1 and torch.distributed.get_rank() != 0:
            # Only rank zero yields tensors, but every owner must participate.
            for _ in shadows:
                pass
            return None
        return _save(lambda path: _stream_weights(path, template, shadows),
                     out, name, norm_stats, meta | {"weights": "ema"})
    state = state_dict_for_ema(ema, template)
    return None if state is None else save_checkpoint(state, out, name, norm_stats, meta | {"weights": "ema"})
