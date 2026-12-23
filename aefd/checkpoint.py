"""Publish strict OpenPI checkpoints without holding a second policy in host memory."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

import torch

from aefd.recipe import INPUT_CONTRACT, STATS


@torch.no_grad()
def _stream_weights(path: Path, model, vocabulary) -> str:
    """Stream one copy of each tied tensor. Match safetensors.save_model alias metadata."""
    types = {torch.bfloat16: "BF16", torch.float32: "F32"}
    tensors, names, aliases = {}, {}, {}
    header = {"__metadata__": aliases}
    offset = 0
    for key, p in sorted(model.state_dict(keep_vars=True).items()):
        if id(p) in names:
            aliases[key] = names[id(p)]
            continue
        names[id(p)] = key
        tensor = vocabulary.expand() if p is vocabulary.weight else p.detach()
        tensors[key] = tensor
        end = offset + tensor.nbytes
        header[key] = {"dtype": types[tensor.dtype], "shape": list(tensor.shape), "data_offsets": [offset, end]}
        offset = end
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    preamble = struct.pack("<Q", len(encoded)) + encoded
    digest = hashlib.sha256(preamble)
    with path.open("xb", buffering=4 << 20) as stream:
        stream.write(preamble)
        for tensor in tensors.values():
            for chunk in tensor.view(-1).split(8 << 20):
                payload = memoryview(chunk.cpu().view(torch.uint8).numpy())
                stream.write(payload)
                digest.update(payload)
        stream.flush()
        os.fsync(stream.fileno())
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return digest.hexdigest()


def export(folder: Path, model, vocabulary, init: Path, meta: dict) -> None:
    if folder.exists():
        raise FileExistsError(folder)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staging = Path(tmp)
        weights_sha256 = _stream_weights(staging / "model.safetensors", model, vocabulary)
        (staging / STATS).parent.mkdir(parents=True)
        shutil.copyfile(init / STATS, staging / STATS)
        record = {**meta, "checkpoint": folder.name, "input_contract": INPUT_CONTRACT, "weights_sha256": weights_sha256}
        (staging / "aefd.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        staging.rename(folder)
