"""Build an openpi-PyTorch pi05_base checkpoint from a LeRobot-format export.

The alternative to `scripts/opsd/setup.sh --convert`, for machines where pulling the 8 GB JAX
checkpoint from `OPENPI_BASE_URI` is impractical. The LeRobot export of pi0.5 already uses
openpi's tensor names, so this is a dtype conversion plus one missing tensor: LeRobot's export
omits the PaliGemma text embedding. PaliGemma ties that embedding to its output head, and the head
*is* in the export, so the embedding is recovered from it exactly -- no second checkpoint needed.
`--embed-src` stays for exports that carry neither. Weights are written as bfloat16, matching openpi's converter default, because
`opsd.train` trains every parameter with AdamW in its own dtype: float32 weights need ~52 GB of
weights+gradients+optimizer state, bfloat16 ~26 GB.

    python scripts/opsd/make_base_ckpt.py \
        --src /path/to/lerobot-pi05-base/model.safetensors \
        --embed-src /path/to/checkpoint-with-the-embedding/model.safetensors \
        --out "$BASE_CKPT"
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

EMBED_KEY = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
LM_HEAD_KEY = "paligemma_with_expert.paligemma.lm_head.weight"


def header(path: Path) -> dict:
    with path.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        out = json.loads(handle.read(size))
    out.pop("__metadata__", None)
    return out


def embed_key_in(path: Path, wanted: str) -> str:
    """The embedding's key in `path`: openpi's name, or the same tensor under another prefix."""
    keys = header(path)
    if wanted in keys:
        return wanted
    suffix = "language_model.embed_tokens.weight"
    candidates = [k for k in keys if k.endswith(suffix)]
    if len(candidates) != 1:
        raise SystemExit(f"no unique {suffix} in {path}: {candidates[:5]}")
    return candidates[0]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, help="LeRobot pi0.5 export (model.safetensors)")
    parser.add_argument("--out", required=True, help="output directory (becomes BASE_CKPT)")
    parser.add_argument("--embed-src", default=None,
                        help="checkpoint that still has the PaliGemma text embedding; only needed "
                             "when --src lacks it")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args(argv)

    src, out = Path(args.src), Path(args.out)
    src_header = header(src)
    print(f"{src}: {len(src_header)} tensors, dtypes {sorted({v['dtype'] for v in src_header.values()})}")

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    tensors = {name: tensor.to(dtype) for name, tensor in load_file(str(src)).items()}

    if EMBED_KEY not in tensors and LM_HEAD_KEY in tensors:
        # tied weights: the export kept the head and dropped the embedding, which is the same tensor
        tensors[EMBED_KEY] = tensors[LM_HEAD_KEY].clone()
        print(f"+ {EMBED_KEY} {tuple(tensors[EMBED_KEY].shape)} = {LM_HEAD_KEY} (tied)")

    if EMBED_KEY not in tensors:
        if not args.embed_src:
            raise SystemExit(f"{src} has no {EMBED_KEY}; pass --embed-src with a checkpoint that has it")
        embed_src = Path(args.embed_src)
        key = embed_key_in(embed_src, EMBED_KEY)
        embed = load_file(str(embed_src), device="cpu")[key].to(dtype)
        print(f"+ {EMBED_KEY} {tuple(embed.shape)} from {key} in {embed_src}")
        tensors[EMBED_KEY] = embed

    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "model.safetensors.tmp"
    save_file(tensors, str(tmp), metadata={"format": "pt"})
    tmp.rename(out / "model.safetensors")
    print(f"wrote {out / 'model.safetensors'}: {len(tensors)} tensors, "
          f"{(out / 'model.safetensors').stat().st_size / 1e9:.1f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
