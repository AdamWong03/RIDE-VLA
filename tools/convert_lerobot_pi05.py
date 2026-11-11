#!/usr/bin/env python3
"""Convert a LeRobot-format pi0.5 checkpoint into the StarVLA key layout.

Why this exists
---------------
``TrainerUtils.load_pretrained_backbones`` (used for
``trainer.pretrained_checkpoint``) calls ``model.load_state_dict(ckpt, strict=False)``
with the **raw** checkpoint keys.  A LeRobot pi0.5 release stores
``paligemma_with_expert.paligemma.model.*``, ``paligemma_with_expert.gemma_expert.*``,
``action_in_proj.*``, ``time_mlp_*`` ... so a raw load matches nothing and, because
``strict=False`` swallows it, training would silently start from random weights.

``PI0._normalize_state_dict`` already knows the mapping, but it is only reached via
``model.load_pretrained_checkpoint``, which the training loop never calls for
``trainer.pretrained_checkpoint``.  This tool applies that exact upstream function
offline (so the mapping cannot drift), verifies coverage against a real model built
on the ``meta`` device (no weight allocation), and writes one safetensors file in the
StarVLA layout.

Usage
-----
    python tools/convert_lerobot_pi05.py \
        --config configs/libero_pi05_ecsd.yaml \
        --checkpoint playground/Pretrained_Models/pi05_libero_base \
        --output openpi_converted_protocol/pi05_libero_starvla/model.safetensors
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from starVLA.model.framework.VLM4A.PI05 import PI05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Training YAML; its framework section defines the model.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="LeRobot checkpoint dir or model.safetensors.")
    parser.add_argument("--output", required=True, type=Path, help="Destination model.safetensors path.")
    parser.add_argument(
        "--cast-to-model-dtype",
        action="store_true",
        default=True,
        help="Cast each tensor to the dtype the model will use (default: on, halves the file for bf16 runs).",
    )
    parser.add_argument(
        "--keep-source-dtype",
        dest="cast_to_model_dtype",
        action="store_false",
        help="Keep the source (fp32) dtype instead of matching the model dtype.",
    )
    parser.add_argument("--allow-missing", default="", help="Comma-separated extra keys allowed to be missing.")
    return parser.parse_args()


def build_meta_model(config_path: str) -> PI05:
    """Instantiate the model on the ``meta`` device: correct names/shapes, no memory."""
    cfg = OmegaConf.load(config_path)
    with torch.device("meta"):
        model = PI05(cfg)
    return model


def main() -> int:
    args = parse_args()
    model = build_meta_model(args.config)
    target = model.state_dict()

    source = PI05._load_checkpoint_state_dict(args.checkpoint)
    normalized = PI05._normalize_state_dict(model, source)

    converted, skipped_shape = {}, []
    for key, value in normalized.items():
        if key not in target:
            continue
        if tuple(value.shape) != tuple(target[key].shape):
            skipped_shape.append((key, tuple(value.shape), tuple(target[key].shape)))
            continue
        tensor = value
        if args.cast_to_model_dtype and tensor.is_floating_point():
            tensor = tensor.to(target[key].dtype)
        converted[key] = tensor.contiguous()

    allow_missing = {k.strip() for k in args.allow_missing.split(",") if k.strip()}
    expected_missing = [k for k in target if k not in converted and model._is_expected_openpi_missing_key(k)]
    unexpected_source = [k for k in normalized if k not in target]
    missing = [k for k in target if k not in converted and k not in expected_missing and k not in allow_missing]

    print(f"source tensors        : {len(source)}")
    print(f"normalized keys       : {len(normalized)}")
    print(f"loaded                : {len(converted)} / {len(target)} model tensors")
    print(f"expected missing      : {len(expected_missing)} (pi0.5 adaRMS norms, upstream-expected)")
    print(f"unexpected in source  : {len(unexpected_source)} {unexpected_source[:5]}")
    if skipped_shape:
        print(f"shape mismatches      : {len(skipped_shape)} {skipped_shape[:5]}")

    if missing or skipped_shape:
        print(f"FATAL: {len(missing)} model tensors would stay randomly initialised: {missing[:10]}")
        return 1

    # LeRobot stores `lm_head.weight` and `embed_tokens.weight` as one tied tensor (the tie is
    # recorded in the source safetensors metadata). safetensors refuses to save two names that
    # share storage -- "Some tensors share memory, this will lead to duplicate memory on disk"
    # -- so clone the later occurrence of each shared block. The values are identical by
    # construction, and the StarVLA model does not re-tie them, so nothing changes numerically.
    seen, deduplicated, tied = {}, {}, []
    for key, tensor in converted.items():
        pointer = tensor.untyped_storage().data_ptr()
        if pointer in seen:
            tied.append((seen[pointer], key))
            tensor = tensor.clone()
        else:
            seen[pointer] = key
        deduplicated[key] = tensor
    converted = deduplicated
    if tied:
        print(f"tied tensors          : {len(tied)} cloned {tied}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file

    save_file(converted, str(args.output))
    metadata = {
        "source_checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "num_tensors": len(converted),
        "dtype": "model" if args.cast_to_model_dtype else "source",
    }
    (args.output.parent / "conversion_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    size_gb = args.output.stat().st_size / 1024**3
    print(f"saved {len(converted)} tensors ({size_gb:.2f} GiB) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
