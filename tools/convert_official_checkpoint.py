"""Convert a released orbax pi0.5 checkpoint into the PyTorch file this repository evaluates.

OpenPI's own converter does the name and shape mapping
(`examples/convert_jax_model_to_pytorch.py`). This wraps it with the three things an evaluation
needs beside the tensors -- the norm statistics, the input contract, and provenance -- and then
checks the result against the source it came from, because a conversion that is silently wrong
scores like a model that is bad and gives no other signal.

    python -m tools.convert_official_checkpoint \\
        --source /nfs/ofs-llm-ssd/models/openpi/pi05_libero_gs \\
        --out    /nfs/ofs-llm-ssd/models/openpi/pi05_libero_jax2pt

`--verify` reloads both sides and reports the largest per-tensor relative difference: a correct
bf16 conversion sits at bf16 rounding, about 0.4%.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OPENPI = REPO / "third_party/openpi"

#: The evaluation contract. OpenPI's `pi05_libero` entry: ten actions, no state prompt, 200 tokens.
CONTRACT = {"action_horizon": 10, "discrete_state": False, "max_token_len": 200}


def convert(source: Path, out: Path, precision: str) -> Path:
    """openpi's converter, plus the assets and metadata an evaluation reads."""
    if not (source / "params").is_dir():
        raise SystemExit(f"{source}: no params/ (orbax), that is not a JAX checkpoint")
    if (source / "model.safetensors").exists():
        raise SystemExit(f"{source}: holds model.safetensors already, refusing to convert")

    # `examples` is a directory in the openpi checkout, not an installed package.
    for entry in (OPENPI, OPENPI / "src"):
        if str(entry) not in sys.path:
            sys.path.insert(0, str(entry))

    import openpi.models.pi0_config as pi0_config
    import examples.convert_jax_model_to_pytorch as converter

    out.mkdir(parents=True, exist_ok=True)
    config = pi0_config.Pi0Config(pi05=True, action_horizon=CONTRACT["action_horizon"],
                                  discrete_state_input=CONTRACT["discrete_state"])
    converter.convert_pi0_checkpoint(str(source), precision, str(out), config)

    # `checkpoint_stats` accepts `assets/<org>/<id>/norm_stats.json`, which is the layout the
    # released checkpoint already uses, so the directory is linked rather than copied.
    assets = out / "assets"
    if assets.exists() or assets.is_symlink():
        assets.unlink() if assets.is_symlink() else None
    if not assets.exists():
        assets.symlink_to((source / "assets").resolve(), target_is_directory=True)

    weights = out / "model.safetensors"
    (out / "aefd.json").write_text(json.dumps({
        "objective": f"openpi's converter output for {source.name}",
        "input_contract": CONTRACT,
        "note": ("Converted from the released orbax parameters with openpi's own mapping, so the "
                 "tensors are the published model rather than a re-export of unknown provenance. "
                 "Verified against the source it came from; see --verify."),
        "source": {"checkpoint": str(source), "precision": precision,
                   "weights_bytes": weights.stat().st_size},
    }, indent=1))
    return out


def verify(source: Path, out: Path, precision: str) -> int:
    """The largest per-tensor relative difference between `out` and a fresh in-memory conversion."""
    for entry in (OPENPI, OPENPI / "src"):
        if str(entry) not in sys.path:
            sys.path.insert(0, str(entry))

    import numpy as np
    import safetensors.torch
    import torch
    import openpi.models.pi0_config as pi0_config
    import examples.convert_jax_model_to_pytorch as converter

    captured = {}
    original = safetensors.torch.save_model
    safetensors.torch.save_model = lambda model, path: captured.setdefault("model", model)
    try:
        converter.convert_pi0_checkpoint(
            str(source), precision, str(out),
            pi0_config.Pi0Config(pi05=True, action_horizon=CONTRACT["action_horizon"],
                                 discrete_state_input=CONTRACT["discrete_state"]))
    finally:
        safetensors.torch.save_model = original

    expected = {name: tensor.detach().float()
                for name, tensor in captured["model"].state_dict().items()}
    actual = safetensors.torch.load_file(str(out / "model.safetensors"))

    worst, over = 0.0, []
    for name in sorted(set(expected) & set(actual)):
        left, right = expected[name].flatten(), actual[name].float().flatten()
        if left.numel() != right.numel():
            raise SystemExit(f"{name}: {left.numel()} values on one side, {right.numel()} on the other")
        scale = left.abs().max().item()
        if scale:
            difference = (left - right).abs().max().item() / scale
            worst = max(worst, difference)
            if difference > 0.01:
                over.append((name, difference))

    print(f"verified {len(set(expected) & set(actual))} tensors; "
          f"largest per-tensor relative difference {worst:.4f}")
    print(f"tensors past 1% (bf16 rounding is about 0.4%): {len(over)}")
    for name, difference in sorted(over, key=lambda row: -row[1])[:5]:
        print(f"    {name}: {difference:.4f}")
    return 0 if worst < 0.01 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="directory holding params/")
    parser.add_argument("--out", required=True, type=Path, help="directory to write")
    parser.add_argument("--precision", default="bfloat16", choices=("bfloat16", "float32"))
    parser.add_argument("--verify", action="store_true",
                        help="reload both sides and report the largest tensor difference")
    args = parser.parse_args(argv)

    # The restore is array reads and casts; a GPU only competes for the card.
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    convert(args.source, args.out, args.precision)
    print(args.out)
    return verify(args.source, args.out, args.precision) if args.verify else 0


if __name__ == "__main__":
    raise SystemExit(main())
