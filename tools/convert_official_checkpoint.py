"""Convert a local π0.5 LIBERO Orbax release with the pinned OpenPI converter."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

from aefd.experiment import ROOT, write_json
from aefd.recipe import INPUT_CONTRACT, STATS


def convert(source: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    if not (source / "params").is_dir() or not (source / STATS).is_file():
        raise ValueError(f"{source}: expected the released LIBERO params and normalization statistics")

    # OpenPI's examples live outside its installed Python package.
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(ROOT / "third_party/openpi"))
    from examples.convert_jax_model_to_pytorch import convert_pi0_checkpoint

    from aefd.model import policy_config

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp)
        convert_pi0_checkpoint(str(source), "bfloat16", tmp, policy_config())
        (staging / STATS).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source / STATS, staging / STATS)
        weights = staging / "model.safetensors"
        write_json(
            staging / "aefd.json",
            {
                "input_contract": INPUT_CONTRACT,
                "source": {"checkpoint": str(source), "precision": "bfloat16", "weights_bytes": weights.stat().st_size},
            },
        )
        staging.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    convert(args.source.resolve(), args.out.resolve())
    print(args.out)


if __name__ == "__main__":
    main()
