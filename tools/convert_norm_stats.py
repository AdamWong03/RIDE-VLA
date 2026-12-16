#!/usr/bin/env python3
"""Build openpi's ``norm_stats.json`` from a LeRobot pi0.5 checkpoint's normalizer.

A LeRobot export ships its quantiles as tensors in
``policy_preprocessor_step_<n>_normalizer_processor.safetensors``: ``observation.state.q01`` (8),
``action.q01`` (7) and the matching ``q99``. openpi wants one JSON file keyed ``state`` and
``actions`` with ``mean``/``std``/``q01``/``q99``, which is what ``aefd.model.Inputs`` reads to
normalise the state exactly as ``Normalize(use_quantiles=True)`` does.

    python tools/convert_norm_stats.py \
        --src  /path/to/model/policy_preprocessor_step_2_normalizer_processor.safetensors \
        --out  "$BASE_CKPT/assets/libero"

The means and standard deviations are carried across as well: openpi's ``NormStats`` requires them
even when only the quantiles are used, and dropping them would make the file unloadable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

#: LeRobot feature name -> openpi norm_stats key.
FEATURES = {"observation.state": "state", "action": "actions"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, help="normalizer_processor.safetensors")
    parser.add_argument("--out", required=True, help="directory to write norm_stats.json into")
    args = parser.parse_args(argv)

    from safetensors.torch import load_file

    tensors = load_file(str(args.src))
    stats = {}
    for feature, key in FEATURES.items():
        entry = {}
        for field in ("mean", "std", "q01", "q99"):
            name = f"{feature}.{field}"
            if name not in tensors:
                raise SystemExit(f"{args.src} has no {name}; keys are {sorted(tensors)[:6]}...")
            entry[field] = tensors[name].flatten().tolist()
        stats[key] = entry

    # Written through openpi's own serializer, not by hand: the file is a pydantic model with a
    # `norm_stats` wrapper, and a hand-rolled `{"state": ...}` parses as a validation error at load
    # time rather than as a wrong number -- which is how this was found.
    import numpy as np
    from openpi.shared import normalize as openpi_normalize

    typed = {
        key: openpi_normalize.NormStats(
            mean=np.asarray(entry["mean"], dtype=np.float32),
            std=np.asarray(entry["std"], dtype=np.float32),
            q01=np.asarray(entry["q01"], dtype=np.float32),
            q99=np.asarray(entry["q99"], dtype=np.float32),
        )
        for key, entry in stats.items()
    }
    out = Path(args.out)
    openpi_normalize.save(out, typed)
    path = out / "norm_stats.json"
    print(f"wrote {path}: state {len(stats['state']['q01'])}-dim, actions {len(stats['actions']['q01'])}-dim")
    return 0


if __name__ == "__main__":
    sys.exit(main())
