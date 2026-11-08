#!/usr/bin/env python
"""Make a checkpoint servable as a teacher: ``ride_vla.serve`` needs a run directory around it.

The first-generation teacher is the converted pi0.5 release, which is a bare ``.safetensors``.
The server expects ``<run>/checkpoints/<file>`` next to ``<run>/config.yaml`` and
``<run>/dataset_statistics.json``, so this borrows those two files from any run that trained
on the same data mix and links the checkpoint in.

    python tools/prepare_teacher_run.py \
        --checkpoint openpi_converted_protocol/pi05_libero_starvla/model.safetensors \
        --template-run "$RUN_ROOT_DIR/pfsd_w0" --out "$RUN_ROOT_DIR/teacher_gen1"

Prints the path to pass as ``--ckpt``. The same directory lets the evaluation scripts score
the unmodified starting checkpoint, which is the baseline every arm is measured against.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--template-run", required=True, help="a run directory with this data mix")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    checkpoint = Path(args.checkpoint).resolve()
    template = Path(args.template_run)
    for path in (checkpoint, template / "config.yaml", template / "dataset_statistics.json"):
        if not path.exists():
            raise SystemExit(f"missing: {path}")

    out = Path(args.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    for name in ("config.yaml", "dataset_statistics.json"):
        shutil.copy2(template / name, out / name)
    link = out / "checkpoints" / checkpoint.name
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(checkpoint)
    print(link)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
