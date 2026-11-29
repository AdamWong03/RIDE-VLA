"""Per-rank compile caches, then the trainer.

`torch.distributed.run` runs its entrypoint with *this* interpreter, so this has to be Python: a
shell script given here fails as `SyntaxError` before anything starts. And the paths have to be
formed after the process starts, because `$RANK` only exists inside the child — `scripts/train.sh`
therefore launches this file instead of `-m ecsd.train`.

Why per rank at all: `torch.compile` keeps its Inductor and Triton caches under `$HOME/.cache`,
which is not always writable (that surfaces as `InductorError: JSONDecodeError` from a truncated
cache write), and pointing every rank at one writable directory is not safe either — a rank reading
an autotune-cache entry while another writes it aborts with
`UnicodeDecodeError: 'utf-32-be' ... truncated data` and takes the collective down with it.

    ECSD_CACHE=... rank_cache_env.py --init CKPT --steps 30000 ...    # launched by scripts/train.sh
"""

from __future__ import annotations

import os
import runpy
import sys

#: variable -> subdirectory, so one `ECSD_CACHE` root holds all four without collisions
CACHE_VARIABLES = (
    ("XDG_CACHE_HOME", "xdg"),
    ("TORCH_HOME", "torch"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TRITON_CACHE_DIR", "triton"),
)


def set_cache_paths() -> None:
    rank = os.environ.get("RANK", "0")
    base = os.environ.get("ECSD_CACHE") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "ranks")
    for variable, subdirectory in CACHE_VARIABLES:
        path = os.path.join(base, subdirectory, f"rank{rank}")
        os.makedirs(path, exist_ok=True)
        os.environ[variable] = path


def main() -> None:
    set_cache_paths()
    sys.argv = ["ecsd.train", *sys.argv[1:]]
    runpy.run_module("ecsd.train", run_name="__main__")


if __name__ == "__main__":
    main()
