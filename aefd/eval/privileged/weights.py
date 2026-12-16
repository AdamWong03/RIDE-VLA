"""Identify the existing EMA checkpoints and the released model; no training or checkpoint writes."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path

from aefd.eval.libero_plus import checkpoint_stats

RUNS = {"fm": "continuous_ema_k4_fm_s42", "sd": "continuous_ema_continuous_ema"}
MODELS = ("fm30", "sd30", "fm20", "sd20", "fm10", "sd10", "released")


def checkpoint(name: str) -> Path:
    if name not in MODELS:
        raise ValueError(name)
    if name == "released":
        return Path(os.environ["VLA_RELEASED"])
    step = int(name[2:]) * 1000
    suffix = "final_ema" if step == 30000 else f"step_{step}_ema"
    return Path(os.environ.get("VLA_RUNS", "runs")) / RUNS[name[:2]] / suffix


def sha(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(16 * 2**20):
            hasher.update(data)
            if len(data) >= 2**20:
                with contextlib.suppress(OSError, AttributeError):
                    os.posix_fadvise(f.fileno(), f.tell() - len(data), len(data), os.POSIX_FADV_DONTNEED)
    return hasher.hexdigest()


def describe(name: str, *, full: bool = False) -> dict:
    ckpt = checkpoint(name)
    weights = ckpt / "model.safetensors"
    meta = json.loads((ckpt / "aefd.json").read_text())
    contract = meta["input_contract"]
    settings = {k: contract[k] for k in ("action_horizon", "max_token_len", "discrete_state")}
    if settings != {"action_horizon": 10, "max_token_len": 200, "discrete_state": False}:
        raise ValueError(settings)
    if name != "released" and (
        meta["weights"] != "ema"
        or meta["step"] != 1000 * int(name[2:])
        or meta["objective"] != ("fm_only" if name.startswith("fm") else "aefd")
    ):
        raise ValueError(name)
    stat = weights.stat()
    info = {
        "objective": meta["objective"],
        "input_contract": settings,
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "stats_sha256": sha(checkpoint_stats(ckpt)),
    }
    if full:
        info["sha256"] = sha(weights)
        if weights.stat().st_mtime_ns != stat.st_mtime_ns:
            raise RuntimeError("Weights changed during read")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = {}
    for name in MODELS:
        data[name] = describe(name, full=True)
        print(name, data[name], flush=True)
    if len({d["stats_sha256"] for d in data.values()}) != 1:
        raise ValueError("Verify normalisation across teachers")
    dump = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if args.out.exists() and args.out.read_text() != dump:
        raise ValueError("Changed checkpoint metadata")
    args.out.write_text(dump)


if __name__ == "__main__":
    main()
