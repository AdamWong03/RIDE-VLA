"""Evaluate G0 once or both Student and EMA for a trained arm, always on both benchmarks."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from aefd.experiment import DEFAULT_MACHINE, ROOT, Machine, check_checkpoint, check_initial_policy
from aefd.recipe import SEEDS, Arm

EXPORTS = ("final_ema", "final")


def evaluation_root(machine: Machine, group: str, seed: int, export: str) -> Path:
    root = machine.output_root / "eval"
    return root / "G0" if group == "G0" else root / f"{group}_s{seed}" / export


def jobs(machine: Machine, group: str, seed: int):
    if group in ("G0", Arm.LONG_FM) and seed != SEEDS[0]:
        raise ValueError("G0 and the 12k control are evaluated only once")
    if group == "G0":
        check_initial_policy(machine.init)
        yield machine.init, evaluation_root(machine, group, seed, "init")
        return
    for export in EXPORTS:
        ckpt = machine.run(group, seed) / export
        meta = check_checkpoint(ckpt)
        if (meta["arm"], meta["seed"], meta["updates"], meta["checkpoint"]) != (
            group,
            seed,
            Arm(group).updates,
            export,
        ):
            raise ValueError(f"{ckpt}: wrong arm, seed, update count or export")
        yield ckpt, evaluation_root(machine, group, seed, export)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["G0", *Arm])
    parser.add_argument("--config", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    machine = Machine.read(args.config)
    if not args.dry_run:
        machine.require_gpus()
    env = machine.environment()
    for checkpoint, folder in list(jobs(machine, args.group, args.seed)):
        command = [
            sys.executable,
            "-m",
            "aefd.eval.cluster",
            "--bench",
            "both",
            "--ckpt",
            str(checkpoint),
            "--libero-home",
            str(machine.libero_home),
            "--libero-plus",
            str(machine.libero_plus),
            "--out",
            str(folder),
            "--gpus",
            str(machine.gpus),
            "--shards",
            str(args.shards),
        ]
        if args.dry_run:
            command.append("--dry-run")
        print(shlex.join(command), flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
