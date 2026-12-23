"""Launch one standalone multi-GPU calibration or post-training run."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from aefd.calibration import load_calibration
from aefd.experiment import DEFAULT_MACHINE, ROOT, Machine, identity, write_json
from aefd.recipe import RECIPE, SEEDS, Arm


def plan(machine: Machine, job: str, seed: int, workers: int):
    calibration = job == "calibrate"
    arm = Arm.DIRECT_VEL if calibration else Arm(job)
    if (calibration or arm is Arm.LONG_FM) and seed != SEEDS[0]:
        raise ValueError("calibration and the 12k control use seed 42")
    if workers < 0:
        raise ValueError("workers must be nonnegative")
    needs_weight = arm.distilled and not calibration
    if needs_weight and not machine.calibration.is_file():
        raise FileNotFoundError(f"run G2 calibration first. Missing {machine.calibration}")
    inputs = identity(machine)
    shared = load_calibration(machine.calibration, inputs) if needs_weight else None
    folder = machine.calibration.parent if calibration else machine.run(arm, seed)
    spec = {
        "arm": arm,
        "seed": seed,
        "calibrate": calibration,
        "updates": 0 if calibration else arm.updates,
        "steps": RECIPE.calibration_steps if calibration else arm.updates,
        "init": str(machine.init),
        "data": str(machine.data),
        "workers": workers,
        "identity": inputs,
        "calibration": shared,
    }
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        str(machine.gpus),
        "-m",
        "aefd.train",
        str(folder / "run.json"),
    ]
    return folder, spec, command


def check_stage(machine: Machine, spec: dict) -> None:
    """Only a successful seed-42 comparison authorizes the longer control or new seeds."""
    if spec["arm"] != Arm.LONG_FM and spec["seed"] == SEEDS[0]:
        return
    path = machine.output_root / "report/gate.json"
    gate = json.loads(path.read_text())
    if gate["passed"] is not True or gate["identity"] != spec["identity"]:
        raise ValueError("stage 2 requires a passing seed-42 report for the same training inputs")
    if spec["calibration"] and gate["weight"] != spec["calibration"]["weight"]:
        raise ValueError("stage 2 must reuse the seed-42 distillation weight")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["calibrate", *Arm])
    parser.add_argument("--config", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--workers", type=int, default=2, help="JPEG loader workers per GPU")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    machine = Machine.read(args.config)
    if not args.dry_run:
        machine.require_gpus()
    folder, spec, command = plan(machine, args.job, args.seed, args.workers)
    print(json.dumps(spec, indent=2))
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    check_stage(machine, spec)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "run.json", spec)
    subprocess.run(command, cwd=ROOT, env=machine.environment(), check=True)


if __name__ == "__main__":
    main()
