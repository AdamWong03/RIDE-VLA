"""Shared disk layout and the exact inputs that make two runs comparable."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from aefd.data.cache import manifest, sha256
from aefd.data.index import SUITES
from aefd.recipe import INPUT_CONTRACT, RECIPE, STATS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MACHINE = ROOT / "configs/machine.local.yaml"


@dataclass(frozen=True)
class Machine:
    init: Path
    raw: Path
    data: Path
    output_root: Path
    cache_root: Path
    openpi_data_home: Path
    libero_home: Path
    libero_plus: Path
    gpus: int
    env: dict[str, str]

    @classmethod
    def read(cls, path: Path) -> Machine:
        config = yaml.safe_load(path.read_text())
        env = {k: str(v) for k, v in config.pop("env").items()}
        gpus = config.pop("gpus")
        if gpus < 1 or RECIPE.batch % gpus:
            raise ValueError(f"gpus must divide the global batch of {RECIPE.batch}")
        return cls(**{k: (ROOT / Path(v).expanduser()).resolve() for k, v in config.items()}, gpus=gpus, env=env)

    def environment(self) -> dict[str, str]:
        (self.cache_root / "torch/kernels").mkdir(parents=True, exist_ok=True)
        return {
            **os.environ,
            **self.env,
            "PYTHONPATH": os.pathsep.join(map(str, (ROOT, ROOT / "third_party/openpi/src"))),
            "OPENPI_DATA_HOME": str(self.openpi_data_home),
            "XDG_CACHE_HOME": str(self.cache_root),
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }

    def require_gpus(self) -> None:
        """Do not fork the configured training or evaluation fleet on a smaller node."""
        import torch

        visible = torch.cuda.device_count()
        if visible < self.gpus:
            raise RuntimeError(f"configured for {self.gpus} GPUs, only {visible} visible on this node")

    def run(self, arm: str, seed: int) -> Path:
        return self.output_root / f"{arm}_s{seed}"

    @property
    def calibration(self) -> Path:
        return self.output_root / "calibration" / "calibration.json"


def check_checkpoint(root: Path) -> dict:
    meta = json.loads((root / "aefd.json").read_text())
    if meta["input_contract"] != INPUT_CONTRACT:
        raise ValueError(f"{root}: expected the dual-camera π0.5 LIBERO contract")
    for file in (root / STATS, root / "model.safetensors"):
        if not file.is_file():
            raise FileNotFoundError(file)
    return meta


def check_initial_policy(root: Path) -> None:
    if "arm" in check_checkpoint(root):
        raise ValueError(f"{root}: expected the released initial policy")


def identity(machine: Machine) -> dict:
    check_initial_policy(machine.init)
    inventory, digest = manifest(machine.data)
    suites = [t["key"].split("/")[0] for t in inventory["tasks"]]
    if inventory["smoke"] or inventory["seed"] != 42 or sorted(suites) != sorted(SUITES * 10):
        raise ValueError("training requires all 40 audited LIBERO tasks")
    for task in inventory["tasks"]:
        folder = machine.data / task["key"]
        if (
            sha256(folder / "task.json") != task["task_sha256"]
            or (folder / "frames.bin").stat().st_size != task["bytes"]
        ):
            raise ValueError(f"damaged task {folder}")
    return {
        "init_sha256": sha256(machine.init / "model.safetensors"),
        "norm_sha256": sha256(machine.init / STATS),
        "manifest_sha256": digest,
        "world": machine.gpus,
        "recipe": asdict(RECIPE),
    }


def write_json(path: Path, payload: dict):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
