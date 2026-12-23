"""Use the initial G2 policy to set a single distillation coefficient for G2 and G3."""

from __future__ import annotations

import json
import math
from pathlib import Path

from aefd.recipe import RECIPE, SEEDS, Arm


def grad_weight(fm: float, sd: float) -> float:
    if not all(math.isfinite(x) and x > 0 for x in (fm, sd)):
        raise ValueError("G2 calibration needs positive finite mean VLM gradient norms")
    share = RECIPE.grad_share
    return (share / (1 - share)) * (fm / sd)


def measure(shards, fm, sd):
    """Two backwards through the same student graph. Never update the initial policy."""
    import torch

    def norm(loss, retain_graph):
        shards.zero_grad()
        torch.autograd.backward(loss, inputs=shards.params, retain_graph=retain_graph)
        return shards.mean_norm(shards.reduce())

    return torch.stack((norm(fm, True), norm(sd, False)))


def result(identity: dict, fm: float, sd: float) -> dict:
    return {
        "identity": identity,
        "arm": Arm.DIRECT_VEL,
        "seed": SEEDS[0],
        "steps": RECIPE.calibration_steps,
        "scope": "vlm_global_batch",
        "fm_norm": fm,
        "sd_norm": sd,
        "weight": grad_weight(fm, sd),
    }


def load_calibration(path: Path, identity: dict) -> dict:
    record = json.loads(path.read_text())
    expected = result(identity, record["fm_norm"], record["sd_norm"])
    if record != expected:
        raise ValueError(f"{path} does not match this G2 calibration protocol")
    return record
