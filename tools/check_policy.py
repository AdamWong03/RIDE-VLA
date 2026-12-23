"""Verify the real π0.5 model, all three losses and captured gradients on a small dual-view cache."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
from openpi.shared import normalize
from torch.utils.data import default_collate

from aefd.data.cache import manifest
from aefd.data.pairset import Pairs
from aefd.experiment import DEFAULT_MACHINE, Machine
from aefd.flow import velocity
from aefd.model import build_model, fingerprint, frozen_copy, prepare_prompts, trainable_policy
from aefd.objective import losses, prepare_batch, sample_flow
from aefd.optim import Shards
from aefd.recipe import STATS, Arm
from aefd.step import Update


def check(machine, root):
    device = torch.device("cuda")
    inventory, _ = manifest(root)
    stats = normalize.load((machine.init / STATS).parent)
    pairs = Pairs(root, inventory, stats, Arm.DIRECT_VEL)
    raw = default_collate([pairs[0, 1], pairs[pairs.starts[1], 0]])
    model = build_model(machine.init, device)
    trainable_policy(model)
    prompts, _ = prepare_prompts(model, [t["prompt"] for t in inventory["tasks"]])
    teacher = frozen_copy(model)
    frozen = fingerprint(teacher)
    student, reference = partial(velocity, model), partial(velocity, teacher)
    shards = Shards(model.parameters())
    rng = torch.Generator(device=device).manual_seed(42)
    batch = prepare_batch(raw, prompts, Arm.DIRECT_VEL, rng)
    point = sample_flow(batch.actions, rng)
    fm, direct = losses(student, reference, batch, point)
    if not torch.isfinite(fm + direct) or direct.item() <= 0:
        raise AssertionError("DirectVel needs a nonzero, finite signal")
    metrics = {"fm": fm.item(), "direct_vel": direct.item()}
    del fm, direct
    plain = Update(student, None, shards, 0.0)
    same = Update(student, reference, shards, 1.0)
    plain.backward(replace(batch, teacher=None), point)
    baseline = shards.grads.clone()
    _, sd = same.backward(replace(batch, teacher=batch.student), point)
    if sd.item() != 0 or not torch.equal(baseline, shards.grads):
        raise AssertionError("G3 must have zero initial loss and the exact G1 gradient")
    metrics["same_view"] = sd.item()
    metrics["g1_g3_gradients_equal"] = True
    del baseline
    direct_update = Update(student, reference, shards, 1.0)
    for i in range(1, 5):
        point = sample_flow(batch.actions, rng)
        actual = direct_update(i, batch, point)
    captured = shards.grads.clone()
    expected = direct_update.backward(batch, point)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    if not torch.equal(shards.grads, captured):
        raise AssertionError("captured backward disagrees with eager execution")
    if fingerprint(teacher) != frozen:
        raise AssertionError("frozen teacher changed")
    metrics.update(graph_verified=True, frozen=True, peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    machine = Machine.read(args.config)
    os.environ["OPENPI_DATA_HOME"] = str(machine.openpi_data_home)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["XDG_CACHE_HOME"] = str(machine.cache_root)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        check(machine, args.data or machine.data)


if __name__ == "__main__":
    main()
