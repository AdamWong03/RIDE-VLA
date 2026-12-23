"""Single-node torchrun worker. See `python -m aefd.launch --help`."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from openpi.shared import normalize
from torch.utils.data import DataLoader

from aefd import calibration
from aefd.checkpoint import export
from aefd.data.cache import manifest
from aefd.data.pairset import Batches, Pairs
from aefd.experiment import write_json
from aefd.flow import velocity
from aefd.model import build_model, fingerprint, frozen_copy, prepare_prompts, trainable_policy
from aefd.objective import prepare_batch, sample_flow
from aefd.optim import Optimizer, Shards, learning_rate
from aefd.recipe import RECIPE, STATS, Arm
from aefd.step import Update


def inputs(spec):
    root = Path(spec["data"])
    inventory, digest = manifest(root)
    if digest != spec["identity"]["manifest_sha256"] or inventory["smoke"]:
        raise ValueError("the training cache differs from the launch manifest")
    stats = normalize.load((Path(spec["init"]) / STATS).parent)
    dataset = Pairs(root, inventory, stats, Arm(spec["arm"]))
    sampler = Batches(
        frames=len(dataset),
        batch=RECIPE.batch // dist.get_world_size(),
        steps=spec["steps"],
        seed=spec["seed"],
        rank=dist.get_rank(),
    )
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=spec["workers"], pin_memory=True)
    return [task["prompt"] for task in inventory["tasks"]], iter(loader)


def batches(loader, bank, arm, seed):
    base = seed * 1000 + 2 * dist.get_rank()
    augmentation = torch.Generator(device=bank.ids.device).manual_seed(base)
    flow = torch.Generator(device=bank.ids.device).manual_seed(base + 1)
    for raw in loader:
        batch = prepare_batch(raw, bank, arm, augmentation)
        yield batch, sample_flow(batch.actions, flow)


def calibrate(student, teacher, shards, stream, identity):
    from aefd.objective import losses

    norms = []
    for batch, point in stream:
        fm, sd = losses(student, teacher, batch, point)
        norms.append(calibration.measure(shards, fm, sd))
    if len(norms) != RECIPE.calibration_steps:
        raise ValueError("incomplete calibration")
    fm, sd = torch.stack(norms).double().mean(0).tolist()
    return calibration.result(identity, fm, sd)


def optimize(update, optimizer, stream, *, arm, folder):
    main = dist.get_rank() == 0
    total = torch.zeros(5, device=optimizer.master.device)
    last, start = 0, time.monotonic()
    for i, (batch, point) in enumerate(stream, 1):
        fm, sd = update(i, batch, point)
        if i == 1 and arm is Arm.SAME_VIEW and sd.item() != 0:
            raise RuntimeError("same-view initialization must give an exactly zero distillation gradient")
        lr = learning_rate(i, arm.updates)
        norm = optimizer.step(lr)
        total.add_(torch.stack((fm, sd, norm, batch.clean.float().mean(), batch.augmented.float().mean())))
        if i == 1 or i % 20 == 0 or i == arm.updates:
            dist.all_reduce(total)
            values = total.div_((i - last) * dist.get_world_size()).tolist()
            now = time.monotonic()
            if main:
                metrics = dict(zip(("fm", "sd", "grad_norm", "clean", "augmented"), values, strict=True))
                metrics.update(update=i, lr=lr, weight=update.weight, seconds_per_update=(now - start) / (i - last))
                line = json.dumps(metrics, allow_nan=False)
                print(line, flush=True)
                with (folder / "metrics.jsonl").open("a") as output:
                    print(line, file=output)
            total.zero_()
            last, start = i, now
    if last != arm.updates:
        raise RuntimeError("input stream ended early")


def run(path: Path, device: torch.device):
    folder, spec = path.parent, json.loads(path.read_text())
    main = dist.get_rank() == 0
    identity = spec["identity"]
    if identity["world"] != dist.get_world_size() or identity["recipe"] != asdict(RECIPE):
        raise ValueError("training settings changed since launch")
    arm, init = Arm(spec["arm"]), Path(spec["init"])
    prompts, loader = inputs(spec)
    model = build_model(init, device)
    trainable_policy(model)
    bank, vocabulary = prepare_prompts(model, prompts)
    teacher = frozen_copy(model) if arm.distilled else None
    teacher_hash = fingerprint(teacher) if teacher is not None and main else None
    student = partial(velocity, model)
    reference = partial(velocity, teacher) if teacher is not None else None
    stream = batches(loader, bank, arm, spec["seed"])

    if spec["calibrate"]:
        if arm is not Arm.DIRECT_VEL:
            raise ValueError("only G2 can calibrate the distillation weight")
        shards = Shards(model.paligemma_with_expert.paligemma.parameters())
        result = calibrate(student, reference, shards, stream, identity)
    else:
        shards = Shards(model.parameters())
        optimizer = Optimizer(shards)
        weight = spec["calibration"]["weight"] if arm.distilled else 0.0
        update = Update(student, reference, shards, weight)
        optimize(update, optimizer, stream, arm=arm, folder=folder)

    if main and teacher is not None and fingerprint(teacher) != teacher_hash:
        raise RuntimeError("the frozen teacher changed during the run")
    if spec["calibrate"]:
        if main:
            write_json(folder / "calibration.json", result)
            print(json.dumps(result), flush=True)
        return

    meta = {
        "identity": identity,
        "arm": arm,
        "seed": spec["seed"],
        "updates": arm.updates,
        "calibration": spec["calibration"],
        "teacher_sha256": teacher_hash,
    }
    if main:
        export(folder / "final", model, vocabulary, init, meta)
    dist.barrier()
    optimizer.finish_with_ema()
    if main:
        export(folder / "final_ema", model, vocabulary, init, meta)


def main():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("nccl", device_id=device)
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            run(Path(sys.argv[1]), device)
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
