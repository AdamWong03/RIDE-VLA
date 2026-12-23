"""Exercise calibration, all three objectives, AdamW and EMA without model files or a simulator."""

from __future__ import annotations

import argparse
import copy
import json

import torch
from torch import nn

from aefd import calibration
from aefd.model import Prompts, fingerprint, frozen_copy
from aefd.objective import losses, prepare_batch, sample_flow
from aefd.optim import Optimizer, Shards
from aefd.recipe import ACTION_DIM, CONTROL_DIM, HORIZON, RECIPE, Arm
from aefd.step import Update


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(6, 16)
        self.expert = nn.Linear(16 + ACTION_DIM + 1, ACTION_DIM)

    def forward(self, obs, x_t, time):
        features = self.encoder(obs.pixels.mean((-2, -1)).flatten(1)).tanh()
        prefix = torch.cat((features, time[:, None]), 1)
        return self.expert(torch.cat((prefix[:, None].expand(-1, HORIZON, -1), x_t), dim=-1))


def synthetic(device, arm, steps):
    rng = torch.Generator(device=device).manual_seed(42)
    bank = Prompts(
        torch.ones(2, 8, device=device, dtype=torch.long),
        torch.ones(2, 8, device=device, dtype=torch.bool),
        torch.tensor([False, True], device=device),
    )
    for _ in range(steps):
        reference = torch.randint(0, 256, (8, 2, 3, 16, 16), device=device, dtype=torch.uint8, generator=rng)
        clean = torch.arange(8, device=device) < 2
        student = reference.clone()
        student[2:, 0] //= 2
        raw = {
            "task": torch.arange(8, device=device) % 2,
            "clean": clean,
            "images": student,
            "reference": reference,
            "actions": torch.randn(8, HORIZON, CONTROL_DIM, device=device, generator=rng),
        }
        batch = prepare_batch(raw, bank, arm, rng)
        yield batch, sample_flow(batch.actions, rng)


def smoke(device):
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(42)
    initial = TinyPolicy().to(device)
    teacher = frozen_copy(initial)
    before = fingerprint(teacher)
    shards = Shards(initial.encoder.parameters())
    norms = []
    for batch, point in synthetic(device, Arm.DIRECT_VEL, RECIPE.calibration_steps):
        fm, sd = losses(initial, teacher, batch, point)
        norms.append(calibration.measure(shards, fm, sd))
    weight = calibration.grad_weight(*torch.stack(norms).mean(0).tolist())
    first, results = {}, {}
    for arm in (Arm.FM, Arm.DIRECT_VEL, Arm.SAME_VIEW):
        model = copy.deepcopy(initial)
        shards = Shards(model.parameters())
        optimizer = Optimizer(shards)
        update = Update(model, teacher if arm.distilled else None, shards, weight if arm.distilled else 0)
        for i, (batch, point) in enumerate(synthetic(device, arm, 4), 1):
            fm, sd = update(i, batch, point) if device.type == "cuda" else update.backward(batch, point)
            if i == 1:
                first[arm] = shards.grads.clone()
                results[arm] = {"fm": fm.item(), "sd": sd.item()}
            optimizer.step(RECIPE.peak_lr)
        if torch.equal(optimizer.master, optimizer.ema):
            raise AssertionError("the EMA did not lag behind the updated student")
    if (
        results[Arm.SAME_VIEW]["sd"] != 0
        or not torch.equal(first[Arm.FM], first[Arm.SAME_VIEW])
        or results[Arm.DIRECT_VEL]["sd"] <= 0
        or torch.equal(first[Arm.FM], first[Arm.DIRECT_VEL])
    ):
        raise AssertionError("invalid first-step control")
    if fingerprint(teacher) != before or any(p.grad is not None for p in teacher.parameters()):
        raise AssertionError("the frozen model received an update")
    return {"synthetic": True, "weight": weight, "first": results, "frozen": True, "g1_g3_gradients_equal": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = smoke(torch.device("cuda:0" if args.cuda else "cpu"))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
