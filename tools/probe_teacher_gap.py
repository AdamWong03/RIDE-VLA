#!/usr/bin/env python3
"""How good is a candidate distillation teacher? Measure its clean-view decode, no training.

Why this exists. The distillation target is the frozen checkpoint's own decode of the *clean* view
(``ecsd/train.py``: ``reference_net`` is built from ``--init``). That only means "a competent action"
if the checkpoint is already competent on these tasks. Starting from ``pi05_base`` therefore puts an
incompetent teacher behind a 7-channel MSE, which teaches the wrong function rather than nothing.
This tool quantifies that before any GPU-hours are spent:

* ``mse7(v_teacher - u_t)``: how far each teacher's decode is from the demonstration velocity, and
* ``mse7(v_A - v_B)``: how far two candidate teachers are from each other.

Read it like this: if ``v_base`` is much further from ``u_t`` than ``v_libero`` is, then a from-base
run that distils toward ``v_base`` is optimising toward a worse function than the one it starts from,
and the fix is a decoupled teacher (``--reference``), not more steps.

Usage::

    python tools/probe_teacher_gap.py \
        --teacher base=/nfs/.../pi05_base_jax2pt \
        --teacher libero=/nfs/.../pi05_libero_jax2pt \
        --data "$ECSD_PAIRS" --norm-stats "$ECSD_NORM_STATS" --batches 8 --batch 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ecsd.data.pairset import PairedDataset, collate  # noqa: E402
from ecsd.data.space import DatasetSpace  # noqa: E402
from ecsd.flow import VelocityNet  # noqa: E402
from ecsd.model import (  # noqa: E402
    ACTION_DIM_REAL,
    CAMERA_SLOTS,
    CLEAN,
    PERTURBED,
    Inputs,
    build_model,
    load_norm_stats,
    model_config,
)
from ecsd.train import flow_terms  # noqa: E402


def parse_pairs(values: list[str]) -> dict[str, Path]:
    pairs = {}
    for value in values:
        name, _, path = value.partition("=")
        if not _:
            raise SystemExit(f"--teacher expects NAME=PATH, got {value!r}")
        pairs[name] = Path(path)
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", action="append", required=True, metavar="NAME=PATH",
                        help="candidate checkpoint; repeat for each")
    parser.add_argument("--data", type=Path, required=True, help="pair cache (the training data)")
    parser.add_argument("--norm-stats", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=8, help="batches to average over")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--action-horizon", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7, help="noise/time draws, shared by all teachers")
    parser.add_argument("--out", type=Path, default=None, help="optional JSON report")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU: the decode is a 3.6b forward pass")
    device = torch.device("cuda:0")

    config = model_config(action_horizon=args.action_horizon, discrete_state_input=None)
    norm_stats = load_norm_stats(args.norm_stats)
    space = DatasetSpace.from_statistics(args.norm_stats)
    space.validate_norm_stats(norm_stats)
    inputs = Inputs(norm_stats=norm_stats, action_dim=config.action_dim,
                    max_token_len=config.max_token_len, discrete_state=bool(config.discrete_state_input))

    dataset = PairedDataset(args.data, space=space, horizon=args.action_horizon, seed=args.seed,
                            max_resident=32, max_bytes=1 * 2**30)
    torch.manual_seed(args.seed)

    teachers = {}
    for name, path in parse_pairs(args.teacher).items():
        if not (path / "model.safetensors").is_file():
            raise SystemExit(f"{name}: {path}/model.safetensors is missing")
        model = build_model(config, path, device)
        teachers[name] = VelocityNet(model, image_keys=CAMERA_SLOTS).requires_grad_(False).eval()
        print(f"loaded {name}: {path}", flush=True)

    # one frozen draw of (eps, t) per batch, shared by every teacher: the comparison is of decodes,
    # not of two different flow states
    rows: list[dict] = []
    for index in range(args.batches):
        samples = [dataset[(index * args.batch + offset) % len(dataset)] for offset in range(args.batch)]
        batch = collate(samples)
        with torch.no_grad():
            actions = inputs.actions(batch, device)
            noise = teachers[next(iter(teachers))].model.sample_noise(actions.shape, device)
            time = teachers[next(iter(teachers))].model.sample_time(actions.shape[0], device)
            x_t, u_t = flow_terms(actions, noise, time)
            record = {"batch": index}
            for name, net in teachers.items():
                for view, key in (("clean", CLEAN), ("perturbed", PERTURBED)):
                    out = net(inputs.observation(batch, image_key=key, device=device), x_t, time)
                    gap = (out[..., :ACTION_DIM_REAL] - u_t[..., :ACTION_DIM_REAL]).pow(2).mean()
                    record[f"{name}_{view}_mse7_vs_u"] = float(gap)
                    if view == "clean":
                        record[f"_v_{name}"] = out[..., :ACTION_DIM_REAL].detach().float().cpu()
            rows.append(record)
        print(f"  batch {index + 1}/{args.batches}", flush=True)

    names = list(teachers)
    summary: dict[str, float] = {}
    for key in ("mse7_vs_u",):
        for name in names:
            for view in ("clean", "perturbed"):
                summary[f"{name}_{view}_{key}"] = sum(r[f"{name}_{view}_{key}"] for r in rows) / len(rows)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            values = [float((r[f"_v_{a}"] - r[f"_v_{b}"]).pow(2).mean()) for r in rows]
            summary[f"gap_{a}_vs_{b}"] = sum(values) / len(values)

    print("\nteacher probe (7 physical channels, mean over "
          f"{args.batches} batches x {args.batch} rows)")
    width = max(len(k) for k in summary)
    for key in sorted(summary):
        print(f"  {key:{width}s}  {summary[key]:.6f}")
    print("\nreading: mse7_vs_u is the teacher's own error against the demonstration velocity;")
    print("gap_A_vs_B is how far two candidate teachers' clean decodes are from each other.")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"teachers": {k: str(v) for k, v in
                                                     parse_pairs(args.teacher).items()},
                                        "batches": args.batches, "batch": args.batch,
                                        "summary": summary}, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
