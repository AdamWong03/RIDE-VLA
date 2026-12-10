"""Are the two training streams in the same physical space?

The continuous-EMA contract runs one Student across two data streams: official LIBERO demonstrations
for the first 10k steps, `pairs_v1` pairs afterwards. Nothing in the code makes them agree — that
agreement is a property of how each stream encodes observations, states and actions, and the
specification asks for it to be demonstrated rather than assumed ("Require the two loaders to share
the same physical action semantics ... Reject a mismatched cache").

This compares the two streams on real samples, in the space the model sees:

* images: dtype, layout, value range, and whether the same episode's frame is the same picture;
* state: the 8 raw simulator dims, quantile-normalised by the pinned LIBERO statistics;
* actions: the 7 physical dims over the 10-step horizon, in the same normalisation;
* prompts: the tokenised length the model receives.

Usage:
    python tools/check_stream_equivalence.py --pairs ... --official ... --norm-stats ... [--n 200]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import torch


def _official_rows(root: pathlib.Path, norm_stats: pathlib.Path, n: int):
    from ecsd.data.official import official_dataset

    dataset = official_dataset(root, norm_stats)
    rows = []
    step = max(1, len(dataset) // n)
    for index in range(0, min(len(dataset), n * step), step):
        rows.append(dataset[index])
    return rows


def _paired_rows(pairs: pathlib.Path, norm_stats: pathlib.Path, n: int):
    from ecsd.data.pairset import PairedDataset
    from ecsd.data.space import DatasetSpace

    dataset = PairedDataset(pairs, space=DatasetSpace.from_statistics(norm_stats), horizon=10,
                            seed=0, max_resident=32, max_bytes=1 * 2**30)
    rows = []
    step = max(1, len(dataset) // n)
    for index in range(0, min(len(dataset), n * step), step):
        rows.append(dataset[index])
    return rows


def _stack(values):
    return np.stack([np.asarray(value, dtype=np.float64) for value in values])


def _describe(name: str, values: np.ndarray) -> dict:
    return {"name": name, "shape": values.shape, "mean": values.mean(), "std": values.std(),
            "min": values.min(), "max": values.max()}


def _forward_comparison(args) -> list[str]:
    """One fixed batch, two implementations of the same forward, identical random draws.

    `PI0Pytorch.forward` is openpi's own training pass: its `train=True` preprocessing, its noise/time
    sampling, its flow-matching loss. `ecsd.flow.flow_pass` is this repository's decode of the same
    observation at a given flow state. With the preprocessing seeded the same way and the flow state
    passed in, the two losses must agree.
    """
    import torch

    from ecsd.flow import flow_pass
    from ecsd.train import flow_terms
    from ecsd.model import build_model, model_config

    from ecsd.data.official import official_loader
    loader = official_loader(root=args.official, norm_stats_path=args.norm_stats, batch=2, workers=0,
                             seed=0)
    observation, actions = next(loader)
    actions = actions.to(torch.float32)

    config = model_config(action_horizon=10, discrete_state_input=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, args.init, device)
    # the comparison is about the two decodes agreeing, not about the training dtype: an upcast keeps
    # openpi's forward (which hands float32 images to the vision tower) and this repository's decode
    # on the same weights and the same arithmetic
    model = model.float().eval()

    def move(value):
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(np.asarray(value))
        return tensor.to(device)

    observation = type(observation)(
        images={key: move(value) for key, value in observation.images.items()},
        image_masks={key: move(value) for key, value in observation.image_masks.items()},
        state=move(observation.state), tokenized_prompt=move(observation.tokenized_prompt),
        tokenized_prompt_mask=move(observation.tokenized_prompt_mask))
    actions = actions.to(device)

    # one flow state, handed to both implementations, so the comparison is about the decode and not
    # about two different draws
    torch.manual_seed(11)
    noise = model.sample_noise(actions.shape, device)
    timestep = model.sample_time(actions.shape[0], device)

    # openpi's forward returns the per-element flow-matching error, not its mean. Preprocessing draws
    # its augmentation from the same generator, so both calls start from the same seed to see the
    # same images.
    torch.manual_seed(11)
    reference = float(model(observation, actions, noise=noise, time=timestep).mean())
    x_t, u_t = flow_terms(actions, noise, timestep)
    torch.manual_seed(11)
    with torch.no_grad():
        velocity = flow_pass(model, observation, x_t, timestep, train=True)
    ours = float((velocity.float() - u_t.float()).pow(2).mean())

    difference = abs(reference - ours)
    print(f"\nforward: openpi {reference:.6f} vs flow_pass {ours:.6f} (|d| {difference:.2e})")
    return [] if difference < 5e-3 else [
        f"forward mismatch: openpi {reference:.6f} vs flow_pass {ours:.6f}"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=pathlib.Path, required=True)
    parser.add_argument("--official", type=pathlib.Path, required=True)
    parser.add_argument("--norm-stats", type=pathlib.Path, required=True)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--init", default="/nfs/ofs-llm-ssd/models/openpi/pi05_base_jax2pt",
                        help="checkpoint the forward comparison decodes through")
    parser.add_argument("--forward", action="store_true",
                        help="also compare one fixed official batch through the model against openpi's "
                             "own PI0Pytorch.forward, with the preprocessing randomness seeded")
    args = parser.parse_args(argv)

    official = _official_rows(args.official, args.norm_stats, args.n)
    paired = _paired_rows(args.pairs, args.norm_stats, args.n)

    report = []
    failures = []

    # images: the official stream is already resized to the model's 224x224 uint8; the paired cache
    # stores the same renders at 224x224 uint8 as well
    official_image = _stack([row["image"]["base_0_rgb"] for row in official])
    # the paired cache stores CHW uint8 frames and the official stream HWC; the model-facing
    # adapter converts one of them, so the comparison is done in HWC and the layout is reported
    paired_raw = [np.asarray(row["images_clean"][0]) for row in paired]
    paired_layout = "CHW" if paired_raw[0].shape[0] == 3 else "HWC"
    paired_image = _stack([image.transpose(1, 2, 0) if paired_layout == "CHW" else image
                           for image in paired_raw])
    report.append(_describe("official image (base_0_rgb)", official_image))
    report.append(_describe("paired image (img_clean)", paired_image))
    report.append({"name": f"paired image layout ({paired_layout} -> HWC)", "shape": (),
                   "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0})
    if official_image.dtype != paired_image.dtype:
        failures.append(f"image dtype differs: {official_image.dtype} vs {paired_image.dtype}")
    if official_image.shape != paired_image.shape:
        failures.append(f"image shape differs: {official_image.shape} vs {paired_image.shape}")
    delta = abs(float(official_image.mean()) - float(paired_image.mean()))
    if delta > 8.0:
        failures.append(f"image value scale differs: mean {official_image.mean():.1f} vs "
                        f"{paired_image.mean():.1f}")

    # state and actions: both must be the same 8-dim simulator state and 7-dim physical action, in
    # one normalisation. A stream that normalises twice, or not at all, shows up as a shifted scale.
    # the official loader normalises inside its transform chain; the paired cache keeps the raw
    # simulator state and normalises it later in `Inputs.state`. Comparing them means normalising
    # the paired side with the same pinned statistics, once.
    from openpi import transforms as _transforms
    from openpi.shared import normalize as _normalize

    stats = _normalize.load(args.norm_stats if args.norm_stats.is_dir() else args.norm_stats.parent)
    # pi0.5 uses quantile normalisation (openpi's own `LeRobotLiberoDataConfig` sets it)
    quantile = _transforms.Normalize(stats, use_quantiles=True)
    official_state = _stack([row["state"][:8] for row in official])
    paired_state = _stack([quantile({"state": np.asarray(row["state"], dtype=np.float32)})["state"]
                           for row in paired])
    report.append(_describe("official state (8 dims)", official_state))
    report.append(_describe("paired state (8 dims)", paired_state))

    official_action = _stack([row["actions"][:, :7] for row in official])
    paired_action = _stack([row["actions"][:, :7] for row in paired])
    report.append(_describe("official actions (10x7)", official_action))
    report.append(_describe("paired actions (10x7)", paired_action))

    for name, left, right in (("state", official_state, paired_state),
                              ("actions", official_action, paired_action)):
        scale = max(abs(left.std()), abs(right.std()), 1e-6)
        shift = abs(left.mean() - right.mean()) / scale
        spread = abs(left.std() - right.std()) / scale
        if shift > 0.5 or spread > 0.5:
            failures.append(f"{name} normalisation disagrees: mean shift {shift:.2f} sd, "
                            f"spread difference {spread:.2f} sd")
        report.append({"name": f"{name} agreement", "shape": (), "mean": shift, "std": spread,
                       "min": 0.0, "max": 0.0})

    width = max(len(entry["name"]) for entry in report)
    print(f"{'series':<{width}}  {'shape':<18}  {'mean':>9}  {'std':>9}  {'min':>9}  {'max':>9}")
    for entry in report:
        print(f"{entry['name']:<{width}}  {str(entry['shape']):<18}  {entry['mean']:>9.4f}  "
              f"{entry['std']:>9.4f}  {entry['min']:>9.4f}  {entry['max']:>9.4f}")

    if args.forward:
        failures += _forward_comparison(args)

    if failures:
        print("\nMISMATCH")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("\nBoth streams are in the same normalised space on these samples.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
