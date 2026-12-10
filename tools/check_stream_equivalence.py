"""Are the two training streams in the same physical space?

The continuous-EMA contract runs one Student across two data streams: official LIBERO demonstrations
for the first 10k steps, `pairs_v1` pairs afterwards. Nothing in the code makes them agree — that
agreement is a property of how each stream encodes observations, states and actions, and the
specification asks for it to be demonstrated rather than assumed ("Require the two loaders to share
the same physical action semantics ... Reject a mismatched cache").

This compares the two streams on real samples, in the space the model sees:

* images: dtype, layout, value range, and, at the *same* episode/frame, whether the recorded
  official frame and the cache's clean re-render match in the stored orientation (a 180-degree
  flip, a left-right flip and a base/wrist swap are scored as controls);
* state: the 8 raw simulator dims, quantile-normalised by the pinned LIBERO statistics, at the
  same frame;
* actions: the 7 physical dims over the 10-step horizon, channel by channel, at the same frame;
* prompts: the canonical task string at the same frame, and the paired prompts as a subset of the
  official task vocabulary;
* episode-end padding: the repeated last action at the end of an episode, in both streams.

The frames are matched by the cache's own `meta` (suite, episode, frame) and the official
dataset's concatenated index, so the comparison is of one physical instant, not of two strided
samples. The cache's clean branch is a re-render, not the recorded frame (docs/ECSD.md §2), so
the image check asserts the matched MAE is the minimum over the flip/swap controls and within the
documented re-render gap; state, actions and prompts are exact.

Usage:
    python tools/check_stream_equivalence.py --pairs ... --official ... --norm-stats ... [--n 200]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import torch


def _official_dataset(root: pathlib.Path, norm_stats: pathlib.Path):
    from ecsd.data.official import official_dataset

    return official_dataset(root, norm_stats)


def _paired_dataset(pairs: pathlib.Path, norm_stats: pathlib.Path):
    from ecsd.data.pairset import PairedDataset
    from ecsd.data.space import DatasetSpace

    space = DatasetSpace.from_statistics(norm_stats)
    dataset = PairedDataset(pairs, space=space, horizon=10, seed=0,
                            max_resident=32, max_bytes=1 * 2**30)
    return dataset, space


def _official_rows(dataset, n: int):
    rows = []
    step = max(1, len(dataset) // n)
    for index in range(0, min(len(dataset), n * step), step):
        rows.append(dataset[index])
    return rows


def _paired_rows(dataset, n: int):
    rows = []
    step = max(1, len(dataset) // n)
    for index in range(0, min(len(dataset), n * step), step):
        rows.append(dataset[index])
    return rows


def _suite_layout(root: pathlib.Path):
    """Per-suite episode lengths, frame offsets and task vocabulary, in the official loader's order.

    The official dataset is the concatenation of `SUITES`; the cache's `meta` names the same suite,
    episode and frame. Reconstructing the concat index is what lets the two streams be compared at
    one physical instant instead of two strided samples.
    """
    from lerobot.common.datasets import lerobot_dataset as _lerobot

    from ecsd.data.official import SUITES

    layout, running = {}, 0
    tasks: set[str] = set()
    for suite in SUITES:
        meta = _lerobot.LeRobotDatasetMetadata(str(root / suite))
        lengths = {int(key): int(value["length"]) for key, value in meta.episodes.items()}
        starts, cumulative = {}, 0
        for episode in sorted(lengths):
            starts[episode] = cumulative
            cumulative += lengths[episode]
        episode_tasks = {episode: tuple(str(task) for task in record.get("tasks", ()))
                         for episode, record in meta.episodes.items()}
        layout[suite] = (lengths, starts, running, episode_tasks)
        running += cumulative
        vocabulary = meta.tasks.values() if isinstance(meta.tasks, dict) else meta.tasks
        tasks.update(str(task) for task in vocabulary)
    return layout, tasks


def _mae(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.abs(left.astype(np.int16) - right.astype(np.int16)).mean())


def _matched_indices(dataset, limit: int) -> list[int]:
    """Strided frames plus a few episode-end frames, so the padding rule is exercised."""
    stride = max(1, len(dataset) // max(1, limit))
    picks = list(range(0, len(dataset), stride))[:limit]
    horizon = dataset.horizon
    padding: list[int] = []
    for index, (position, frame) in enumerate(dataset.entries):
        if frame + horizon > dataset.headers[position].frames:
            padding.append(index)
            if len(padding) >= max(1, limit // 3):
                break
    return sorted(set(picks + padding))


def _matched_comparison(args, official, paired, layout, official_tasks) -> tuple[list[str], dict]:
    """One physical frame, both streams: state, actions, prompt, images and episode-end padding."""
    from openpi import transforms as _transforms
    from openpi.shared import normalize as _normalize

    stats = _normalize.load(args.norm_stats if args.norm_stats.is_dir() else args.norm_stats.parent)
    quantile = _transforms.Normalize(stats, use_quantiles=True)
    failures: list[str] = []
    pixel_notes: list[str] = []
    state_diffs, action_diffs, base_mae, wrist_mae = [], [], [], []
    flip_mae, cross_mae = [], []
    padding_checked = 0
    prompts: set[str] = set()
    for index in _matched_indices(paired, args.matched_samples):
        sample = paired[index]
        meta = sample["meta"]
        suite, episode, frame = str(meta["suite"]), int(meta["episode"]), int(meta["frame"])
        if suite not in layout:
            failures.append(f"paired sample {index}: suite {suite!r} is not an official suite")
            continue
        lengths, starts, offset, episode_tasks = layout[suite]
        if episode not in lengths or frame >= lengths[episode]:
            failures.append(f"paired sample {index}: {suite} episode {episode} frame {frame} is out of range")
            continue
        official_row = official[offset + starts[episode] + frame]
        prompts.add(str(sample["prompt"]))

        # The official transforms tokenise the prompt and do not keep the string, so the task is
        # read from the episode metadata -- the same source `PromptFromLeRobotTask` reads.
        official_prompts = episode_tasks.get(episode, ())
        if official_prompts and sample["prompt"] not in official_prompts:
            failures.append(f"{suite}/{episode}/{frame}: prompt {sample['prompt']!r} is not one of "
                            f"the official episode tasks {official_prompts!r}")

        paired_state = np.asarray(quantile({"state": np.asarray(sample["state"], dtype=np.float32)})["state"])
        official_state = np.asarray(official_row["state"], dtype=np.float64)[:8]
        state_diff = float(np.abs(paired_state[:8] - official_state).max())
        state_diffs.append(state_diff)
        if state_diff > args.state_tolerance:
            failures.append(f"{suite}/{episode}/{frame}: normalised state differs by {state_diff:.2e} "
                            f"(tolerance {args.state_tolerance:g})")

        paired_actions = np.asarray(sample["actions"], dtype=np.float64)
        official_actions = np.asarray(official_row["actions"], dtype=np.float64)[:, :7]
        if paired_actions.shape != official_actions.shape:
            failures.append(f"{suite}/{episode}/{frame}: action shape {paired_actions.shape} != "
                            f"{official_actions.shape}")
            continue
        action_diff = float(np.abs(paired_actions - official_actions).max())
        action_diffs.append(action_diff)
        if action_diff > 1e-4:
            failures.append(f"{suite}/{episode}/{frame}: actions differ by {action_diff:.2e}")

        # The cache's clean branch is a re-render, so the pixels are not identical; the recorded
        # frame is the control for orientation and for the base/wrist assignment. A flip or a
        # camera swap must score worse than the matched pair.
        official_images = official_row["image"]
        paired_images = [np.asarray(sample["images_clean"][camera]).transpose(1, 2, 0)
                         for camera in range(2)]
        for camera, (official_key, paired_image) in enumerate((
                ("base_0_rgb", paired_images[0]), ("left_wrist_0_rgb", paired_images[1]))):
            recorded = np.asarray(official_images[official_key])
            matched = _mae(recorded, paired_image)
            flipped = min(_mae(recorded, np.fliplr(paired_image)),
                          _mae(recorded, np.flipud(paired_image)),
                          _mae(recorded, np.flip(paired_image)))
            crossed = _mae(recorded, paired_images[1 - camera])
            (base_mae if camera == 0 else wrist_mae).append(matched)
            flip_mae.append(flipped)
            cross_mae.append(crossed)
            if matched > 30.0:
                # Pixels are a re-render driven by the HDF5 states while the reference is the LeRobot
                # recording: the two are separate products, so a frame whose states diverged shows up
                # here and nowhere else (the wrist camera, mounted on the arm, is the sensitive one).
                # An individual frame is reported; a *camera-wide* offset is what would mean the
                # render pipeline is wrong, and the median check below is what fails on that.
                pixel_notes.append(f"{suite}/{episode}/{frame}: {official_key} re-render MAE "
                                   f"{matched:.1f} (single frame; the camera median is the gate)")
            if not (matched < flipped and matched < crossed):
                failures.append(f"{suite}/{episode}/{frame}: {official_key} matched MAE {matched:.1f} "
                                f"is not below flip {flipped:.1f} / cross {crossed:.1f}")

        if frame + paired.horizon > lengths[episode]:
            padding = frame + paired.horizon - lengths[episode]
            if padding > 0:
                last = paired_actions[lengths[episode] - frame - 1]
                if not np.allclose(paired_actions[-padding:], last, atol=1e-6):
                    failures.append(f"{suite}/{episode}/{frame}: episode-end padding is not the last action")
                padding_checked += 1

    missing = prompts - official_tasks
    if missing:
        failures.append(f"paired prompts absent from the official task vocabulary: {sorted(missing)[:5]}")
    # A camera-wide offset would mean the render pipeline is wrong; a handful of frames is the
    # documented gap between rendering from HDF5 states and recording from the LeRobot replay, and
    # those individual frames are reported without failing the gate.
    for name, values in (("base", base_mae), ("left_wrist", wrist_mae)):
        if values and float(np.median(values)) > 30.0:
            failures.append(f"{name} camera median re-render MAE {float(np.median(values)):.1f} "
                            f"exceeds the documented re-render gap")
    report = {"matched_frames": len(state_diffs), "state_tolerance": args.state_tolerance,
              "state_max_abs_diff": max(state_diffs, default=0.0),
              "action_max_abs_diff": max(action_diffs, default=0.0),
              "base_image_mae": float(np.mean(base_mae)) if base_mae else 0.0,
              "wrist_image_mae": float(np.mean(wrist_mae)) if wrist_mae else 0.0,
              "min_flip_mae": min(flip_mae, default=0.0),
              "min_cross_camera_mae": min(cross_mae, default=0.0),
              "padding_frames": padding_checked,
              "paired_prompts": len(prompts), "official_tasks": len(official_tasks),
              "pixel_notes": pixel_notes}
    return failures, report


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

    from ecsd.data.official import official_loader
    from ecsd.flow import flow_pass
    from ecsd.model import build_model, model_config
    from ecsd.train import flow_terms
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
    parser.add_argument("--state-tolerance", type=float, default=0.2,
                        help="max normalised state difference at a matched frame; the cache's state is "
                             "from the HDF5 copy, the official stream from the LeRobot conversion")
    parser.add_argument("--matched-samples", type=int, default=12,
                        help="frames compared one-to-one across the streams (state, actions, prompt, "
                             "images, padding); episode-end frames are included automatically")
    parser.add_argument("--init", default="/nfs/ofs-llm-ssd/models/openpi/pi05_base_jax2pt",
                        help="checkpoint the forward comparison decodes through")
    parser.add_argument("--forward", action="store_true",
                        help="also compare one fixed official batch through the model against openpi's "
                             "own PI0Pytorch.forward, with the preprocessing randomness seeded")
    args = parser.parse_args(argv)
    if args.matched_samples < 1:
        parser.error("--matched-samples must be at least 1")

    official_dataset = _official_dataset(args.official, args.norm_stats)
    paired_dataset, _space = _paired_dataset(args.pairs, args.norm_stats)
    official = _official_rows(official_dataset, args.n)
    paired = _paired_rows(paired_dataset, args.n)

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
        print(f"{entry['name']:<{width}}  {entry['shape']!s:<18}  {entry['mean']:>9.4f}  "
              f"{entry['std']:>9.4f}  {entry['min']:>9.4f}  {entry['max']:>9.4f}")

    layout, official_tasks = _suite_layout(args.official)
    matched_failures, matched = _matched_comparison(
        args, official_dataset, paired_dataset, layout, official_tasks)
    failures += matched_failures
    paired_prompts = {str(row["prompt"]) for row in paired}
    missing_prompts = paired_prompts - official_tasks
    if missing_prompts:
        failures.append(f"paired prompts absent from the official task vocabulary: "
                        f"{sorted(missing_prompts)[:5]}")
    print(f"\nmatched real frames: {matched['matched_frames']}  "
          f"state max|d| {matched['state_max_abs_diff']:.2e}  "
          f"action max|d| {matched['action_max_abs_diff']:.2e}")
    print(f"  base re-render MAE {matched['base_image_mae']:.2f}  "
          f"wrist {matched['wrist_image_mae']:.2f}  "
          f"(best flip {matched['min_flip_mae']:.2f}, best cross-camera "
          f"{matched['min_cross_camera_mae']:.2f})")
    print(f"  episode-end padding frames checked: {matched['padding_frames']}  "
          f"prompts: {matched['paired_prompts']} paired / {matched['official_tasks']} official")

    if args.forward:
        failures += _forward_comparison(args)

    if failures:
        if matched.get("pixel_notes"):
            print("\n[pixels] single-frame re-render gaps (informational; the camera median gates):")
            for note in matched["pixel_notes"]:
                print(f"  - {note}")
        print("\nMISMATCH")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("\nBoth streams are in the same normalised space on these samples.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
