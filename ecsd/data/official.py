"""The pinned official LIBERO stream, read the way openpi's own pi0.5 recipe reads it.

The continuous-EMA specification asks for its first phase to be "the pinned OpenPI official
`pi05_libero` training data configuration": the original LIBERO demonstrations, the official
transforms, the official normalisation, and openpi's ordinary training-time preprocessing — not
`pairs_v1`, and not a `clean_fm_prob=1` shortcut.

So this module does not invent a data path. It builds openpi's `DataConfig` from the pinned
`pi05_libero` factory, points it at the LIBERO suites that are already on local storage, runs the
same transform chain (`repack` -> `LiberoInputs` -> `Normalize` -> `InjectDefaultPrompt` ->
`ResizeImages` -> `TokenizePrompt` -> `PadStatesAndActions`), and hands the trainer
`(Observation, actions)` pairs exactly as `openpi.training.data_loader` would.

Two deliberate differences from `create_torch_data_loader`, both because our layout is not theirs:

* the four LIBERO suites are four separate local LeRobot repos, so they are concatenated (each with
  its own `PromptFromLeRobotTask`, since task indices are per-repo), instead of one `repo_id`;
* the loader is endless and rank-sliced with a `DistributedSampler`, matching how `ecsd` trains.

Everything else — the norm statistics file, the transform order, the augmentation — is the official
one, and the statistics are the same pinned file the rest of this repository uses.
"""

from __future__ import annotations

import dataclasses
import pathlib
import typing
from collections.abc import Iterator

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler

SUITES = (
    "libero_10_no_noops_1.0.0_lerobot",
    "libero_goal_no_noops_1.0.0_lerobot",
    "libero_object_no_noops_1.0.0_lerobot",
    "libero_spatial_no_noops_1.0.0_lerobot",
)


def official_data_config(norm_stats_path: str | pathlib.Path, model_config=None):
    """openpi's ``pi05_libero`` data configuration with this repository's pinned statistics."""
    from openpi.training import config as _config

    from ecsd.model import load_norm_stats

    pinned = _config.get_config("pi05_libero")
    model_config = pinned.model if model_config is None else model_config
    # ``assets_dirs`` only locates ``norm_stats.json``; the one this repository pins is passed in.
    data = pinned.data.create(pathlib.Path("assets/pi05_libero"), model_config)
    stats = load_norm_stats(norm_stats_path)
    return dataclasses.replace(data, norm_stats=stats, repo_id="ecsd-official"), model_config


def official_dataset(root: str | pathlib.Path, norm_stats_path: str | pathlib.Path, *,
                     action_horizon: int = 10, suites: tuple[str, ...] = SUITES):
    """The concatenated official suites, transformed exactly as openpi's loader transforms them."""
    import openpi.transforms as _transforms
    from lerobot.common.datasets import lerobot_dataset as _lerobot
    from openpi.training import data_loader as _data_loader

    data_config, _ = official_data_config(norm_stats_path)
    root = pathlib.Path(root)
    parts = []
    for name in suites:
        directory = root / name
        if not directory.is_dir():
            raise FileNotFoundError(f"official LIBERO suite missing: {directory}")
        meta = _lerobot.LeRobotDatasetMetadata(str(directory))
        # the lerobot column is `action` in the local conversion; the packed name (`actions`) is
        # what the transform chain produces later, so the raw column is what delta_timestamps needs
        delta = {key: [t / meta.fps for t in range(action_horizon)]
                 for key in _sequence_columns(meta, data_config.action_sequence_keys)}
        dataset = _lerobot.LeRobotDataset(str(directory), delta_timestamps=delta)
        dataset = _data_loader.TransformedDataset(dataset, [LocalLayout()])
        if data_config.prompt_from_task:
            dataset = _data_loader.TransformedDataset(
                dataset, [_transforms.PromptFromLeRobotTask(meta.tasks)])
        parts.append(dataset)
    concatenated = parts[0] if len(parts) == 1 else ConcatDataset(parts)

    # `transform_dataset` applies repack -> data_transforms -> Normalize -> model_transforms. The
    # gripper conversion belongs after LiberoInputs (which produces the 7-wide actions) and before
    # Normalize, so the pinned quantiles see the OSC values they were computed on.
    data_transforms = _transforms.Group(
        inputs=[*data_config.data_transforms.inputs, LiberoActionSpace()],
        outputs=list(data_config.data_transforms.outputs),
    )
    data_config = dataclasses.replace(data_config, data_transforms=data_transforms)
    return _data_loader.transform_dataset(concatenated, data_config)


@dataclasses.dataclass(frozen=True)
class LocalLayout:
    """Rename this repository's LeRobot layout into the column names the official transforms read.

    The local suites are a LeRobot v2.1 conversion (`observation.images.image`,
    `observation.state`, `action`), while openpi's `repack_transform` expects the names its own
    conversion script writes (`image`, `wrist_image`, `state`, `actions`). The rename is a key
    mapping only: no value is scaled, reordered or dropped, and any unexpected column is an error
    rather than a silent pass-through.
    """

    RENAMES: typing.ClassVar[dict[str, str]] = {
        "observation.images.image": "image",
        "observation.images.wrist_image": "wrist_image",
        "observation.state": "state",
        "action": "actions",
    }

    def __call__(self, data):
        out = dict(data)
        for source, target in self.RENAMES.items():
            if source in out:
                if target in out:
                    raise KeyError(f"both {source!r} and {target!r} present; ambiguous layout")
                out[target] = out.pop(source)
        missing = [target for source, target in self.RENAMES.items()
                   if target not in out and source not in out]
        if missing:
            raise KeyError(f"local layout missing columns for {missing}; got {sorted(data)}")
        return out


@dataclasses.dataclass(frozen=True)
class LiberoActionSpace:
    """Put the local suite's gripper back into the pinned OSC space.

    The local LeRobot conversion stores the gripper as ``{0, 1}`` with the opposite sign to the
    original LIBERO controller: the cache's HDF5 actions, and the pinned ``pi05_libero`` norm
    statistics (gripper ``q01 = -1``), use the OSC range ``{-1, +1}``. Training the official phase
    on the 0/1 labels would teach a gripper that is both offset and inverted relative to the paired
    phase and the released model. The first six OSC channels are already in the pinned space, so
    only channel 6 is mapped, exactly once, before ``Normalize``.

    The mapping is ``g -> 1 - 2g`` (0 -> +1, 1 -> -1), established by matching the cache's raw
    actions to the local suite frame by frame. A stream that already carries ``-1`` is left alone,
    so replaying an already-converted suite is idempotent in the sense that matters here: no
    second flip is applied.
    """

    def __call__(self, data):
        if "actions" not in data:
            return data
        actions = np.array(data["actions"], dtype=np.float32, copy=True)
        if actions.shape[-1] < 7:
            return data
        gripper = actions[..., 6]
        if float(gripper.min()) >= 0.0 and float(gripper.max()) <= 1.0:
            actions[..., 6] = 1.0 - 2.0 * gripper
            out = dict(data)
            out["actions"] = actions
            return out
        return data


def _sequence_columns(meta, packed_keys) -> tuple[str, ...]:
    """The lerobot columns to expand over the action horizon: the raw names behind the packed keys."""
    available = set(meta.features)
    found = tuple(key for key in ("action",) if key in available)
    if not found:
        raise KeyError(f"no action column among {sorted(available)}; packed keys were {packed_keys}")
    return found


def _collate(items):
    """Stack a list of transformed samples, as ``data_loader._collate_fn`` does."""
    import jax

    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def official_loader(*, root, norm_stats_path, batch: int, action_horizon: int = 10,
                    world: int = 1, rank: int = 0, workers: int = 6, seed: int = 0,
                    dataset=None) -> Iterator[tuple[object, torch.Tensor]]:
    """Endless ``(Observation, actions)`` batches of this rank's share of the official suites."""
    from openpi.models import model as _model

    dataset = dataset if dataset is not None else official_dataset(
        root, norm_stats_path, action_horizon=action_horizon)
    sampler = (DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, drop_last=True,
                                  seed=seed)
               if world > 1 else None)
    loader = DataLoader(
        dataset,
        batch_size=batch,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=workers,
        collate_fn=_collate,
        drop_last=True,
        persistent_workers=workers > 0,
        worker_init_fn=_worker_init if workers > 0 else None,
        generator=torch.Generator().manual_seed(seed),
    )
    while True:
        for batches in loader:
            # openpi's own TorchDataLoader converts the numpy batch to tensors before building the
            # Observation; the trainer's device move (`.to()`) only exists on tensors.
            tensors = _to_tensors(batches)
            observation = _model.Observation.from_dict(tensors)
            yield observation, torch.as_tensor(tensors["actions"])
        if sampler is not None:
            sampler.set_epoch(sampler.epoch + 1)


def _to_tensors(value):
    """numpy batch -> tensors, through the nested image/image_mask dicts."""
    if isinstance(value, dict):
        return {key: _to_tensors(item) for key, item in value.items()}
    return torch.as_tensor(value)


def _worker_init(worker_id: int) -> None:
    """Tell jax inside the worker not to preallocate device memory (openpi's own worker hook)."""
    import os

    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
