"""Same-state pairs read straight from the offline render cache (docs/AEFD.md §6).

One sample is one frame of one cached episode, in two observations that share that frame's
physical state, its state vector and its action chunk. Everything that could make the two
branches disagree is fixed here, once, by construction rather than checked downstream:

* both branches are frame ``t`` of the same cached episode -- the cache stores the clean render
  and each variant at every frame, so the perturbed branch can never come from a neighbour. An
  off-by-one would put one step of robot motion inside a "same state" pair, which is the error
  docs/AEFD.md §2 spends a gate on;
* both branches go through :func:`preprocess_frame` -- 180-degree rotation plus resize-with-pad to
  224 -- because the recorded LeRobot frames are the rotated renders (docs/AEFD.md §2) and LIBERO's own eval
  harness rotates before feeding the policy. **The evaluation client must use the same transform**
  (aspect preserved, bilinear, centred, black pad); a pair rotated on one side and not the other
  carries a 180-degree difference larger than the perturbation it is meant to teach;
* the action chunk is read once, at ``t``, and stored once: there is no per-branch action.

Historical arms draw the variant per access. Fixed v2 keeps a variant and rewrite
per demonstration. V3 fixes the camera, draws one shared instruction per pair and
applies sensor noise independently to each view. All paths count samples through
:meth:`aefd.data.pairs.PairedPerturbationSampler.note_prepaired`.

Nothing here imports torch, MuJoCo or h5py: a DataLoader worker in the training process reads
numpy arrays and decodes JPEGs.
"""
from __future__ import annotations

import copy
import json
import zlib
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from aefd.data.axes_v3 import (
    AxisSampler,
    build_single_factor_pair,
    validate_axis_probs,
    validate_photometric_params,
)
from aefd.data.cache import CachedEpisode, EpisodeCache, FrameSource
from aefd.data.paired_protocol import PROTOCOL_V3, fixed_paraphrase, training_validator
from aefd.data.pairs import PairedPerturbationSampler
from aefd.data.sensor_v3 import augment_sensor
from aefd.data.space import DatasetSpace

#: Camera order of a pair (§6), named by the observation keys the cache stores.
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
#: The wrist-masked paired protocol reads only the external camera plane.
WRIST_MASKED_CAMERAS = CAMERAS[:1]

#: Side of the square every camera is resized to; the policy's patch grid assumes it.
FRAME_SIDE = 224


def preprocess_frame(frame: Image.Image | np.ndarray, size: int = FRAME_SIDE) -> np.ndarray:
    """``(H, W, 3)`` uint8 -> ``(size, size, 3)`` uint8, rotated 180 degrees and resize-padded.

    The rotation is :data:`aefd.data.index.ORIENTATIONS` ``"rot180"`` -- the same flip the
    frame/state alignment check scores, so the two cannot disagree about which orientation the
    training data is in. The resize keeps the aspect ratio and centres the result on a black
    ``size x size`` canvas, which is what the evaluation client does; a pair that is padded or
    rotated on one branch only would differ by more than the perturbation.
    """
    # JPEG decoding already produced a PIL image. A NumPy flip would send a
    # negative-stride view back through Image.fromarray for every camera.
    image = frame if isinstance(frame, Image.Image) else Image.fromarray(np.asarray(frame, dtype=np.uint8))
    image = image.transpose(Image.Transpose.ROTATE_180)
    width, height = image.size
    if width == height == size:
        return np.asarray(image)
    ratio = max(width / size, height / size)
    resized = image.resize(
        (int(width / ratio), int(height / ratio)), resample=Image.Resampling.BILINEAR
    )
    if resized.size == (size, size):
        return np.asarray(resized)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(resized, ((size - resized.size[0]) // 2, (size - resized.size[1]) // 2))
    return np.asarray(canvas)


@dataclass(frozen=True)
class EpisodeHeader:
    """What the dataset needs to index one cached episode without loading its frames."""

    path: Path
    frames: int
    variants: int
    task: str | None = None


def has_frames(names: set[str], prefix: str, camera: str) -> bool:
    return f"{prefix}img_{camera}" in names or f"{prefix}img_{camera}blob" in names


def read_header(path: Path, *, cameras: Sequence[str] = CAMERAS, validate=None) -> EpisodeHeader:
    """Read only what indexing needs, and refuse a cache that cannot serve a pair.

    The camera keys and the presence of at least one variant are checked here, once, because a
    missing branch is a broken cache: a dataset that skipped the check would have to branch per
    sample to stay alive, which is exactly the fallback §6 forbids.
    """
    with np.load(Path(path), allow_pickle=False) as handle:
        names = set(handle.files)
        frames = int(handle["proprio"].shape[0])
        variants = int(handle["n_variants"])
        task = validate(path, handle, variants, frames) if validate is not None else None
        missing = [
            camera
            for camera in cameras
            if not has_frames(names, "", camera) or not has_frames(names, "var0_", camera)
        ]
    if frames < 1:
        raise ValueError(f"{path}: {frames} frames")
    if variants < 1:
        raise ValueError(f"{path}: {variants} perturbed variant(s); a pair cache needs at least one")
    if missing:
        raise ValueError(f"{path}: no clean and/or var0 frames for camera(s) {missing}")
    return EpisodeHeader(path=Path(path), frames=frames, variants=variants, task=task)


def episode_index(path: Path) -> int:
    """``suite__task__source__<index:05d>.npz`` -> the LeRobot episode index it was built from."""
    return int(Path(path).stem.split("__")[-1])


def cameras(images: Mapping[str, FrameSource], frame: int, size: int,
            camera_names: Sequence[str] = CAMERAS) -> np.ndarray:
    """``(len(camera_names), 3, size, size)`` uint8, camera-major, one frame of one episode."""
    planes = [
        preprocess_frame(images[camera].frame(frame), size).transpose(2, 0, 1)
        for camera in camera_names
    ]
    return np.stack(planes)


def action_chunk(actions: np.ndarray, frame: int, horizon: int) -> np.ndarray:
    """``(horizon, A)`` starting at ``frame``, repeating the last action past episode end.

    Matches LeRobot's ``LeRobotDataset._get_query_indices`` (``min(ep_end - 1, idx + delta)``),
    so terminal task-completion frames are kept instead of dropping the last ``horizon - 1``
    frames of every episode.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    end = frame + horizon
    if end <= len(actions):
        return actions[frame:end]
    tail = actions[frame:]
    pad = np.repeat(actions[-1:], end - len(actions), axis=0)
    return np.concatenate([tail, pad], axis=0)


class PairedDataset:
    """``(frame, variant)`` pairs from the historical or fixed-pair cache.

    ``__getitem__`` returns the §6 sample contract::

        images_clean      (2, 3, 224, 224) uint8   identity render of this frame's state
        images_perturbed  (2, 3, 224, 224) uint8   the same frame under the drawn variant
        state             (8,)             float32 raw simulator proprioception
        actions           (horizon, 7)     float32 q99-normalised on all seven channels
        valid_steps       int                      recorded steps before tail padding (fixed pairs)
        prompt            str                      the task instruction (canonical)
        prompt_perturbed  str                      the instruction the perturbed branch may use
        meta              dict                     suite, task, episode, frame, category, severity

    The two include flags omit unused image streams before loading and decoding.
    Wrist-masked arms read one camera per requested view.
    Header checks and all sampling decisions remain identical across arms.

    ``space`` normalises action labels only. State stays raw until ``Inputs.observation``,
    exactly as in evaluation; normalising it here would apply the quantile transform twice.

    V2 uses the canonical ``prompt`` for clean inputs and a fixed
    ``prompt_perturbed`` for perturbed inputs. V3 sets both to the same
    per-access draw, leaving the canonical task in metadata.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        space: DatasetSpace,
        horizon: int = 10,
        seed: int = 0,
        image_size: int = FRAME_SIDE,
        max_resident: int = 512,
        max_bytes: int = 4 * 2**30,
        paraphrases: Mapping[str, Sequence[str]] | None = None,
        paraphrase_prob: float = 0.0,
        sensor_aug_prob: float = 0.0,
        axis_probs: Mapping[str, float] | None = None,
        photometric_params: Mapping[str, tuple[float, float]] | None = None,
        include_clean: bool = True,
        include_perturbed: bool = True,
        fixed_pairing: bool = False,
        strict_training: bool = False,
        camera_names: Sequence[str] = CAMERAS,
        expected_protocol: str | Sequence[str] | None = None,
    ) -> None:
        if not 0.0 <= paraphrase_prob <= 1.0:
            raise ValueError(f"paraphrase_prob must be in [0, 1], got {paraphrase_prob}")
        if not 0.0 <= sensor_aug_prob <= 1.0:
            raise ValueError(f"sensor_aug_prob must be in [0, 1], got {sensor_aug_prob}")
        self.paraphrases = paraphrases
        self.paraphrase_prob = float(paraphrase_prob)
        self.sensor_aug_prob = float(sensor_aug_prob)
        self.fixed_pairing = bool(fixed_pairing)
        if photometric_params is not None and axis_probs is None:
            raise ValueError("photometric_params requires axis_probs")
        if axis_probs is not None and not self.fixed_pairing:
            raise ValueError("single-factor axis mode requires fixed_pairing")
        if axis_probs is not None and self.sensor_aug_prob:
            raise ValueError("single-factor axis mode disables independent sensor_aug_prob; set it to 0")
        self.axis_probs = None if axis_probs is None else validate_axis_probs(axis_probs)
        self.axis_sampler = None if self.axis_probs is None else AxisSampler.from_probs(self.axis_probs)
        self.photometric_params = (
            None if self.axis_probs is None else validate_photometric_params(photometric_params))
        self.camera_names = tuple(camera_names)
        self.cache = EpisodeCache(Path(root), max_resident=max_resident, max_bytes=max_bytes,
                                  include_clean=include_clean, include_perturbed=include_perturbed,
                                  camera_names=self.camera_names, retain_index=self.fixed_pairing)
        self.space = space
        self.horizon = int(horizon)
        self.image_size = int(image_size)
        paths = list(self.cache.paths)
        validate = None
        self.manifest_identity: dict[str, str | int] = {}
        self.protocol: str | None = None
        if strict_training:
            if not fixed_pairing or self.camera_names != WRIST_MASKED_CAMERAS:
                raise ValueError("strict training requires fixed pairs and a masked wrist")
            axis_needs_rewrites = bool(
                self.axis_probs is not None and self.axis_probs.get("language", 0.0) > 0.0)
            validate, self.manifest_identity = training_validator(
                Path(root), paths, paraphrases,
                require_rewrites=(axis_needs_rewrites if self.axis_probs is not None
                                  else self.paraphrase_prob > 0))
            self.protocol = self.manifest_identity.get("data_protocol")
            if expected_protocol is not None:
                allowed = (expected_protocol,) if isinstance(expected_protocol, str) else tuple(expected_protocol)
                if self.protocol not in allowed:
                    raise ValueError(
                        f"incompatible paired protocols: {root} is {self.protocol!r}, "
                        f"expected one of {allowed}")
        elif fixed_pairing:
            # A non-strict reader can still honour v3's shared prompt if its
            # manifest is beside the cache; strict training validates it fully.
            manifest = Path(root).parent / "train.json"
            if manifest.is_file():
                self.protocol = json.loads(manifest.read_text()).get("protocol")
        if self.sensor_aug_prob and (self.protocol != PROTOCOL_V3 or self.camera_names != WRIST_MASKED_CAMERAS):
            raise ValueError("online sensor augmentation requires wrist-masked camera-v3 pairs")
        if self.axis_probs is not None and (self.protocol != PROTOCOL_V3
                                            or self.camera_names != WRIST_MASKED_CAMERAS):
            raise ValueError("single-factor axis mode requires wrist-masked camera-v3 pairs")
        read = partial(read_header, cameras=self.camera_names, validate=validate)
        if self.fixed_pairing and len(paths) >= 64:
            # Overlap the many small reads on shared storage. map preserves
            # the sorted episode order, and the pool exits before workers fork.
            with ThreadPoolExecutor(max_workers=4) as pool:
                headers = list(pool.map(read, paths))
        else:
            headers = [read(path) for path in paths]
        self.install(paths, headers, int(seed))

    # -- index -------------------------------------------------------------
    def install(self, paths: list[Path], headers: list[EpisodeHeader], seed: int) -> None:
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        self.paths = paths
        self.headers = headers
        self.seed = seed
        self.entries: list[tuple[int, int]] = []
        for position, header in enumerate(headers):
            if header.frames < 1:
                raise ValueError(f"{header.path.name}: {header.frames} frames")
            self.entries.extend((position, frame) for frame in range(header.frames))
        # A stream, not a per-index seed: a loader that revisits the same order next epoch must
        # still get a different variant per access. Give every worker its own ``seed``.
        self.reseed(seed)

    def reseed(self, seed: int) -> None:
        """Reset the variant draw stream (called per DataLoader worker so workers diverge)."""
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        if self.protocol == PROTOCOL_V3:
            # Input and diagnostic loaders reseed their own streams. A variable
            # number of pixel draws must not perturb language or the other view.
            self.sensor_rngs = {side: np.random.default_rng([self.seed, stream])
                                for stream, side in enumerate(("clean", "perturbed"), start=1)}
            if self.axis_probs is not None:
                self.axis_rng = np.random.default_rng([self.seed, 3])
                self.text_rng = np.random.default_rng([self.seed, 4])
        # Only cameras were varied offline in v3. The legacy sampler also
        # reports its declared categories on startup.
        config = {"category_probs": {"camera": 1.0}} if self.protocol == PROTOCOL_V3 else None
        self.sampler = PairedPerturbationSampler(config, seed=self.seed)

    def __len__(self) -> int:
        return len(self.entries)

    def variant_index(self, position: int, count: int) -> int:
        """Fixed per-demonstration variant choice of the paired protocol.

        The index depends only on the demonstration's file name, never on the access order or
        the dataset seed: every training and evaluation access of one demonstration serves the
        same perturbed version, which is what the strict paired protocol requires.
        """
        digest = zlib.crc32(f"{self.paths[position].name}:variant".encode())
        return int(digest % count)

    def __getitem__(self, index: int) -> dict[str, Any]:
        position, frame = self.entries[index]
        episode: CachedEpisode = self.cache.get(self.paths[position])
        if self.fixed_pairing:
            variant = episode.variants[self.variant_index(position, len(episode.variants))]
        else:
            variant = episode.variants[int(self.rng.integers(0, len(episode.variants)))]
        perturbation = variant["perturbation"]
        category = str(perturbation["category"])
        severity = str(perturbation.get("severity", "unknown"))
        self.sampler.note_prepaired(category, severity)
        if self.axis_probs is not None:
            return self._axis_sample(episode, variant, position, frame, category, severity)
        prompt = self.paraphrase(episode.task, position)
        images = {}
        augmentation = {}
        if self.protocol == PROTOCOL_V3:
            augmentation["paraphrased"] = prompt != episode.task
        for side, enabled, streams in (("clean", self.cache.include_clean, episode.images),
                                      ("perturbed", self.cache.include_perturbed, variant["images"])):
            if not enabled:
                continue
            if self.sensor_aug_prob:
                image, op = augment_sensor(streams["agentview_image"].frame(frame),
                                           self.sensor_rngs[side], self.sensor_aug_prob)
                pixels = preprocess_frame(image, self.image_size).transpose(2, 0, 1)
                images[f"images_{side}"] = np.stack([pixels])
                augmentation[f"sensor_{side}"] = op
            else:
                images[f"images_{side}"] = cameras(streams, frame, self.image_size, self.camera_names)
        return {
            **images,
            **({"valid_steps": min(self.horizon, episode.length - frame)} if self.fixed_pairing else {}),
            "state": np.asarray(episode.proprio[frame], dtype=np.float32),
            "actions": np.asarray(
                self.space.action(action_chunk(episode.actions, frame, self.horizon)), dtype=np.float32
            ),
            "prompt": prompt if self.protocol == PROTOCOL_V3 else episode.task,
            "prompt_perturbed": prompt,
            "meta": {
                "suite": episode.suite,
                "task": episode.task,
                "episode": episode_index(episode.path),
                "frame": frame,
                "category": category,
                "severity": severity,
                **augmentation,
            },
        }

    def _axis_sample(self, episode: CachedEpisode, variant: Mapping[str, Any], position: int,
                     frame: int, category: str, severity: str) -> dict[str, Any]:
        """Single-factor 4-axis pair; decode the camera variant only on the camera axis."""
        axis = self.axis_sampler.sample(self.axis_rng)
        clean_image = episode.images["agentview_image"].frame(frame)
        camera_perturbed = (variant["images"]["agentview_image"].frame(frame)
                            if axis == "camera" else None)
        rewrites = None if self.paraphrases is None else self.paraphrases.get(episode.task)
        pair = build_single_factor_pair(
            axis,
            clean_image=clean_image,
            camera_perturbed_image=camera_perturbed,
            canonical_prompt=episode.task,
            rewrites=rewrites,
            pixel_rng=self.sensor_rngs["perturbed"],
            text_rng=self.text_rng,
            photometric_params=self.photometric_params,
        )
        clean_pixels = preprocess_frame(pair.clean_image, self.image_size).transpose(2, 0, 1)
        if axis == "language":
            # Both views use the same clean frame; share the preprocessed array.
            perturbed_pixels = clean_pixels
        else:
            perturbed_pixels = preprocess_frame(pair.perturbed_image, self.image_size).transpose(2, 0, 1)
        return {
            "images_clean": clean_pixels[None],
            "images_perturbed": perturbed_pixels[None],
            "valid_steps": min(self.horizon, episode.length - frame),
            "state": np.asarray(episode.proprio[frame], dtype=np.float32),
            "actions": np.asarray(
                self.space.action(action_chunk(episode.actions, frame, self.horizon)), dtype=np.float32
            ),
            "prompt": pair.prompt_clean,
            "prompt_perturbed": pair.prompt_perturbed,
            "meta": {
                "suite": episode.suite,
                "task": episode.task,
                "episode": episode_index(episode.path),
                "frame": frame,
                "category": category,
                "severity": severity,
                **pair.meta_fields(),
            },
        }

    # -- language ----------------------------------------------------------
    def paraphrase(self, task: str, position: int | None = None) -> str:
        """Draw once per access. Only v1/v2 keep a fixed per-demonstration rewrite."""
        options = None if self.paraphrases is None else self.paraphrases.get(task)
        if not options:
            return task
        if self.fixed_pairing and self.protocol != PROTOCOL_V3:
            return fixed_paraphrase(task, options, self.paths[position].name)
        if self.rng.random() >= self.paraphrase_prob:
            return task
        return str(options[int(self.rng.integers(0, len(options)))])

    # -- splits ------------------------------------------------------------
    def split_by_episode(self, holdout_frac: float, seed: int) -> tuple[PairedDataset, PairedDataset]:
        """``(train, val)`` over disjoint episodes: no validation frame is a training frame.

        Splitting by sample would leak, because neighbouring frames of one episode are nearly the
        same observation; the split is over episodes, and the two views get their own draw streams.
        """
        count = len(self.paths)
        if count < 2:
            raise ValueError(f"a {count}-episode cache cannot be split without sharing an episode")
        if not 0.0 < holdout_frac < 1.0:
            raise ValueError(f"holdout_frac must be in (0, 1), got {holdout_frac}")
        order = np.random.default_rng(seed).permutation(count)
        held = min(max(1, round(holdout_frac * count)), count - 1)
        train_seed, validation_seed = (int(value) for value in np.random.SeedSequence(seed).generate_state(2))
        return self.view(order[held:], train_seed), self.view(order[:held], validation_seed)

    def view(self, positions: np.ndarray, seed: int) -> PairedDataset:
        """A second view over the parent's cache: same resident episodes, new index and stream."""
        chosen = sorted(int(position) for position in positions)
        # Preserve all source settings and provenance. install() replaces the
        # index and both random streams without reopening any files.
        view = copy.copy(self)
        view.install([self.paths[i] for i in chosen], [self.headers[i] for i in chosen], seed)
        return view

    # -- reporting ---------------------------------------------------------
    def cache_summary(self) -> dict[str, Any]:
        """Static cache shape; realised draws are counted inside DataLoader workers."""
        summary = {
            "samples": len(self),
            "episodes": len(self.paths),
            "cache_variants": sorted({header.variants for header in self.headers}),
        }
        if self.axis_probs is not None:
            summary["axis_probs"] = self.axis_probs
            summary["photometric_params"] = self.photometric_params
        return summary

    def stats(self) -> dict[str, Any]:
        """The realised perturbation picture; every served sample is counted once."""
        statistics = self.sampler.stats(renderer=True)
        return {
            "samples": len(self),
            "episodes": len(self.paths),
            "cache_variants": sorted({header.variants for header in self.headers}),
            "perturb_drawn": statistics["drawn"],
            "perturb_effective_rate": statistics["effective_rate"],
            "perturb_by_category": statistics["by_category"],
            "perturb_seed": statistics["seed"],
        }


def collate(samples: Sequence[Mapping[str, Any]], *, stack=np.stack, pack_views: bool = False) -> dict[str, Any]:
    """Optionally stack clean then perturbed rows together before DataLoader pins the batch."""
    if not samples:
        raise ValueError("cannot collate an empty sample list")
    keys = ("images_clean", "images_perturbed")
    views = [key for key in keys if key in samples[0]]
    if any((key in sample) != (key in views) for sample in samples for key in keys):
        raise ValueError("cannot mix samples with different image views")
    if pack_views:
        if len(views) != 2:
            raise ValueError("packing requires both image views")
        # The old torch.cat and the worker's shared tensor both produce C order.
        # np.stack can preserve the transposed camera strides, changing BF16
        # convolution results when diagnostics or training run without workers.
        planes = [sample[key] for key in views for sample in samples]
        images = {"images_paired": np.asarray(planes, order="C") if stack is np.stack else stack(planes)}
    else:
        images = {key: stack([sample[key] for sample in samples]) for key in views}
    # Keep LeRobot's repeated last action for the 32-D FM loss. The paired
    # distances and diagnostics use only recorded timesteps. A full batch
    # needs no mask transfer and retains the original fast mean reduction.
    horizon = samples[0]["actions"].shape[0]
    lengths = [sample.get("valid_steps", horizon) for sample in samples]
    masks = {}
    if min(lengths) < horizon:
        steps = np.arange(horizon)[:, None]
        masks["action_mask"] = stack([steps < count for count in lengths])
    return {
        **images,
        **masks,
        "state": stack([sample["state"] for sample in samples]),
        "actions": stack([sample["actions"] for sample in samples]),
        "prompt": [str(sample["prompt"]) for sample in samples],
        "prompt_perturbed": [str(sample["prompt_perturbed"]) for sample in samples],
        "meta": [dict(sample["meta"]) for sample in samples],
    }
