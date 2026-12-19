"""Numpy-only tests for the paired-observation data path: no simulator, no torch.

The cache is synthetic and its frames are *constant colours per (camera, frame)*. A resize keeps a
constant image exactly constant, so one pixel names the frame a sample came from -- which is how the
same-frame invariant is tested directly, instead of by comparing embeddings.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from aefd.data.cache import write_episode
from aefd.data.pairset import CAMERAS, FRAME_SIDE, PairedDataset, collate, preprocess_frame
from aefd.data.space import DatasetSpace

STATS = {
    "franka": {
        "state": {"q01": [-0.88, -0.87, -0.94, -0.15, -0.20, -0.27, 0.0, -0.04],
                  "q99": [0.94, 0.91, 0.94, 0.20, 0.26, 0.37, 0.04, -0.039]},
        "action": {"q01": [-0.88, -0.88, -0.94, -0.15, -0.21, -0.27, 0.0],
                   "q99": [0.94, 0.91, 0.94, 0.20, 0.26, 0.37, 1.0]},
    }
}
SPACE = DatasetSpace.from_statistics(STATS)

SUITE = "libero_goal_no_noops_1.0.0_lerobot"
TASK = "put the cream cheese in the bowl"
SOURCE = "same_state_render"

SIDE = 32       # rendered frame side in the synthetic cache
SIZE = 8        # dataset image side here; the pipeline uses FRAME_SIDE = 224
FRAMES = 6
HORIZON = 3
PROPRIO = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.039, -0.039])
ACTION = np.array([0.1, -0.05, 0.0, 0.0, 0.0, 0.01, -1.0])

#: Constant colour offset per camera, so the camera order of a sample is checkable.
CAMERA_OFFSET = {"agentview_image": 0, "robot0_eye_in_hand_image": 60}

#: Category -> how much brighter the perturbed frames are. ``0`` is an identity variant.
DEFAULT_VARIANTS = (("camera", "mild", 0), ("lighting", "moderate", 40))
VARIANT_DELTA = {(category, severity): delta for category, severity, delta in DEFAULT_VARIANTS}


def frame_colour(frame: int, camera: str) -> np.ndarray:
    base = np.array([10 + 20 * frame, 120, 200 - 20 * frame], dtype=np.int16)
    return np.clip(base + CAMERA_OFFSET[camera], 0, 255).astype(np.uint8)


def frames_for(count: int, camera: str, delta: int = 0) -> np.ndarray:
    """``(count, SIDE, SIDE, 3)`` uint8, one constant colour per frame index."""
    out = np.empty((count, SIDE, SIDE, 3), dtype=np.uint8)
    for frame in range(count):
        out[frame] = np.clip(frame_colour(frame, camera).astype(np.int16) + delta, 0, 255)
    return out


@dataclass
class FakeEpisode:
    """Exactly the attribute names ``write_episode`` reads."""

    suite: str
    task: str
    source: str
    seed: int
    proprio: np.ndarray
    actions: np.ndarray
    images: dict
    perturbed_variants: list


def make_episode(
    *,
    frames: int = FRAMES,
    variants: tuple = DEFAULT_VARIANTS,
    cameras: tuple = CAMERAS,
) -> FakeEpisode:
    proprio = np.stack([PROPRIO + 0.1 * frame for frame in range(frames)])
    actions = np.stack([ACTION + 0.01 * frame for frame in range(frames)])
    return FakeEpisode(
        suite=SUITE,
        task=TASK,
        source=SOURCE,
        seed=0,
        proprio=proprio,
        actions=actions,
        images={camera: frames_for(frames, camera) for camera in cameras},
        perturbed_variants=[
            {
                "images": {camera: frames_for(frames, camera, delta) for camera in cameras},
                "perturbation": {"category": category, "severity": severity,
                                 "parameters": {"gain": 0.7}},
            }
            for category, severity, delta in variants
        ],
    )


def build_cache(root: Path, episodes: int = 4, **kwargs) -> dict[int, FakeEpisode]:
    stored = {}
    for index in range(episodes):
        episode = make_episode(**kwargs)
        write_episode(root, episode, index, quality=0)
        stored[index] = episode
    return stored


@pytest.fixture(scope="module")
def cache(tmp_path_factory) -> tuple[Path, dict[int, FakeEpisode]]:
    root = tmp_path_factory.mktemp("pair_cache")
    return root, build_cache(root)


@pytest.fixture
def dataset(cache) -> tuple[PairedDataset, dict[int, FakeEpisode]]:
    root, episodes = cache
    return PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0, image_size=SIZE), episodes


# ------------------------------------------------------------------ preprocessing
def test_preprocess_rotates_the_frame_180_degrees():
    frame = np.zeros((SIDE, SIDE, 3), dtype=np.uint8)
    frame[: SIDE // 2, : SIDE // 2] = 255
    out = preprocess_frame(frame, SIDE)
    assert out.shape == (SIDE, SIDE, 3)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out[SIDE - 1, SIDE - 1], [255, 255, 255])
    np.testing.assert_array_equal(out[0, 0], [0, 0, 0])


def test_preprocess_pads_a_non_square_frame_onto_a_black_square():
    frame = np.full((24, 40, 3), 100, dtype=np.uint8)
    out = preprocess_frame(frame, 16)
    assert out.shape == (16, 16, 3)
    # 40x24 at ratio 2.5 -> 16x9, centred, so rows 0-2 and 12-15 are pad.
    np.testing.assert_array_equal(out[8, 8], [100, 100, 100])
    np.testing.assert_array_equal(out[0, 8], [0, 0, 0])
    np.testing.assert_array_equal(out[15, 8], [0, 0, 0])


def test_default_dataset_image_size_is_the_policy_resolution(cache):
    root, _ = cache
    dataset = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0)
    sample = dataset[0]
    assert sample["images_clean"].shape == (len(CAMERAS), 3, FRAME_SIDE, FRAME_SIDE)
    assert sample["images_perturbed"].shape == (len(CAMERAS), 3, FRAME_SIDE, FRAME_SIDE)


# ----------------------------------------------------------------------- contract
def test_sample_matches_the_interfaces_contract(dataset):
    pairs, _ = dataset
    sample = pairs[0]
    assert set(sample) == {"images_clean", "images_perturbed", "state", "actions", "prompt",
                          "prompt_perturbed", "meta"}
    for key in ("images_clean", "images_perturbed"):
        assert sample[key].shape == (2, 3, SIZE, SIZE)
        assert sample[key].dtype == np.uint8
    assert sample["state"].shape == (8,)
    assert sample["state"].dtype == np.float32
    assert sample["actions"].shape == (HORIZON, 7)
    assert sample["actions"].dtype == np.float32
    assert sample["prompt"] == TASK
    assert sample["prompt_perturbed"] == TASK
    assert set(sample["meta"]) == {"suite", "task", "episode", "frame", "category", "severity"}
    assert sample["meta"]["suite"] == SUITE


def test_both_branches_are_frame_t_of_the_same_episode(dataset):
    pairs, episodes = dataset
    assert len(pairs) == len(episodes) * FRAMES
    centre = SIZE // 2
    for index in range(len(pairs)):
        sample = pairs[index]
        meta = sample["meta"]
        stored = episodes[meta["episode"]]
        assert 0 <= meta["frame"] < len(stored.proprio)
        delta = VARIANT_DELTA[(meta["category"], meta["severity"])]
        for plane, camera in enumerate(CAMERAS):
            clean = frame_colour(meta["frame"], camera)
            np.testing.assert_array_equal(sample["images_clean"][plane, :, centre, centre], clean)
            expected = np.clip(clean.astype(np.int16) + delta, 0, 255).astype(np.uint8)
            np.testing.assert_array_equal(sample["images_perturbed"][plane, :, centre, centre], expected)


def test_state_and_action_chunk_are_one_chunk_of_that_frame(dataset):
    pairs, episodes = dataset
    # Interior frame: exact unpadded slice.
    sample = pairs[1]
    meta = sample["meta"]
    stored = episodes[meta["episode"]]
    frame = meta["frame"]
    assert frame == 1
    np.testing.assert_allclose(sample["state"], stored.proprio[frame], rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        sample["actions"], SPACE.action(stored.actions[frame:frame + HORIZON]), rtol=0, atol=1e-6
    )

    # Terminal frames: retained instead of dropped, padding past episode end with the final action.
    for tail_frame in (FRAMES - 2, FRAMES - 1):
        tail_sample = pairs[tail_frame]
        tail_meta = tail_sample["meta"]
        assert tail_meta["frame"] == tail_frame
        tail_stored = episodes[tail_meta["episode"]]
        raw_indices = [min(FRAMES - 1, tail_frame + step) for step in range(HORIZON)]
        expected = SPACE.action(tail_stored.actions[raw_indices])
        np.testing.assert_allclose(tail_sample["state"], tail_stored.proprio[tail_frame], rtol=0, atol=1e-6)
        np.testing.assert_allclose(tail_sample["actions"], expected, rtol=0, atol=1e-6)


def test_an_identity_variant_makes_both_branches_byte_identical(tmp_path):
    root = tmp_path / "identity"
    build_cache(root, variants=(("camera", "mild", 0),))
    pairs = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0, image_size=SIZE)
    for index in range(len(pairs)):
        sample = pairs[index]
        np.testing.assert_array_equal(sample["images_perturbed"], sample["images_clean"])


# ------------------------------------------------------------------------ collate
def test_collate_stacks_the_section_6_batch(dataset):
    pairs, _ = dataset
    samples = [pairs[index] for index in range(4)]
    batch = collate(samples)
    assert batch["images_clean"].shape == (4, 2, 3, SIZE, SIZE)
    assert batch["images_perturbed"].shape == (4, 2, 3, SIZE, SIZE)
    assert batch["state"].shape == (4, 8)
    assert batch["actions"].shape == (4, HORIZON, 7)
    assert isinstance(batch["prompt"], list)
    assert len(batch["prompt"]) == 4
    assert isinstance(batch["meta"], list)
    assert len(batch["meta"]) == 4
    np.testing.assert_array_equal(batch["state"][2], samples[2]["state"])


# ------------------------------------------------------------------------- splits
def test_split_by_episode_never_shares_an_episode(dataset):
    pairs, _ = dataset
    train, validation = pairs.split_by_episode(0.5, seed=3)

    def served(view: PairedDataset) -> set[int]:
        return {view[index]["meta"]["episode"] for index in range(len(view))}

    train_episodes, validation_episodes = served(train), served(validation)
    assert train_episodes & validation_episodes == set()
    assert train_episodes | validation_episodes == set(range(len(pairs.paths)))
    assert len(train) + len(validation) == len(pairs)
    assert len(train)
    assert len(validation)


def test_split_by_episode_refuses_a_single_episode_cache(tmp_path):
    root = tmp_path / "single"
    build_cache(root, episodes=1)
    pairs = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0, image_size=SIZE)
    with pytest.raises(ValueError, match="cannot be split"):
        pairs.split_by_episode(0.5, seed=0)


# ------------------------------------------------------------------- paraphrases
PARAPHRASES = ["set the cream cheese down in the bowl", "place the cream cheese inside the bowl"]


def banked(root: Path, bank: dict[str, list[str]], *, prob: float = 0.0) -> PairedDataset:
    """A dataset over ``root`` drawing from ``bank``, with the gate pinned to ``prob``.

    The constructor validates the gate to ``[0, 1)``; the draws themselves read the stored value,
    so pinning it to 1.0 afterwards is how the bank's total coverage is exercised.
    """
    pairs = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0, image_size=SIZE,
                          paraphrases=bank, paraphrase_prob=0.0)
    pairs.paraphrase_prob = prob
    return pairs


def test_a_bank_at_unit_probability_always_serves_a_paraphrase_on_the_perturbed_key(cache):
    root, _ = cache
    pairs = banked(root, {TASK: PARAPHRASES}, prob=1.0)
    for index in range(len(pairs)):
        sample = pairs[index]
        assert sample["prompt"] == TASK  # the canonical instruction is never rewritten
        assert sample["prompt_perturbed"] in PARAPHRASES


def test_zero_probability_never_paraphrases(cache):
    root, _ = cache
    pairs = banked(root, {TASK: PARAPHRASES}, prob=0.0)
    assert all(pairs[index]["prompt_perturbed"] == TASK for index in range(len(pairs)))


def test_a_task_the_bank_does_not_cover_keeps_the_canonical_prompt(cache):
    root, _ = cache
    pairs = banked(root, {"a different task": PARAPHRASES}, prob=1.0)
    assert all(pairs[index]["prompt_perturbed"] == TASK for index in range(len(pairs)))


def test_paraphrase_probability_must_stay_a_valid_probability(cache):
    root, _ = cache
    for prob in (-0.1, 1.1):
        with pytest.raises(ValueError, match="paraphrase_prob"):
            PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0, image_size=SIZE, paraphrase_prob=prob)
    always = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0, image_size=SIZE,
                           paraphrases={TASK: PARAPHRASES}, paraphrase_prob=1.0)
    assert always[0]["prompt_perturbed"] in PARAPHRASES


def test_collate_carries_the_perturbed_prompt(cache):
    root, _ = cache
    pairs = banked(root, {TASK: PARAPHRASES}, prob=1.0)
    samples = [pairs[index] for index in range(4)]
    batch = collate(samples)
    assert batch["prompt"] == [TASK] * 4
    assert batch["prompt_perturbed"] == [sample["prompt_perturbed"] for sample in samples]
    assert all(prompt in PARAPHRASES for prompt in batch["prompt_perturbed"])


def test_split_by_episode_keeps_the_bank_working(cache):
    root, _ = cache
    train, validation = banked(root, {TASK: PARAPHRASES}, prob=1.0).split_by_episode(0.5, seed=3)
    for view in (train, validation):
        prompts = [view[index]["prompt_perturbed"] for index in range(len(view))]
        assert set(prompts) <= set(PARAPHRASES)


# ---------------------------------------------------------------------- accounting
def test_every_served_sample_is_counted_as_an_effective_perturbation(dataset):
    pairs, _ = dataset
    served = 12
    for index in range(served):
        pairs[index % len(pairs)]
    stats = pairs.stats()
    assert stats["perturb_drawn"] == served
    assert stats["perturb_effective_rate"] == 1.0
    assert stats["samples"] == len(pairs)
    assert sum(stats["perturb_by_category"].values()) == pytest.approx(1.0)


def test_a_frame_is_served_under_different_variants_across_epochs(tmp_path):
    root = tmp_path / "variants"
    build_cache(
        root,
        variants=(("camera", "mild", 0), ("lighting", "mild", 20),
                  ("background", "mild", 40), ("camera", "moderate", 60)),
    )
    pairs = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0, image_size=SIZE)
    first = [(pairs[index]["meta"]["category"], pairs[index]["meta"]["severity"]) for index in range(len(pairs))]
    second = [(pairs[index]["meta"]["category"], pairs[index]["meta"]["severity"]) for index in range(len(pairs))]
    assert sum(left != right for left, right in zip(first, second, strict=True)) > 0


# ---------------------------------------------------------------------- refusals
def test_a_cache_without_a_perturbed_branch_is_refused(tmp_path):
    root = tmp_path / "bare"
    build_cache(root, variants=())
    with pytest.raises(ValueError, match="perturbed variant"):
        PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0, image_size=SIZE)


def test_a_short_episode_pads_cleanly_and_nonpositive_horizon_is_refused(tmp_path):
    root = tmp_path / "short"
    episodes = build_cache(root, episodes=1, frames=HORIZON - 1)
    pairs = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0, image_size=SIZE)
    assert len(pairs) == HORIZON - 1
    expected = SPACE.action(episodes[0].actions[[min(HORIZON - 2, i) for i in range(HORIZON)]])
    np.testing.assert_allclose(pairs[0]["actions"], expected, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="horizon must be >= 1"):
        PairedDataset(root, space=SPACE, horizon=0, seed=0, image_size=SIZE)


def test_a_cache_missing_a_camera_is_refused(tmp_path):
    root = tmp_path / "single_camera"
    build_cache(root, cameras=(CAMERAS[0],))
    with pytest.raises(ValueError, match="robot0_eye_in_hand_image"):
        PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0, image_size=SIZE)


def test_reseed_diverges_variant_streams_and_max_bytes_is_forwarded(tmp_path):
    root = tmp_path / "reseed"
    build_cache(
        root,
        variants=(("camera", "mild", 0), ("lighting", "mild", 20),
                  ("background", "mild", 40), ("camera", "moderate", 60)),
    )
    a = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0, image_size=SIZE, max_bytes=2 * 2**20)
    b = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0, image_size=SIZE, max_bytes=2 * 2**20)
    assert a.cache.max_bytes == 2 * 2**20
    a.reseed(101)
    b.reseed(202)
    seq_a = [a[i % len(a)]["meta"]["category"] for i in range(40)]
    seq_b = [b[i % len(b)]["meta"]["category"] for i in range(40)]
    assert seq_a != seq_b


# ------------------------------------------------------------------ paired protocol
def test_parallel_header_reads_keep_the_serial_frame_index(tmp_path):
    for i in reversed(range(64)):
        write_episode(tmp_path, make_episode(frames=1 + i % FRAMES), i, quality=0)
    serial = PairedDataset(tmp_path, space=SPACE, horizon=HORIZON, seed=7)
    paired = PairedDataset(tmp_path, space=SPACE, horizon=HORIZON, seed=7, fixed_pairing=True)
    assert serial.paths == paired.paths
    assert serial.headers == paired.headers
    assert serial.entries == paired.entries


def test_fixed_pairing_keeps_one_variant_per_demonstration(tmp_path):
    root = tmp_path / "fixed"
    build_cache(root, episodes=2)
    fixed = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=7, image_size=SIZE,
                          fixed_pairing=True)
    # Access in a shuffled order twice: every access of one frame serves the same pixels.
    order = list(range(len(fixed)))[::-1] + list(range(len(fixed)))
    first_seen = {}
    for index in order:
        sample = fixed[index]
        key = (sample["meta"]["episode"], sample["meta"]["frame"])
        if key not in first_seen:
            first_seen[key] = (sample["meta"]["category"], sample["meta"]["severity"],
                               sample["images_perturbed"].copy())
        else:
            category, severity, pixels = first_seen[key]
            assert (sample["meta"]["category"], sample["meta"]["severity"]) == (category, severity)
            np.testing.assert_array_equal(sample["images_perturbed"], pixels)


def test_fixed_pairing_chooses_a_deterministic_paraphrase(tmp_path):
    root = tmp_path / "fixed_paraphrase"
    build_cache(root, episodes=2)
    bank = {TASK: ["rewrite one", "rewrite two", "rewrite three"]}
    fixed = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=3, image_size=SIZE,
                          paraphrases=bank, paraphrase_prob=0.0, fixed_pairing=True)
    again = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=3, image_size=SIZE,
                          paraphrases=bank, paraphrase_prob=0.0, fixed_pairing=True)
    assert all(fixed[i]["prompt_perturbed"] in bank[TASK] for i in range(len(fixed)))
    assert fixed[0]["prompt_perturbed"] == again[0]["prompt_perturbed"]
    assert fixed[0]["prompt_perturbed"] == fixed[0]["prompt_perturbed"]
    drawn = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=3, image_size=SIZE,
                          paraphrases=bank, paraphrase_prob=0.0)
    assert all(drawn[i]["prompt_perturbed"] == TASK for i in range(len(drawn)))


def test_wrist_masked_camera_selection_decodes_only_the_external_camera(tmp_path):
    from aefd.data.pairset import WRIST_MASKED_CAMERAS

    root = tmp_path / "wrist_masked"
    build_cache(root, episodes=1)
    pairs = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=0, image_size=SIZE,
                          camera_names=WRIST_MASKED_CAMERAS)
    sample = pairs[0]
    assert sample["images_clean"].shape == (1, 3, SIZE, SIZE)
    assert sample["images_perturbed"].shape == (1, 3, SIZE, SIZE)
    centre = SIZE // 2
    expected = frame_colour(sample["meta"]["frame"], "agentview_image")
    np.testing.assert_array_equal(sample["images_clean"][0, :, centre, centre], expected)


def test_split_view_carries_the_fixed_pairing_and_camera_settings(tmp_path):
    from aefd.data.pairset import WRIST_MASKED_CAMERAS

    root = tmp_path / "view"
    build_cache(root, episodes=4)
    pairs = PairedDataset(root, space=SPACE, horizon=HORIZON, seed=1, image_size=SIZE,
                          fixed_pairing=True, camera_names=WRIST_MASKED_CAMERAS)
    train, val = pairs.split_by_episode(0.5, seed=2)
    for view in (train, val):
        assert view.fixed_pairing
        assert view.camera_names == WRIST_MASKED_CAMERAS
        sample = view[0]
        assert sample["images_clean"].shape == (1, 3, SIZE, SIZE)
