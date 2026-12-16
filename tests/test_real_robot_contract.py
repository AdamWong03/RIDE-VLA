"""Contract tests for the real-robot AEFD training adapter (pure data/normalisation checks).

These tests do not instantiate or substitute for pi0.5; the real pi0.5 GPU check lives in
``aefd.real_robot_verify`` and requires actual Base weights + CUDA.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aefd.real_robot_contract import (
    MODEL_ACTION_DIM,
    REAL_ACTION_DIM,
    REAL_ROBOT_AUGMENT_SLOTS,
    REAL_STATE_DIM,
    RealRobotContractError,
    RealRobotPairedDataset,
    decode_real_robot_actions,
    normalize_real_robot_actions,
    normalize_real_robot_state,
    pad_real_robot_model_width,
    parse_real_robot_norm_stats,
    preprocess_real_frame,
    validate_formal_real_robot_dataset,
    validate_real_robot_dataset,
)
from real_robot.config import ValidatorConfig
from real_robot.converter import ConverterConfig, RealRobotDatasetConverter
from real_robot.tests.test_converter import INSTRUCTION, TASK_ID, make_episode


def _convert(tmp_path: Path, *, mode: str = "formal", formal: bool = True):
    root = tmp_path / "episodes"
    root.mkdir(parents=True)
    make_episode(root, "ep_train_01", formal=formal, base_ns=1_000_000_000)
    make_episode(root, "ep_val_01", formal=formal, base_ns=3_000_000_000, extra_post_decision_frame=True)
    out = tmp_path / "dataset"
    cfg = ConverterConfig(mode=mode, task_id=TASK_ID, instruction=INSTRUCTION, action_horizon=3,
                          sample_stride=1, val_ratio=0.5, val_episode_ids=["ep_val_01"])
    RealRobotDatasetConverter(cfg, validator_config=ValidatorConfig()).convert(root, out)
    return out


def test_formal_contract_and_dataset_shapes(tmp_path):
    out = _convert(tmp_path, mode="formal", formal=True)
    summary = validate_formal_real_robot_dataset(out)
    assert summary["formal"] is True and summary["test_only"] is False
    assert summary["action_horizon"] == 3 and summary["samples_train"] == 6
    assert REAL_ROBOT_AUGMENT_SLOTS == (True, False)
    assert (REAL_STATE_DIM, REAL_ACTION_DIM, MODEL_ACTION_DIM) == (7, 7, 32)
    ds = RealRobotPairedDataset(out, horizon=3, include_clean=True)
    sample = ds[0]
    assert sample["images_perturbed"].shape == (2, 3, 224, 224)
    assert sample["images_clean"].shape == (2, 3, 224, 224)
    assert sample["state"].shape == (7,) and sample["actions"].shape == (3, 7)
    assert sample["prompt"] == sample["prompt_perturbed"] == INSTRUCTION
    # shared wrist pixels are literally identical arrays in both views
    assert np.array_equal(sample["images_perturbed"][1], sample["images_clean"][1])
    # student scene is external_b, teacher scene is external_a (distinct fixture renders)
    assert not np.array_equal(sample["images_perturbed"][0], sample["images_clean"][0])
    assert not np.array_equal(sample["images_perturbed"][0], sample["images_perturbed"][1])
    summary_cached = ds.cache_summary()
    assert summary_cached["shared_wrist_augmented"] is False
    assert summary_cached["image_rotation_deg"] == 0
    assert summary_cached["dataset_kind"] == "real_robot"


def test_formal_training_rejects_test_only_marker_and_mock_or_dry_run_metadata(tmp_path):
    test_out = _convert(tmp_path / "t", mode="test_only", formal=False)
    with pytest.raises(RealRobotContractError, match="TEST_ONLY_DO_NOT_TRAIN"):
        validate_formal_real_robot_dataset(test_out)
    # test_only is accepted only through the explicit isolated verification path
    assert validate_real_robot_dataset(test_out, allow_test_only=True)["test_only"] is True

    formal = _convert(tmp_path / "f", mode="formal", formal=True)
    # injecting the test-only marker into a formal output must be refused
    (formal / "TEST_ONLY_DO_NOT_TRAIN").write_text("marker")
    with pytest.raises(RealRobotContractError, match="TEST_ONLY_DO_NOT_TRAIN"):
        validate_formal_real_robot_dataset(formal)
    (formal / "TEST_ONLY_DO_NOT_TRAIN").unlink()

    manifest = json.loads((formal / "manifest.json").read_text())
    manifest["episodes"][0]["dry_run"] = True
    (formal / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RealRobotContractError, match="dry-run"):
        validate_formal_real_robot_dataset(formal)

    manifest["episodes"][0]["dry_run"] = False
    manifest["episodes"][0]["reasons"] = ["formal_gate:mock_backend"]
    (formal / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RealRobotContractError, match="formal gate reasons"):
        validate_formal_real_robot_dataset(formal)


def test_dataset_rejects_wrong_camera_role_or_non_shared_wrist(tmp_path):
    out = _convert(tmp_path, mode="formal", formal=True)
    samples_path = out / "samples.jsonl"
    rows = [json.loads(line) for line in samples_path.read_text().splitlines() if line.strip()]
    rows[0]["views"]["student"][0]["camera"] = "external_a"
    samples_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(RealRobotContractError, match="external_b"):
        validate_formal_real_robot_dataset(out)


def test_preprocess_real_frame_has_no_rotation_and_expected_rgb_layout():
    # asymmetric corners to detect a LIBERO-style 180-degree flip
    arr = np.zeros((48, 64, 3), dtype=np.uint8)
    arr[:24, :32] = (255, 0, 0)
    arr[24:, 32:] = (0, 0, 255)
    image = Image.fromarray(arr, mode="RGB")
    out = preprocess_real_frame(image, size=56)
    assert out.shape == (3, 56, 56) and out.dtype == np.uint8
    # aspect-preserving 64x48 -> resize 56x42, centred with 7 black pad rows top and bottom
    assert out[0, 7, 0] == 255 and out[1, 7, 0] == 0  # RGB top-left stayed red (no rot180)
    assert out[2, 48, 55] == 255 and out[0, 48, 55] == 0  # RGB bottom-right stayed blue
    assert int(out[:, 0, 0].max()) == 0 and int(out[:, -1, 0].max()) == 0


def test_normalization_padding_and_7d_decode_roundtrip(tmp_path):
    out = _convert(tmp_path, mode="formal", formal=True)
    doc = json.loads((out / "norm_stats.json").read_text())
    blocks = parse_real_robot_norm_stats(doc)
    state = np.asarray([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 50.0], dtype=np.float64)
    actions = np.asarray([[11.0, 21.0, 31.0, 41.0, 51.0, 61.0, 51.0]], dtype=np.float64)
    norm_s = normalize_real_robot_state(state[None], blocks)
    norm_a = normalize_real_robot_actions(actions, blocks)
    # both 7-D outputs should be finite and match the OpenPI no-clip quantile formula
    assert norm_s.shape == (1, 7) and np.all(np.isfinite(norm_s))
    assert norm_a.shape == (1, 7) and np.all(np.isfinite(norm_a))
    padded = pad_real_robot_model_width(norm_a, 32)
    assert padded.shape == (1, 32) and np.all(padded[..., 7:] == 0)
    decoded = decode_real_robot_actions(padded, blocks)
    np.testing.assert_allclose(decoded, actions, rtol=1e-5, atol=1e-4)

    # npz converter targets agree on non-constant channels and zero padding after normalisation
    with np.load(out / "samples_train.npz") as data:
        assert data["openpi_actions_norm32"].shape[-1] == 32
        assert np.all(data["openpi_actions_norm32"][..., 7:] == 0)
        raw = np.asarray(data["actions_raw"], dtype=np.float64)
        expected = normalize_real_robot_actions(raw, blocks)
        # The synthetic fixture has constant channels (q01 == q99): OpenPI's formula maps them to
        # -1 and the inverse recovers the raw constant; converter's masked adapter leaves constants
        # unchanged, so only non-constant channels are comparable to openpi_actions_norm32.
        varying = blocks["actions"]["q01"] != blocks["actions"]["q99"]
        if varying.any():
            np.testing.assert_allclose(data["openpi_actions_norm32"][..., :7][..., varying], expected[..., varying], rtol=0, atol=2e-4)
        np.testing.assert_array_equal(expected[..., ~varying], -1.0)


def test_norm_stats_contract_rejects_wrong_width_or_mismatched_metadata(tmp_path):
    out = _convert(tmp_path, mode="formal", formal=True)
    doc = json.loads((out / "norm_stats.json").read_text())
    bad = json.loads(json.dumps(doc))
    bad["norm_stats"]["state"]["q01"] = bad["norm_stats"]["state"]["q01"][:6]
    with pytest.raises(RealRobotContractError, match="shape"):
        parse_real_robot_norm_stats(bad)
    bad = json.loads(json.dumps(doc))
    bad["metadata"]["real_action_dim"] = 8
    with pytest.raises(RealRobotContractError, match="real_action_dim"):
        parse_real_robot_norm_stats(bad)
    bad = json.loads(json.dumps(doc))
    bad["metadata"]["test_only"] = True
    with pytest.raises(RealRobotContractError, match="disagrees"):
        parse_real_robot_norm_stats(bad, expected_test_only=False)
