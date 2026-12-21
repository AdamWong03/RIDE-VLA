"""Camera-only v3 protocol: LIBERO-plus transforms, manifest, objective and prefix reuse."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import h5py
import numpy as np
import pytest
import torch
from openpi.models.tokenizer import PaligemmaTokenizer
from PIL import Image
from scipy.spatial.transform import Rotation
from torch import nn

from aefd.arms import arm_spec
from aefd.data import paired_cache
from aefd.data.axes_v3 import AXES, DEFAULT_AXIS_PROBS, DEFAULT_PHOTOMETRIC_PARAMS
from aefd.data.cache import write_episode
from aefd.data.cameras import (
    C1_SCALE_RANGE,
    C2_HORIZON_POOL,
    C2_VERTICAL_POOL,
    C3_ROT_POOL,
    PLUS_CATEGORY_PROBS,
    compute_camera_v3,
    quat_to_matrix,
    redraw_camera_v3,
    sample_camera_v3,
)
from aefd.data.paired_protocol import (
    CAMERA_CLASSES,
    PROTOCOL_V3,
    V3_MIN_TARGET_PIXELS,
    check_camera_draws_v3,
    check_camera_instruction,
    check_plan_v3,
    check_splits,
    insufficient_targets,
    read_manifest,
)
from aefd.data.pairset import WRIST_MASKED_CAMERAS, PairedDataset
from aefd.data.sensor_v3 import SENSOR_OPS, augment_sensor
from aefd.model import CAMERA_SLOTS, PAD_SLOT, WRIST_SLOT, Inputs, color_jitter_images
from aefd.objective import (
    mutual_sd_v3_terms,
    paired_mse_rows_v3,
    paired_step_v3,
    sample_v3_flow,
    symmetric_sd_v3,
)
from tests.test_pairset import FRAMES, HORIZON, SIZE, SPACE, SUITE, TASK, make_episode

# --------------------------------------------------------------------------- helpers

def _ref_pose(pos, quat, *, horizon=0, vertical=0, scale=100, end_rot=0, end_vert=0):
    """Exact local LIBERO-plus/scipy reference transform."""
    pivot = np.array([0.0, 0.0, 0.8])
    pos = np.asarray(pos, dtype=float).copy()
    quat = np.asarray(quat, dtype=float).copy()

    def qmul(a, b):
        ra = Rotation.from_quat([a[1], a[2], a[3], a[0]])
        rb = Rotation.from_quat([b[1], b[2], b[3], b[0]])
        q = (ra * rb).as_quat()
        return np.array([q[3], q[0], q[1], q[2]])

    if vertical:
        rot = Rotation.from_rotvec(np.radians(-vertical) * np.array([0.0, 1.0, 0.0]))
        pos = rot.apply(pos - pivot) + pivot
        angle = np.radians(-vertical) / 2
        quat = qmul(np.array([np.cos(angle), 0.0, np.sin(angle), 0.0]), quat)
    if horizon:
        pos = Rotation.from_euler("z", horizon, degrees=True).apply(pos)
        angle = np.radians(horizon) / 2
        quat = qmul(np.array([np.cos(angle), 0.0, 0.0, np.sin(angle)]), quat)
    factor = scale / 100.0
    if factor != 1.0:
        pos = pivot + (pos - pivot) * factor
    if end_rot:
        angle = np.radians(end_rot) / 2
        quat = qmul(np.array([np.cos(angle), 0.0, 0.0, np.sin(angle)]), quat)
    if end_vert:
        angle = np.radians(-end_vert) / 2
        quat = qmul(np.array([np.cos(angle), 0.0, np.sin(angle), 0.0]), quat)
    return pos, quat / np.linalg.norm(quat)


NOMINAL_POS = np.array([1.5, 0.0, 0.9])
NOMINAL_QUAT = np.array([0.56, 0.43, 0.43, 0.56])


def _record_and_hdf5(tmp_path: Path):
    # The pinned seed, task 5 and demo 0 yield a C1 camera at scale 166.
    index, frames = 0, FRAMES
    episode = make_episode(cameras=WRIST_MASKED_CAMERAS, variants=(("camera", "C1", 20),))
    episode.seed = paired_cache.v3_plan_seed(42, 5, 0)
    params = {"horizon": 0, "vertical": 0, "scale": 166, "end_rot": 0, "end_vert": 0}
    plan = {
        "category": "camera", "severity": "C1", "applied": ["camera"],
        "seed": episode.seed, "seed_components": [42, 5, 0], "attempt": 0,
        "camera": {
            "class": "C1", "params": dict(params), "original": dict(params),
            "redraws": [], "redraw_count": 0,
        },
    }
    episode.perturbed_variants[0]["perturbation"] = plan
    root = tmp_path / "pairs_camera_v3"
    path = write_episode(root / "train" / "libero_goal", episode, index, quality=95)
    hdf5_dir = tmp_path / "hdf5" / "libero_goal_no_noops"
    hdf5_dir.mkdir(parents=True, exist_ok=True)
    hdf5 = hdf5_dir / "put_the_cream_cheese_in_the_bowl_demo.hdf5"
    xml = "<mujoco/>"
    with h5py.File(hdf5, "w") as handle:
        demo = handle.create_group("data/demo_0")
        demo.attrs["model_file"] = xml
        demo.parent.attrs["problem_info"] = json.dumps({"language_instruction": TASK})
        states = np.zeros((frames, 10))
        states[:, 0] = np.arange(frames) * 0.05
        states[:, 1] = np.arange(frames) * 0.1
        states[:, 8:10] = episode.proprio[:, -2:]
        after = states[np.minimum(np.arange(frames) + 1, frames - 1)]
        demo.create_dataset("actions", data=episode.actions.astype(np.float64))
        demo.create_dataset("states", data=states)
        demo.create_dataset("obs/joint_states", data=after[:, 1:8])
        demo.create_dataset("obs/gripper_states", data=after[:, 8:10])
    clean_pos = NOMINAL_POS
    clean_rot = quat_to_matrix(NOMINAL_QUAT)
    target_pos, target_quat = compute_camera_v3(
        NOMINAL_POS, NOMINAL_QUAT, horizon=plan["camera"]["params"]["horizon"],
        vertical=plan["camera"]["params"]["vertical"], scale=plan["camera"]["params"]["scale"],
        end_rot=plan["camera"]["params"]["end_rot"], end_vert=plan["camera"]["params"]["end_vert"])
    record = {
        "suite": SUITE, "task": TASK, "instruction": TASK,
        "episode_index": index, "demo": "demo_0", "demo_id": index, "task_index": 5,
        "seed": episode.seed, "hdf5": str(hdf5), "bddl": "bddl", "file": str(path.relative_to(root)),
        "frames": frames, "resolution": 32, "perturbation": plan,
        "camera_target": {"position": target_pos.tolist(), "quat": target_quat.tolist()},
        "camera_poses": {
            "clean": {"position": clean_pos.tolist(), "rotation": clean_rot.tolist()},
            "perturbed": {"position": target_pos.tolist(),
                          "rotation": quat_to_matrix(target_quat).tolist()},
        },
        "camera_effect_mae": 11.0,
        "target_pixels": {"clean": {"bowl": 4}, "perturbed": {"bowl": 5}},
        "fixture_poses": {}, "fixture_restored": [], "plan_attempt": 0,
        "proprio_source": "replayed_state",
        "model_xml_sha256": hashlib.sha256(xml.encode()).hexdigest(), "static_xml_sha256": "b" * 64,
    }
    return root, record, hdf5, episode


def _write_manifests(root: Path, record: dict, *, settings=None):
    paired_cache.write_json_atomic(root / "train.json", {
        "protocol": PROTOCOL_V3, "split": "train", "perturbation": "camera",
        "wrist_mask": True, "settings": settings or {}, "records": [record],
    })
    paired_cache.write_json_atomic(root / "build.json", {
        "protocol": PROTOCOL_V3, "source": "paired_camera_v3", "settings": settings or {},
        "totals": {},
    })


# --------------------------------------------------------------------------- camera math

def test_plus_camera_math_matches_local_libero_plus_scipy_reference():
    rng = np.random.default_rng(7)
    for _ in range(400):
        sampled = sample_camera_v3(rng)
        cls = sampled.pop("category")
        assert cls in CAMERA_CLASSES
        pos, quat = compute_camera_v3(NOMINAL_POS, NOMINAL_QUAT, **sampled)
        rpos, rquat = _ref_pose(NOMINAL_POS, NOMINAL_QUAT, **sampled)
        np.testing.assert_allclose(pos, rpos, rtol=0, atol=1e-12)
        np.testing.assert_allclose(quat_to_matrix(quat), quat_to_matrix(rquat), rtol=0, atol=1e-12)
    # explicit axis/sign checks: +90 horizon rotates +X to +Y and +Y stays left-composed
    pos, quat = compute_camera_v3(NOMINAL_POS, NOMINAL_QUAT, horizon=90)
    np.testing.assert_allclose(pos, [0.0, 1.5, 0.9], atol=1e-12)
    expected = Rotation.from_euler("z", 90, degrees=True) * Rotation.from_quat(
        [NOMINAL_QUAT[1], NOMINAL_QUAT[2], NOMINAL_QUAT[3], NOMINAL_QUAT[0]])
    eq = expected.as_quat()
    np.testing.assert_allclose(quat_to_matrix(quat),
                               quat_to_matrix([eq[3], eq[0], eq[1], eq[2]]), atol=1e-12)
    # C1 scale moves radially from the world pivot (0,0,0.8) and leaves orientation alone
    pos, quat = compute_camera_v3(NOMINAL_POS, NOMINAL_QUAT, scale=200)
    np.testing.assert_allclose(pos, [3.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(quat, NOMINAL_QUAT / np.linalg.norm(NOMINAL_QUAT), atol=1e-12)


def test_camera_pools_probabilities_and_first_seed_draw_are_stable():
    assert PLUS_CATEGORY_PROBS == {"C1": 0.196, "C2": 0.620, "C3": 0.184}
    assert C1_SCALE_RANGE == (115, 200)
    expected_horizons = [*range(1, 76), *range(285, 360)]
    assert expected_horizons == C2_HORIZON_POOL
    assert C2_VERTICAL_POOL == [0, 15]
    assert C3_ROT_POOL == [2, 4, 6, 8, 10, 350, 352, 354, 356, 358]
    rng = np.random.default_rng(0)
    c1 = [sample_camera_v3(rng, "C1") for _ in range(200)]
    c2 = [sample_camera_v3(rng, "C2") for _ in range(400)]
    c3 = [sample_camera_v3(rng, "C3") for _ in range(200)]
    assert {x["scale"] for x in c1} >= {C1_SCALE_RANGE[0], C1_SCALE_RANGE[1]}
    assert all(C1_SCALE_RANGE[0] <= x["scale"] <= C1_SCALE_RANGE[1] for x in c1)
    assert all(x["horizon"] in C2_HORIZON_POOL for x in c2)
    assert all(x["vertical"] in C2_VERTICAL_POOL for x in c2)
    assert all(x["end_rot"] in C3_ROT_POOL and x["end_vert"] in C3_ROT_POOL for x in c3)
    first = sample_camera_v3(np.random.default_rng(np.random.SeedSequence([42, 7, 3])))
    assert first == {"category": "C2", "horizon": 23, "vertical": 15, "scale": 100, "end_rot": 0, "end_vert": 0}
    # forced redraw keeps the class and never consumes the category draw
    redraw = sample_camera_v3(np.random.default_rng(5), category="C2")
    assert redraw == {"category": "C2", "horizon": 310, "vertical": 15, "scale": 100, "end_rot": 0, "end_vert": 0}


def test_absolute_camera_pose_setter_restores_both_arrays_and_forward():
    from aefd.data.render import LiberoSceneRenderer

    ren = object.__new__(LiberoSceneRenderer)
    calls = []
    ren.model = SimpleNamespace(
        cam_pos=np.array([[1.5, 0.0, 0.9]], dtype=np.float64),
        cam_quat=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64))
    ren.env = SimpleNamespace(sim=SimpleNamespace(forward=lambda: calls.append("forward")))
    ren.camera_ids = {"agentview": 0}
    ren.saved = []
    ren.applied = None
    target_pos = np.array([1.0, 0.2, 0.8])
    target_quat = np.array([0.5, 0.5, 0.5, 0.5])
    ren.apply_camera_pose(target_pos, target_quat)
    np.testing.assert_allclose(ren.model.cam_pos[0], target_pos)
    np.testing.assert_allclose(ren.model.cam_quat[0], target_quat)
    assert calls == ["forward"]
    with pytest.raises(RuntimeError, match="already applied"):
        ren.apply_camera_pose(target_pos, target_quat)
    ren.restore()
    np.testing.assert_allclose(ren.model.cam_pos[0], [1.5, 0.0, 0.9])
    np.testing.assert_allclose(ren.model.cam_quat[0], [1.0, 0.0, 0.0, 0.0])
    assert calls == ["forward", "forward"]
    assert ren.applied is None
    with pytest.raises(KeyError, match="camera"):
        ren.apply_camera_pose(target_pos, target_quat, camera="missing")


# --------------------------------------------------------------------------- protocol + loader

def test_v3_plan_and_audit_validation_accept_a_valid_record_and_reject_tampering(tmp_path):
    _, record, _, _ = _record_and_hdf5(tmp_path)
    check_plan_v3(record["perturbation"])
    check_splits([record], [], protocol=PROTOCOL_V3)
    with pytest.raises(ValueError, match="original task instruction"):
        check_camera_instruction(TASK, "put the cream cheese into the bowl")
    with pytest.raises(ValueError, match="development split"):
        check_splits([record], [record], protocol=PROTOCOL_V3)
    bad = copy.deepcopy(record)
    bad["instruction"] = "a rewrite"
    with pytest.raises(ValueError, match="original task instruction"):
        check_splits([bad], [], protocol=PROTOCOL_V3)
    bad = copy.deepcopy(record)
    bad["perturbation"]["camera"]["class"] = "C2"
    with pytest.raises(ValueError, match="invalid v3 camera class"):
        check_plan_v3(bad["perturbation"])
    bad = copy.deepcopy(record)
    bad["perturbation"]["camera"]["params"]["scale"] = 300
    with pytest.raises(ValueError, match="invalid C1 camera parameters"):
        check_plan_v3(bad["perturbation"])
    bad = copy.deepcopy(record)
    bad["perturbation"]["camera"]["redraw_count"] = 1
    with pytest.raises(ValueError, match="redraw count"):
        check_plan_v3(bad["perturbation"])
    bad = copy.deepcopy(record)
    bad["perturbation"]["seed_components"][0] = 41
    with pytest.raises(ValueError, match="seed components"):
        check_plan_v3(bad["perturbation"])
    bad = copy.deepcopy(record)
    bad["target_pixels"]["perturbed"] = {"bowl": 0}
    with pytest.raises(ValueError, match="visibility"):
        check_splits([bad], [], protocol=PROTOCOL_V3)
    bad = copy.deepcopy(record)
    bad["camera_poses"]["perturbed"] = bad["camera_poses"]["clean"]
    with pytest.raises(ValueError, match="identical camera"):
        check_splits([bad], [], protocol=PROTOCOL_V3)
    bad = copy.deepcopy(record)
    bad["camera_target"]["position"][0] += 0.01
    with pytest.raises(ValueError, match="differs from target"):
        check_splits([bad], [], protocol=PROTOCOL_V3)
    bad = copy.deepcopy(record)
    bad["perturbation"]["camera"]["params"]["scale"] = 165
    bad["perturbation"]["camera"]["original"]["scale"] = 165
    with pytest.raises(ValueError, match="declared transformation"):
        check_splits([bad], [], protocol=PROTOCOL_V3)
    with pytest.raises(ValueError, match="draw differs"):
        check_camera_draws_v3(bad["perturbation"])
    # A valid redraw lists the failed attempt and final parameters.
    redraw = copy.deepcopy(record)
    camera = redraw["perturbation"]["camera"]
    camera["params"] = redraw_camera_v3(42, 5, 0, "C1", 1)
    camera["redraws"] = [{"attempt": 0, "params": copy.deepcopy(camera["original"]),
                          "reason": "target_disappeared:bowl"}]
    camera["redraw_count"] = 1
    redraw["plan_attempt"] = redraw["perturbation"]["attempt"] = 1
    check_plan_v3(redraw["perturbation"])
    redraw["camera_target"]["position"] = compute_camera_v3(
        NOMINAL_POS, NOMINAL_QUAT, **camera["params"])[0].tolist()
    redraw["camera_poses"]["perturbed"] = {
        "position": redraw["camera_target"]["position"],
        "rotation": quat_to_matrix(record["camera_target"]["quat"]).tolist(),
    }
    check_splits([redraw], [], protocol=PROTOCOL_V3)
    redraw["seed"] = redraw["perturbation"]["seed"] = 1
    with pytest.raises(ValueError, match="draw differs"):
        check_splits([redraw], [], protocol=PROTOCOL_V3)


def test_v3_dataset_validates_full_train_without_dev_and_shares_original_prompt(tmp_path):
    root, record, hdf5, episode = _record_and_hdf5(tmp_path)
    _write_manifests(root, record)
    train = root / "train"
    data = PairedDataset(
        train, space=SPACE, horizon=HORIZON, image_size=SIZE, fixed_pairing=True,
        strict_training=True, camera_names=WRIST_MASKED_CAMERAS,
        paraphrases={TASK: ["place the cream cheese into the bowl"]})
    assert len(data) == FRAMES
    sample = data[0]
    assert sample["prompt"] == TASK
    assert sample["prompt_perturbed"] == TASK
    assert sample["meta"]["category"] == "camera"
    assert sample["meta"]["severity"] == "C1"
    assert data.manifest_identity == {
        "data_protocol": PROTOCOL_V3,
        "min_target_pixels": 1,
        "train_manifest_sha256": hashlib.sha256((root / "train.json").read_bytes()).hexdigest(),
        "build_manifest_sha256": hashlib.sha256((root / "build.json").read_bytes()).hexdigest(),
    }
    # A v2 development manifest beside a v3 training manifest is an explicit protocol error.
    paired_cache.write_json_atomic(root / "dev.json", {
        "protocol": "paired_fixed_v2", "split": "dev", "perturbation": "joint",
        "wrist_mask": True, "records": []})
    with pytest.raises(ValueError, match="incompatible paired protocols"):
        PairedDataset(train, space=SPACE, horizon=HORIZON, image_size=SIZE,
                      fixed_pairing=True, strict_training=True,
                      camera_names=WRIST_MASKED_CAMERAS)
    # A v3 manifest cannot be read as a development manifest.
    (root / "dev.json").unlink()
    with pytest.raises(ValueError, match="no dev split"):
        read_manifest(root / "train.json", "dev")
    # Cross-splitting v2 dev manifest as train is rejected by read_manifest.
    v2_dev = root / "v2dev.json"
    v2_dev.write_text(json.dumps({"protocol": "paired_fixed_v2", "split": "dev",
                                  "perturbation": "joint", "wrist_mask": True,
                                  "records": []}))
    with pytest.raises(ValueError, match="expected a wrist-masked paired train"):
        read_manifest(v2_dev, "train")


def test_v3_resamples_one_shared_prompt_and_independent_sensor_streams(tmp_path):
    root, record, _, _ = _record_and_hdf5(tmp_path)
    _write_manifests(root, record)
    options = ["place the cream cheese into the bowl", "move the cream cheese to the bowl"]

    def dataset(probability, sensor, bank):
        return PairedDataset(
            root / "train", space=SPACE, horizon=HORIZON, image_size=SIZE, fixed_pairing=True,
            strict_training=True, camera_names=WRIST_MASKED_CAMERAS, expected_protocol=PROTOCOL_V3,
            paraphrases=bank, paraphrase_prob=probability, sensor_aug_prob=sensor, seed=42)

    for bank in ({}, {TASK: []}, {TASK: [TASK]}, {TASK: ["put the red cheese in the bowl"]}):
        with pytest.raises(ValueError, match="shared rewrites|distinct verified|colour"):
            dataset(0.5, 0.3, bank)
    data = dataset(0.5, 0.3, {TASK: options})
    original = dataset(0.5, 0, {TASK: options})
    forced = dataset(1, 1, {TASK: options})
    prompts, sensors = set(), set()
    examples = [data[0] for _ in range(128)]
    data.reseed(42)
    for example in examples:
        replay, unchanged = data[0], original[0]
        assert example["prompt"] == example["prompt_perturbed"] == unchanged["prompt"] == replay["prompt"]
        assert example["meta"]["task"] == TASK
        assert example["meta"]["paraphrased"] == (example["prompt"] != TASK)
        assert example["meta"] == replay["meta"]
        prompts.add(example["prompt"])
        sensors.add(tuple(example["meta"][f"sensor_{side}"] != "none" for side in ("clean", "perturbed")))
        for side in ("clean", "perturbed"):
            key = f"images_{side}"
            np.testing.assert_array_equal(example[key], replay[key])
            if example["meta"][f"sensor_{side}"] == "none":
                np.testing.assert_array_equal(example[key], unchanged[key])
        np.testing.assert_array_equal(example["actions"], unchanged["actions"])
    assert prompts == {TASK, *options}
    assert sensors == {(False, False), (False, True), (True, False), (True, True)}
    example = forced[0]
    assert example["prompt"] == example["prompt_perturbed"] in options
    assert example["meta"]["sensor_clean"] in SENSOR_OPS
    assert example["meta"]["sensor_perturbed"] in SENSOR_OPS

    for name in ("build.json", "readback.json"):
        _write_manifests(root, record)
        (root / name).write_text(json.dumps({"protocol": PROTOCOL_V3, "train_manifest_sha256": "stale"}))
        with pytest.raises(ValueError, match="digest"):
            dataset(0.5, 0.3, {TASK: options})


def test_v3_single_factor_axes_dataset_isolation_and_replay(tmp_path):
    root, record, _, _ = _record_and_hdf5(tmp_path)
    _write_manifests(root, record)
    options = ["place the cream cheese into the bowl", "move the cream cheese to the bowl"]

    def make(**overrides):
        kwargs = {
            "space": SPACE, "horizon": HORIZON, "image_size": SIZE, "fixed_pairing": True,
            "strict_training": True, "camera_names": WRIST_MASKED_CAMERAS,
            "expected_protocol": PROTOCOL_V3, "paraphrases": {TASK: options},
            "paraphrase_prob": 0.0, "sensor_aug_prob": 0.0,
            "axis_probs": DEFAULT_AXIS_PROBS, "seed": 42,
        }
        kwargs.update(overrides)
        return PairedDataset(root / "train", **kwargs)

    data = make()
    assert data.axis_probs == DEFAULT_AXIS_PROBS
    assert data.photometric_params == DEFAULT_PHOTOMETRIC_PARAMS
    seen = set()
    language_seen = False
    for _ in range(160):
        sample = data[0]
        meta = sample["meta"]
        axis = meta["pair_axis"]
        seen.add(axis)
        assert sample["prompt"] == TASK
        assert sample["images_clean"].shape == (1, 3, SIZE, SIZE)
        assert sample["images_perturbed"].shape == (1, 3, SIZE, SIZE)
        assert meta["sensor_clean"] == "none"
        if axis == "language":
            language_seen = True
            assert sample["prompt_perturbed"] in options
            assert meta["paraphrased"] is True
            assert meta["sensor_perturbed"] == "none"
            np.testing.assert_array_equal(sample["images_clean"], sample["images_perturbed"])
        else:
            assert sample["prompt_perturbed"] == TASK
            assert meta["paraphrased"] is False
            if axis == "sensor":
                assert meta["sensor_perturbed"] in SENSOR_OPS
            else:
                assert meta["sensor_perturbed"] == "none"
        if axis == "camera":
            assert not np.array_equal(sample["images_clean"], sample["images_perturbed"])
    assert seen == set(AXES)
    assert language_seen

    data.reseed(7)
    first = data[0]
    data.reseed(7)
    replay = data[0]
    assert first["prompt"] == replay["prompt"]
    assert first["prompt_perturbed"] == replay["prompt_perturbed"]
    assert first["meta"] == replay["meta"]
    for key in ("images_clean", "images_perturbed", "state", "actions"):
        np.testing.assert_array_equal(first[key], replay[key])

    with pytest.raises(ValueError, match="sensor_aug_prob"):
        make(sensor_aug_prob=0.3)
    with pytest.raises(ValueError, match="fixed_pairing"):
        make(fixed_pairing=False, strict_training=False)
    with pytest.raises(ValueError, match="requires axis_probs"):
        make(axis_probs=None, photometric_params=DEFAULT_PHOTOMETRIC_PARAMS)


def test_v3_seven_sensor_ops_preserve_shape_and_cache():
    rng = np.random.default_rng(109)
    pixels = rng.integers(0, 256, size=(64, 72, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    assert augment_sensor(image, rng, 0) == (image, "none")
    seen = set()
    for _ in range(100):
        result, op = augment_sensor(image, rng, 1)
        assert result.mode == "RGB"
        assert result.size == image.size
        assert not np.array_equal(result, pixels)
        seen.add(op)
    assert len(seen) == 7
    assert seen == set(SENSOR_OPS)
    np.testing.assert_array_equal(image, pixels)


def test_v3_merge_and_readback_verify_actions_frames_poses_and_visibility(tmp_path):
    root, record, hdf5, episode = _record_and_hdf5(tmp_path)
    report = {
        "protocol": PROTOCOL_V3, "task": TASK, "suite": SUITE,
        "hdf5": str(hdf5), "bddl": "bddl", "demos": 1, "paired": 1,
        "episodes_kept": 1, "train_episodes": 1, "frames": FRAMES,
        "train_files": [Path(record["file"]).name], "train_records": [record],
        "camera_classes": {"C1": 1, "C2": 0, "C3": 0},
        "redraw_total": 0, "redrawn_demos": 0, "rejected": [], "retries": [],
        "settings": {"seed": 42, "resolution": 32, "quality": 0, "limit_demos": 0},
    }
    paired_cache.write_json_atomic(paired_cache._report_path(root, SUITE, TASK), report)
    build = paired_cache.merge_camera_v3(root, data_root=tmp_path)
    assert build["protocol"] == PROTOCOL_V3
    assert build["totals"]["demos"] == 1
    assert build["totals"]["frames"] == FRAMES
    assert build["totals"]["images"] == 2 * FRAMES
    assert build["totals"]["camera_classes"] == {"C1": 1, "C2": 0, "C3": 0}
    assert (root / "readback.json").is_file()
    readback = json.loads((root / "readback.json").read_text())
    assert readback["totals"]["actions_exact"] == 1
    assert readback["totals"]["xml_verified"] == 1
    assert readback["totals"]["pre_action_grippers_exact"] == FRAMES
    assert readback["totals"]["post_action_transitions_exact"] == FRAMES - 1
    assert readback["totals"]["action_chunks_exact"] == 2
    assert readback["totals"]["decoded_images"] == 2 * FRAMES
    assert readback["totals"]["camera_poses_verified"] == 1
    assert readback["totals"]["visibility_verified"] == 1
    assert readback["totals"]["frames"] == FRAMES
    assert build["train_manifest_sha256"] == hashlib.sha256((root / "train.json").read_bytes()).hexdigest()
    assert "readback" in json.loads((root / "build.json").read_text())
    data = PairedDataset(root / "train", space=SPACE, horizon=HORIZON, image_size=SIZE,
                         fixed_pairing=True, strict_training=True,
                         camera_names=WRIST_MASKED_CAMERAS)
    assert len(data) == FRAMES
    record["target_pixels"]["perturbed"]["bowl"] = 0
    _write_manifests(root, record)
    with pytest.raises(ValueError, match="visibility"):
        paired_cache.verify_camera_v3_cache(root, tmp_path)


def test_v3_readback_catches_duplicate_middle_frame(tmp_path):
    root, record, _, episode = _record_and_hdf5(tmp_path)
    _write_manifests(root, record)
    middle = FRAMES // 2
    images = episode.perturbed_variants[0]["images"]
    images["agentview_image"][middle] = episode.images["agentview_image"][middle]
    write_episode(root / "train" / "libero_goal", episode, 0, quality=95)
    with pytest.raises(ValueError, match=f"identical views at frame {middle}"):
        paired_cache.verify_camera_v3_cache(root, tmp_path)


def test_v3_partial_rebuild_keeps_global_task_and_suite_episode_numbers(tmp_path):
    # A single-suite retry must draw the same camera and write the same file as a full run.
    for suite, name in (("libero_goal", "put_the_plate"), ("libero_10", "STUDY_SCENE1_pick_up_the_book"),
                        ("libero_goal", "open_the_drawer")):
        directory = tmp_path / f"{suite}_no_noops"
        directory.mkdir(exist_ok=True)
        with h5py.File(directory / f"{name}_demo.hdf5", "w") as f:
            for demo in (10, 0, 2):
                f.create_group(f"data/demo_{demo}")
    full = paired_cache.v3_task_entries(tmp_path)
    goal = paired_cache.v3_task_entries(tmp_path, ["libero_goal"])
    assert goal == full[1:]
    assert [(row["task_index"], row["task"]) for row in goal] == [
        (1, "open the drawer"), (2, "put the plate"),
    ]
    indices = paired_cache.v3_suite_demo_indices(tmp_path, "libero_goal")
    assert indices["open_the_drawer_demo.hdf5", "demo_10"] == 2
    assert indices["put_the_plate_demo.hdf5", "demo_0"] == 3
    assert indices["put_the_plate_demo.hdf5", "demo_2"] == 4


def test_v3_minimum_area_protects_visible_targets_and_preserves_legacy_cache(tmp_path):
    # A one-pixel plate survived the original zero-area rule in the real cache.
    assert V3_MIN_TARGET_PIXELS == 10
    clean = {"plate": 973, "small": 4, "already_hidden": 0}
    assert insufficient_targets(clean, {"plate": 1, "small": 3}, 10) == ["plate", "small"]
    assert insufficient_targets(clean, {"plate": 10, "small": 4}, 10) == []
    root, record, _, _ = _record_and_hdf5(tmp_path)
    record["target_pixels"] = {"clean": {"plate": 973}, "perturbed": {"plate": 1}}
    _write_manifests(root, record)
    assert paired_cache.verify_camera_v3_cache(root, tmp_path)["records"] == 1
    _write_manifests(root, record, settings={"min_target_pixels": 10})
    with pytest.raises(ValueError, match="visibility.*plate"):
        paired_cache.verify_camera_v3_cache(root, tmp_path)
    with pytest.raises(ValueError, match="visibility.*plate"):
        PairedDataset(root / "train", space=SPACE, fixed_pairing=True, strict_training=True,
                      camera_names=WRIST_MASKED_CAMERAS, expected_protocol=PROTOCOL_V3)
    argv = ["--version", "v3", "--data-root", str(tmp_path), "--out", str(root)]
    assert paired_cache.parse_args(argv).min_target_pixels == 10
    assert paired_cache.parse_args([*argv, "--min-target-pixels", "1"]).min_target_pixels == 1
    with pytest.raises(SystemExit):
        paired_cache.parse_args([*argv, "--min-target-pixels", "0"])


def test_v3_verify_cli_is_read_only_and_rejects_stray_files(tmp_path, capsys):
    root, record, _, _ = _record_and_hdf5(tmp_path)
    _write_manifests(root, record)
    files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    argv = ["--version", "v3", "--verify", "--data-root", str(tmp_path), "--out", str(root)]
    assert paired_cache.main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["totals"]["decoded_images"] == 2 * FRAMES
    assert files == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    (root / "train" / "stray.npz").touch()
    with pytest.raises(ValueError, match="training files"):
        paired_cache.main(argv)
    with pytest.raises(SystemExit):
        paired_cache.parse_args([*argv, "--merge"])


@pytest.mark.parametrize(("corruption", "error"), [
    ("scene", "XML differs"),
    ("instruction", "source instruction"),
    ("cache_shift", "pre-action state"),
    ("obs_shift", "post-action joint_states"),
    ("action", "stored actions differ"),
])
def test_v3_readback_checks_source_and_time_alignment(tmp_path, corruption, error):
    root, record, hdf5, episode = _record_and_hdf5(tmp_path)
    _write_manifests(root, record)
    with h5py.File(hdf5, "r+") as handle:
        demo = handle["data/demo_0"]
        if corruption == "scene":
            demo.attrs["model_file"] = "<other/>"
        elif corruption == "instruction":
            demo.parent.attrs["problem_info"] = json.dumps({"language_instruction": "move the plate"})
        elif corruption == "cache_shift":
            episode.proprio[:, -2:] = demo["obs/gripper_states"][:]
            write_episode(root / "train" / "libero_goal", episode, 0, quality=95)
        elif corruption == "obs_shift":
            demo["obs/joint_states"][:] = demo["states"][:, 1:8]
        else:
            demo["actions"][1, 3] += 0.1
    with pytest.raises(ValueError, match=error):
        paired_cache.verify_camera_v3_cache(root, tmp_path)


# --------------------------------------------------------------------------- objective

class TextEncoder:
    def encode(self, text, *, add_bos=False):
        return ([1] if add_bos else []) + list(text.encode())


@pytest.fixture
def tokenizer(monkeypatch):
    tok = PaligemmaTokenizer.__new__(PaligemmaTokenizer)
    tok._max_len = 200
    tok._tokenizer = TextEncoder()
    monkeypatch.setattr("aefd.model.make_tokenizer", lambda _: tok)


def make_v3_inputs():
    stats = {
        "state": SimpleNamespace(q01=-np.ones(8), q99=np.ones(8)),
        "actions": SimpleNamespace(q01=-np.ones(7), q99=np.ones(7)),
    }
    return Inputs(stats, action_dim=32, max_token_len=200, discrete_state=False, wrist_mask=True)


def v3_batch(rows=2, frames=4):
    return {
        "images_clean": np.full((rows, 1, 3, 4, 4), 10, dtype=np.uint8),
        "images_perturbed": np.full((rows, 1, 3, 4, 4), 210, dtype=np.uint8),
        "state": np.zeros((rows, 8), dtype=np.float32),
        "actions": np.zeros((rows, frames, 7), dtype=np.float32),
        "prompt": ["move the block"] * rows,
        "prompt_perturbed": ["a different rewrite that must be ignored"] * rows,
    }


@pytest.mark.parametrize("pack_views", [False, True])
def test_v3_observation_jitters_every_view_independently(tokenizer, pack_views):
    rows = 8
    batch = v3_batch(rows)
    image = np.arange(3 * 4 * 4, dtype=np.uint8).reshape(1, 3, 4, 4) * 3 + 30
    for side in ("clean", "perturbed"):
        batch[f"images_{side}"][:] = image
    if pack_views:
        batch["images_paired"] = np.concatenate([batch.pop("images_clean"), batch.pop("images_perturbed")])
    inputs = make_v3_inputs()
    obs = inputs.paired_camera_observation(batch, device="cpu", generator=torch.Generator().manual_seed(27))
    pixels = obs.images[CAMERA_SLOTS[0]]
    source = torch.from_numpy(image).float().div(127.5).sub(1).repeat(2 * rows, 1, 1, 1)
    expected = color_jitter_images(source, generator=torch.Generator().manual_seed(27))
    torch.testing.assert_close(pixels, expected, atol=0, rtol=0)
    assert len(pixels.flatten(1).unique(dim=0)) == 2 * rows
    assert not obs.image_masks[WRIST_SLOT].any()
    assert not obs.images[WRIST_SLOT].any()
    for tensor in (obs.tokenized_prompt, obs.tokenized_prompt_mask):
        assert torch.equal(tensor[:rows], tensor[rows:])
    with pytest.raises(ValueError, match="color jitter"):
        color_jitter_images(source.unsqueeze(1))


def test_v3_axis_observation_dual_prompt_and_disabled_jitter(tokenizer):
    rows = 2
    batch = v3_batch(rows)
    batch["prompt_perturbed"] = ["lift the block"] * rows
    inputs = make_v3_inputs()
    obs = inputs.paired_camera_observation(
        batch, device="cpu", color_jitter=False, dual_prompt=True)
    pixels = obs.images[CAMERA_SLOTS[0]]
    # images_clean is [B,1,3,H,W]; observation images are [B,3,H,W] for each branch
    expected = torch.cat((
        torch.from_numpy(batch["images_clean"]).float().div(127.5).sub(1.0),
        torch.from_numpy(batch["images_perturbed"]).float().div(127.5).sub(1.0),
    ), dim=0)[:, 0]
    torch.testing.assert_close(pixels, expected, atol=0, rtol=0)
    assert pixels.shape == (2 * rows, 3, 4, 4)
    canonical = inputs.prompt(batch["prompt"], "cpu")
    paraphrased = inputs.prompt(batch["prompt_perturbed"], "cpu")
    assert torch.equal(obs.tokenized_prompt[:rows], canonical[0])
    assert torch.equal(obs.tokenized_prompt[rows:], paraphrased[0])
    assert torch.equal(obs.tokenized_prompt_mask[:rows], canonical[1])
    assert torch.equal(obs.tokenized_prompt_mask[rows:], paraphrased[1])
    # Default v3 behavior still repeats the canonical prompt for both branches.
    legacy = inputs.paired_camera_observation(batch, device="cpu", color_jitter=False)
    assert torch.equal(legacy.tokenized_prompt[:rows], legacy.tokenized_prompt[rows:])


def test_v3_paired_step_forwards_axis_observation_flags(tokenizer):
    rows = 2
    inputs = make_v3_inputs()
    raw = v3_batch(rows=rows, frames=4)
    raw["prompt_perturbed"] = ["lift the block"] * rows
    rng = np.random.default_rng(8)
    noise = torch.from_numpy(rng.standard_normal((2, rows, 4, 32), dtype=np.float32))
    time = torch.from_numpy(rng.uniform(0.1, 0.9, (2, rows)).astype(np.float32))
    seen = {}

    class CaptureNet:
        def __call__(self, observation, x_t, time):
            seen["observation"] = observation
            return x_t

    paired_step_v3(CaptureNet(), None, inputs, raw, "cpu", flow=(noise, time),
                   color_jitter=False, dual_prompt=True)
    observation = seen["observation"]
    canonical, canonical_mask = inputs.prompt(raw["prompt"], "cpu")
    paraphrased, paraphrased_mask = inputs.prompt(raw["prompt_perturbed"], "cpu")
    assert torch.equal(observation.tokenized_prompt[:rows], canonical)
    assert torch.equal(observation.tokenized_prompt[rows:], paraphrased)
    assert torch.equal(observation.tokenized_prompt_mask[:rows], canonical_mask)
    assert torch.equal(observation.tokenized_prompt_mask[rows:], paraphrased_mask)
    pixels = observation.images[CAMERA_SLOTS[0]]
    expected = torch.cat((
        torch.from_numpy(raw["images_clean"]).float().div(127.5).sub(1.0),
        torch.from_numpy(raw["images_perturbed"]).float().div(127.5).sub(1.0),
    ), dim=0)[:, 0]
    torch.testing.assert_close(pixels, expected, atol=0, rtol=0)


def test_v3_perturbed_fm_weight_zero_removes_perturbed_fm_gradient(tokenizer):
    rows = 2
    inputs = make_v3_inputs()
    raw = v3_batch(rows=rows, frames=4)
    rng = np.random.default_rng(5)
    noise = torch.from_numpy(rng.standard_normal((2, rows, 4, 32), dtype=np.float32))
    time = torch.from_numpy(rng.uniform(0.1, 0.9, (2, rows)).astype(np.float32))

    class BranchNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.clean_weight = nn.Parameter(torch.tensor(0.5))
            self.perturbed_weight = nn.Parameter(torch.tensor(0.5))

        def forward(self, observation, x_t, time):
            k, two = x_t.shape[:2]
            b = two // 2
            features = observation.images[CAMERA_SLOTS[0]].mean(dim=(1, 2, 3))
            out = x_t.clone()
            out[:, :b] = out[:, :b] + self.clean_weight * features[:b][None, :, None, None]
            out[:, b:] = out[:, b:] + self.perturbed_weight * features[b:][None, :, None, None]
            return out

    zero = BranchNet()
    terms = paired_step_v3(
        zero, None, inputs, raw, "cpu", paired_loss="mse", weight=0.1,
        flow=(noise, time), color_jitter=False, perturbed_fm_weight=0.0)
    terms.fm_row.mean().backward()
    assert zero.clean_weight.grad is not None
    assert zero.clean_weight.grad.abs().sum() > 0
    assert zero.perturbed_weight.grad is None or torch.count_nonzero(zero.perturbed_weight.grad) == 0

    full = BranchNet()
    terms = paired_step_v3(
        full, None, inputs, raw, "cpu", paired_loss="mse", weight=0.1,
        flow=(noise, time), color_jitter=False, perturbed_fm_weight=1.0)
    terms.fm_row.mean().backward()
    assert full.clean_weight.grad is not None
    assert full.clean_weight.grad.abs().sum() > 0
    assert full.perturbed_weight.grad is not None
    assert full.perturbed_weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="perturbed_fm_weight"):
        paired_step_v3(zero, None, inputs, raw, "cpu", perturbed_fm_weight=1.5)


def test_v3_mutual_sd_weight_shrinks_and_skips_inactive_samples():
    torch.manual_seed(0)
    # K=2, B=1, H=1, A=2.  Sample 0 is the doc example (alpha=0.2); sample 1 is inactive.
    c = torch.tensor([[[[1.0, 0.0]]], [[[4.0, 1.0]]]], requires_grad=True)
    p = torch.tensor([[[[0.0, 2.0]]], [[[4.0, 1.0]]]], requires_grad=True)
    u = torch.zeros_like(c)
    terms = mutual_sd_v3_terms(c, p, u, channels=2, shrink=0.5)
    assert terms.active_k.tolist() == [[True], [False]]
    assert terms.alpha_k[0, 0].item() == pytest.approx(0.2)
    assert terms.weight_row.item() == pytest.approx(0.35)  # 0.5 + 0.5*(0.2-0.5)
    assert terms.alpha_row.item() == pytest.approx(0.2)
    assert terms.active_samples.item() == 1.0
    assert terms.sd_row.item() == pytest.approx(0.5 * 2.0 *
                                                 (0.35 * 2.5 + 0.65 * 2.5))
    terms.sd_row.sum().backward()
    assert torch.count_nonzero(c.grad[1]) == 0
    assert torch.count_nonzero(p.grad[1]) == 0
    # Both inactive -> placeholder 0.5 and zero auxiliary / gradients.
    same = torch.ones(2, 1, 1, 2, requires_grad=True)
    dead = mutual_sd_v3_terms(same, same.clone(), torch.zeros_like(same))
    assert not dead.active_row.item()
    assert dead.weight_row.item() == pytest.approx(0.5)
    assert dead.alpha_row.item() == pytest.approx(0.5)
    assert torch.equal(dead.sd_row, torch.zeros(1))
    dead.sd_row.sum().backward()
    assert torch.count_nonzero(same.grad) == 0


def test_v3_weight_at_half_matches_d_gradients_and_swapping_complements():
    torch.manual_seed(1)
    c = torch.randn(2, 3, 4, 8, requires_grad=True)
    p = torch.randn(2, 3, 4, 8, requires_grad=True)
    u = (c.detach() + p.detach()) / 2
    terms = mutual_sd_v3_terms(c, p, u)
    assert torch.allclose(terms.weight_row, torch.full((3,), 0.5))
    grad = torch.autograd.grad(terms.sd_row.mean(), (c, p), retain_graph=True)
    mse = paired_mse_rows_v3(c, p).mean(dim=0).mean()
    torch.testing.assert_close(terms.sd_row.mean(), 2 * mse)
    grad_d = torch.autograd.grad(mse, (c, p))
    for left, right in zip(grad, grad_d, strict=True):
        torch.testing.assert_close(left, right)
    # Nothing outside the first seven channels / valid steps can enter the weight or gradient.
    changed = c.detach().clone()
    changed[..., 7:] = 100.0
    terms2 = mutual_sd_v3_terms(changed.requires_grad_(True), p.detach().clone().requires_grad_(True), u)
    torch.testing.assert_close(terms2.weight_row, terms.weight_row)
    torch.testing.assert_close(terms2.gap_row, terms.gap_row)
    grad_c2, = torch.autograd.grad(terms2.sd_row.mean(), changed)
    assert torch.count_nonzero(grad_c2[..., 7:]) == 0
    u = 0.1 * c + 0.9 * p
    tilted = mutual_sd_v3_terms(c, p, u)
    swapped = mutual_sd_v3_terms(p, c, u)
    assert not tilted.weight_row.requires_grad
    assert not tilted.alpha_k.requires_grad
    torch.testing.assert_close(tilted.weight_row, torch.full((3,), 0.7))
    torch.testing.assert_close(tilted.weight_row + swapped.weight_row, torch.ones(3))
    torch.testing.assert_close(tilted.sd_row, swapped.sd_row)
    student = nn.Linear(8, 8)
    a, b = student(c.detach()), student(p.detach())
    equal = mutual_sd_v3_terms(a, b, u.detach(), shrink=0)
    grads_e = torch.autograd.grad(equal.sd_row.mean(), tuple(student.parameters()), retain_graph=True)
    grads_d = torch.autograd.grad(paired_mse_rows_v3(a, b).mean(), tuple(student.parameters()))
    for left, right in zip(grads_e, grads_d, strict=True):
        torch.testing.assert_close(left, right)


def test_v3_d_and_e_skip_tiny_gaps_but_average_over_all_samples():
    c = torch.zeros(2, 2, 1, 7, requires_grad=True)
    p = torch.tensor([[1e-7, 1.0], [2.0, 3.0]])[:, :, None, None].expand_as(c).requires_grad_(True)
    mask = torch.tensor([[[True]], [[False]]])
    gap = paired_mse_rows_v3(c, p, mask=mask)
    d = symmetric_sd_v3(gap)
    e = mutual_sd_v3_terms(c, p, c, mask=mask, shrink=0)
    assert e.active_k.tolist() == [[False, False], [True, False]]
    torch.testing.assert_close(d, torch.tensor([2.0, 0.0]))
    torch.testing.assert_close(e.sd_row, d * 2)
    for actual, expected in zip(torch.autograd.grad(e.sd_row.sum(), (c, p)),
                                torch.autograd.grad(d.sum(), (c, p)), strict=True):
        torch.testing.assert_close(actual, expected)
        assert actual[0].count_nonzero() == 0
        assert actual[:, 1].count_nonzero() == 0


def test_v3_masked_steps_exclude_padding_from_projection_and_gradients():
    torch.manual_seed(2)
    c = torch.randn(2, 2, 4, 7, requires_grad=True)
    p = torch.randn(2, 2, 4, 7, requires_grad=True)
    u = torch.randn(2, 2, 4, 7)
    mask = torch.ones(2, 4, 1, dtype=torch.bool)
    mask[0, 2:] = False
    mask[1, 1:] = False
    terms = mutual_sd_v3_terms(c, p, u, mask=mask)
    # Junk in masked timesteps cannot change weights or gaps.
    c2, p2, u2 = c.detach().clone(), p.detach().clone(), u.clone()
    c2[:, :, 2:] = 1e6
    p2[:, :, 2:] = -1e6
    u2[:, :, 2:] = 0
    again = mutual_sd_v3_terms(c2, p2, u2, mask=mask)
    torch.testing.assert_close(again.weight_row, terms.weight_row)
    torch.testing.assert_close(again.gap_row, terms.gap_row)
    grad = torch.autograd.grad(terms.sd_row.mean(), (c, p))
    assert torch.count_nonzero(grad[0][:, 0, 2:]) == 0
    assert torch.count_nonzero(grad[0][:, 1, 1:]) == 0
    assert torch.count_nonzero(grad[1][:, 0, 2:]) == 0


def test_v3_flow_draws_match_two_independent_gaussians_and_shifted_beta_2_3():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(177)
        expected_noise = torch.randn(2, 13, 10, 32)
        expected_time = torch.distributions.Beta(2.0, 3.0).sample((2, 13))
        torch.manual_seed(177)
        noise, time = sample_v3_flow(13, (10, 32), None, "cpu")
    torch.testing.assert_close(noise, expected_noise, rtol=0, atol=0)
    torch.testing.assert_close(time, 0.001 + 0.999 * expected_time, rtol=0, atol=0)
    for invalid in ((2, 0), (-1, 3), (2, float("nan"))):
        with pytest.raises(ValueError, match="Beta"):
            sample_v3_flow(1, (1, 7), None, "cpu", time_beta=invalid)


def test_v3_flow_sampling_and_paired_step_shares_prefix_noise_and_prompt(tokenizer, monkeypatch):
    rows, frames = 2, 4
    inputs = make_v3_inputs()
    raw = v3_batch(rows=rows, frames=frames)
    calls = []

    class V3Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.5))

        def forward(self, observation, x_t, time):
            calls.append((x_t.shape, time.shape, observation))
            assert x_t.ndim == 4
            assert x_t.shape[1] == 2 * rows
            feature = observation.images[CAMERA_SLOTS[0]].mean(dim=(1, 2, 3))
            return x_t + self.weight * feature[None, :, None, None]

    model = V3Net()
    noise = torch.stack([
        torch.ones(rows, frames, 32),
        torch.full((rows, frames, 32), 2.0),
    ])
    time = torch.tensor([[0.25] * rows, [0.75] * rows])
    terms = paired_step_v3(model, None, inputs, raw, "cpu", paired_loss="msd",
                          weight=0.1, flow=(noise, time))
    assert len(calls) == 1
    x_shape, t_shape, observation = calls[0]
    assert x_shape == (2, 2 * rows, frames, 32)
    assert t_shape == (2, 2 * rows)
    assert terms.views == 2
    assert terms.samples == 2
    assert terms.fm_row.shape == (rows,)
    assert terms.sd_row.shape == (rows,)
    assert torch.isfinite(terms.clean_row).all()
    assert torch.isfinite(terms.gap_row).all()
    # Both views of each sample share the same flow coordinates; samples differ.
    # Re-run with a recorder that keeps x_t/time to check the shared coordinates.
    seen = {}

    class Recorder(V3Net):
        def forward(self, observation, x_t, time):
            seen["x"] = x_t
            seen["t"] = time
            return V3Net.forward(self, observation, x_t, time)

    rec = Recorder()
    paired_step_v3(rec, None, inputs, raw, "cpu", paired_loss="msd", weight=0.1,
                   flow=(noise, time))
    assert torch.equal(seen["x"][:, :rows], seen["x"][:, rows:])
    assert torch.equal(seen["t"][:, :rows], seen["t"][:, rows:])
    assert not torch.equal(seen["x"][0], seen["x"][1])
    # Shared original prompt even though prompt_perturbed differs; wrist is cleared.
    obs = inputs.paired_camera_observation(raw, device="cpu")
    assert torch.equal(obs.tokenized_prompt[:rows], obs.tokenized_prompt[rows:])
    assert obs.image_masks[WRIST_SLOT].tolist() == [False] * (2 * rows)
    assert torch.count_nonzero(obs.images[WRIST_SLOT]) == 0
    assert obs.image_masks[PAD_SLOT].tolist() == [False] * (2 * rows)
    # Independent per-row color jitter: even identical input rows get distinct outputs.
    torch.manual_seed(3)
    pixels = torch.zeros(2, 3, 4, 4)
    jittered = color_jitter_images(pixels)
    assert jittered.shape == pixels.shape
    assert torch.isfinite(jittered).all()
    assert not torch.equal(jittered[0], jittered[1])
    torch.manual_seed(3)
    assert torch.equal(color_jitter_images(pixels), jittered)
    # Both views receive augmentations (clean and perturbed), and both are still input pixels.
    assert not torch.allclose(obs.images[CAMERA_SLOTS[0]][:rows],
                              torch.full_like(obs.images[CAMERA_SLOTS[0]][:rows], 10 / 127.5 - 1.0))
    noise2, time2 = sample_v3_flow(rows, (frames, 32), model, "cpu")
    assert noise2.shape == (2, rows, frames, 32)
    assert time2.shape == (2, rows)
    assert bool(((time2 >= 0.001) & (time2 <= 1.0)).all())


def test_v3_paired_step_preserves_gradients_across_microbatch_sizes(tokenizer, monkeypatch):
    monkeypatch.setattr("aefd.model.color_jitter_images", lambda pixels, generator=None: pixels)
    inputs = make_v3_inputs()
    rows = 8
    raw = v3_batch(rows=rows, frames=4)
    raw["actions"] = np.random.default_rng(3).standard_normal((rows, 4, 7), dtype=np.float32)
    raw["images_clean"] = raw["images_clean"].copy()
    raw["images_perturbed"] = raw["images_perturbed"].copy()
    rng = np.random.default_rng(11)
    noise = torch.from_numpy(rng.standard_normal((2, rows, 4, 32), dtype=np.float32))
    time = torch.from_numpy(rng.uniform(0.1, 0.9, (2, rows)).astype(np.float32))

    class DeterministicNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.4))

        def forward(self, observation, x_t, time):
            feature = observation.images[CAMERA_SLOTS[0]].mean(dim=(1, 2, 3))
            return x_t + self.weight * feature[None, :, None, None]

    def run(micro):
        model = DeterministicNet()
        losses = []
        for start in range(0, rows, micro):
            part = slice(start, start + micro)
            batch = {
                key: (value[part] if isinstance(value, np.ndarray)
                      else value[start:start + micro] if isinstance(value, list) else value)
                for key, value in raw.items()
            }
            flow = (noise[:, part], time[:, part])
            terms = paired_step_v3(model, None, inputs, batch, "cpu", paired_loss="msd",
                                   weight=0.1, flow=flow)
            loss = terms.fm_row.mean() + 0.1 * terms.sd_row.mean()
            losses.append(loss.detach() * (micro / rows))
            (loss * (micro / rows)).backward()
        return torch.stack(losses).sum(), model.weight.grad

    expected = run(8)
    for micro in (2, 4):
        got = run(micro)
        torch.testing.assert_close(got[0], expected[0], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(got[1], expected[1], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_flow_samples_match_two_independent_openpi_passes(monkeypatch, checkpointing):
    """Exercise real attention, RoPE, adaRMS and projection layers in FP32 on CPU."""
    from openpi.models.model import Observation
    from openpi.models_pytorch import gemma_pytorch
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    from aefd.flow import flow_pass, flow_samples_pass, set_attention
    from aefd.model import model_config

    build_vlm = gemma_pytorch.PaliGemmaForConditionalGeneration

    def tiny_vlm(config):
        vision = config.vision_config
        vision.hidden_size = vision.projection_dim = config.text_config.hidden_size
        vision.num_hidden_layers = 1
        vision.num_attention_heads = 4
        vision.intermediate_size = 128
        return build_vlm(config=config)

    monkeypatch.setattr(gemma_pytorch, "PaliGemmaForConditionalGeneration", tiny_vlm)
    torch.manual_seed(341)
    config = model_config(action_horizon=3, dtype="float32", paligemma_variant="dummy",
                          action_expert_variant="dummy")
    model = PI0Pytorch(config).float().train()
    set_attention(model)
    model.gradient_checkpointing_enabled = checkpointing
    key = CAMERA_SLOTS[0]
    observation = Observation(
        images={key: torch.rand(2, 3, 224, 224) * 2 - 1},
        image_masks={key: torch.ones(2, dtype=torch.bool)}, state=torch.randn(2, 32),
        tokenized_prompt=torch.randint(0, 300, (2, 8)),
        tokenized_prompt_mask=torch.arange(8) < torch.tensor([6, 8])[:, None])
    x = torch.randn(2, 2, 3, 32, requires_grad=True)
    t = torch.rand(2, 2)
    tower = model.paligemma_with_expert.paligemma
    prefix_calls = []
    hook = tower.language_model.layers[0].self_attn.k_proj.register_forward_hook(
        lambda _m, _args, output: prefix_calls.append(tuple(output.shape)))
    together = flow_samples_pass(model, observation, x, t, image_keys=(key,))
    assert len(prefix_calls) == 1
    assert prefix_calls[0][0] == 2
    hook.remove()
    separate = torch.stack([flow_pass(model, observation, x[k], t[k], image_keys=(key,)) for k in range(2)])
    torch.testing.assert_close(together, separate, atol=1e-5, rtol=1e-4)
    upstream = torch.randn_like(together)
    params = (x, model.action_out_proj.weight, model.time_mlp_in.weight,
              tower.language_model.layers[0].self_attn.k_proj.weight,
              tower.vision_tower.vision_model.embeddings.patch_embedding.weight)
    grads = torch.autograd.grad(together, params, upstream)
    reference = torch.autograd.grad(separate, params, upstream)
    for grad, ref in zip(grads, reference, strict=True):
        assert torch.isfinite(grad).all()
        assert ref.norm() > 0
        torch.testing.assert_close(grad, ref, rtol=2e-4, atol=2e-5)
    with torch.no_grad():
        x[1] += 4
        t[1] = 1 - t[1]
        changed = flow_samples_pass(model, observation, x, t, image_keys=(key,))
    torch.testing.assert_close(changed[0], together[0], rtol=0, atol=0)
    assert not torch.equal(changed[1], together[1])


# --------------------------------------------------------------------------- diagnostics

def test_v3_diagnostics_reports_alpha_weight_direction_and_restores_rng(tokenizer):
    from aefd.diagnostics import run_paired_diagnostics_v3

    rows = 4

    class V3Inputs:
        norm_stats: ClassVar[dict] = {"actions": {"q01": -np.ones(7), "q99": np.ones(7)}}

        def actions(self, batch, device):
            return torch.zeros(len(batch["prompt"]), 4, 32, device=device)

        def paired_camera_observation(self, batch, *, device):
            return ("paired", tuple(batch["prompt"]))

    class V3Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.5))

        def sample_noise(self, shape, device):
            return torch.full(shape, 0.25, device=device)

        def forward(self, observation, x_t, time):
            if x_t.ndim == 4:
                k, two = x_t.shape[:2]
                b = two // 2
                vals = torch.cat((torch.ones(k, b, device=x_t.device),
                                  torch.full((k, b), 3.0, device=x_t.device)), dim=1)
                return x_t + self.weight * vals[:, :, None, None]
            b = x_t.shape[0] // 2
            vals = torch.cat((torch.ones(b, device=x_t.device),
                              torch.full((b,), 3.0, device=x_t.device)))
            return x_t + self.weight * vals[:, None, None]

    def batches():
        while True:
            yield {
                "prompt": ["move the block"] * rows,
                "prompt_perturbed": ["ignored"] * rows,
            }

    student = V3Student()
    torch.manual_seed(5)
    np.random.seed(5)
    before = (torch.get_rng_state().clone(), np.random.get_state())
    report = run_paired_diagnostics_v3(
        student=student, student_net=student, model=student, inputs=V3Inputs(),
        batches=batches(), device="cpu", world=1, accum=2,
        views=("clean", "perturbed"), paired_loss="msd", weight=0.1,
        samples=2, time_beta=(2.0, 3.0), shrink=0.5)
    assert set(report) == {"views", "sampled", "gradient", "flow_samples", "time_beta"}
    views = report["views"]
    assert views["rows"] == 2 * rows
    assert views["clean_mse7"] > 0
    assert views["perturbed_mse7"] > 0
    assert views["gap_mse7"] > 0
    assert views["active_rows"] == 2 * rows
    assert views["active_samples"] == 4 * rows
    assert sum(bucket["samples"] for bucket in views["time_bins"]) == 4 * rows
    assert sum(bucket["active"] for bucket in views["time_bins"]) == views["active_samples"]
    for bucket in views["time_bins"]:
        if bucket["active"]:
            assert 0.25 <= bucket["weight_mean"] <= 0.75
            assert 0 <= bucket["alpha_k_mean"] <= 1
        else:
            assert bucket["weight_mean"] is None
            assert bucket["alpha_k_mean"] is None
    assert 0.25 <= views["weight_mean"] <= 0.75
    assert 0.0 <= views["weight_p10"] <= views["weight_p50"] <= views["weight_p90"] <= 1.0
    assert views["both_active_rows"] == 2 * rows
    assert 0.0 <= views["direction_agree_rate"] <= 1.0
    assert "alpha_mean" in views
    assert "weight_mean" in views
    assert report["flow_samples"] == 2
    assert report["time_beta"] == [2.0, 3.0]
    assert report["sampled"]["clean_sampled_mse6"] > 0
    assert report["gradient"]["grad_norm_fm"] > 0
    assert report["gradient"]["grad_norm_sd_raw"] > 0
    assert report["gradient"]["grad_norm_sd_weighted"] == pytest.approx(
        0.1 * report["gradient"]["grad_norm_sd_raw"])
    assert report["gradient"]["cosine_defined"] is True
    assert torch.equal(torch.get_rng_state(), before[0])
    np.testing.assert_array_equal(np.random.get_state()[1], before[1][1])
    assert all(parameter.grad is None for parameter in student.parameters())


def test_v3_arms_declare_the_camera_contract():
    for name in ("paired_fm_v3", "paired_mse_v3", "paired_msd_v3"):
        spec = arm_spec(name)
        assert spec.is_v3
        assert spec.version == "v3"
        assert spec.wrist_mask
        assert spec.fixed_pairing
        assert spec.shared_prompt
        assert spec.color_aug
        assert not spec.online_aug
        assert not spec.uses_teacher
        assert spec.flow_samples == 2
        assert spec.time_beta == (2.0, 3.0)
        assert spec.views == ("clean", "perturbed")
        assert spec.needs_sd == (name != "paired_fm_v3")
    assert arm_spec("paired_fm_v3").paired_loss is None
    assert arm_spec("paired_mse_v3").paired_loss == "mse"
    assert arm_spec("paired_msd_v3").paired_loss == "msd"
    assert arm_spec("paired_msd_v3").consistency_shrink == 0.5
