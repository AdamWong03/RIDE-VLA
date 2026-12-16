"""Unit tests for the independent real-robot dataset converter and OpenPI 32-D adapter.

All episodes are synthetic fixtures written under pytest's tmp_path only.  Formal-mode tests
exercise the gate logic with metadata that claims real-hardware settings; no fixture is ever
written into a repository dataset directory.  test_only outputs are verified to carry the
``TEST_ONLY_DO_NOT_TRAIN`` marker and cannot be mixed with formal outputs.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from real_robot import openpi_adapter as oa
from real_robot.config import ValidatorConfig
from real_robot.converter import (
    DATASET_SCHEMA,
    TEST_ONLY_MARKER,
    ConversionError,
    ConverterConfig,
    RealRobotDatasetConverter,
)

TASK_ID = "pick_place_red_block"
INSTRUCTION = "Pick up the red block and place it in the tray."
W, H = 64, 48
CAM_COLORS = {"external_a": (30, 30, 220), "external_b": (220, 60, 30), "wrist": (40, 190, 40)}


def _tls_meta(formal: bool = True) -> dict:
    return {
        "schema_version": "nosd-real-robot/1",
        "episode_id": "placeholder",
        "task_id": TASK_ID,
        "instruction": INSTRUCTION,
        "operator": "unit-test",
        "notes": "synthetic converter fixture (tmp only)",
        "status": "completed",
        "success": True,
        "manual_abort": False,
        "dry_run": False,
        "write_enabled": True,
        "created_mono_ns": 1,
        "created_wall_ns": 1,
        "state_target_hz": 10.0,
        "safety_profile": {
            "profile_id": "fixture-real-like",
            "verified": True,
            "joint_min_deg": [-180.0] * 6,
            "joint_max_deg": [180.0] * 6,
            "max_joint_step_deg": None,
            "allowed_error_codes": [0],
        },
        "config_snapshot": {
            "robot": {"backend": "pymycobot", "allow_hardware_writes": True, "backend_name": "pymycobot-readonly"},
            "safety": {"profile_id": "fixture-real-like", "verified": True},
        },
        "cameras": [
            {"name": c, "source": "v4l2" if formal else "synthetic", "width": W, "height": H, "fps": 20.0, "pixel_format": "YUYV"}
            for c in ("external_a", "external_b", "wrist")
        ],
    }


def _deep_update(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def _atomic_write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, str):
        path.write_text(obj, encoding="utf-8")
    else:
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def make_episode(
    root: Path,
    episode_id: str,
    *,
    n_actions: int = 6,
    joint_offset: float = 0.0,
    gripper: float = 50.0,
    formal: bool = True,
    meta_overrides: dict | None = None,
    complete: bool = True,
    cameras: list[str] | tuple[str, ...] = ("external_a", "external_b", "wrist"),
    action_mutator=None,
    state_mutator=None,
    extra_post_decision_frame: bool = False,
    frame_end_relative_ms: float | None = None,
    frame_start_relative_ms: float = -60.0,
    base_ns: int = 1_000_000_000,
    action_period_ns: int = 200_000_000,
    state_period_ns: int = 100_000_000,
    frame_period_ns: int = 50_000_000,
) -> Path:
    """Create one synthetic episode directory with three raw cameras and executed actions."""
    ep = root / episode_id
    ep.mkdir(parents=True, exist_ok=True)
    base_wall = 1_700_000_000_000_000_000
    joints = [10.0 + joint_offset + i * 10.0 for i in range(6)]
    act_times = [base_ns + k * action_period_ns for k in range(n_actions)]
    last_req = act_times[-1]
    end_rel_ns = int(frame_end_relative_ms * 1e6) if frame_end_relative_ms is not None else (n_actions * action_period_ns + 260_000_000)
    # States: 100 ms grid covering before first action and after last action.
    state_rows = []
    t = base_ns - 200_000_000
    state_end = last_req + 400_000_000
    seq = 0
    while t <= state_end:
        st = {
            "seq": seq,
            "t_mono_ns": int(t),
            "t_wall_ns": base_wall + int(t - base_ns),
            "joints_deg": list(joints),
            "gripper_value": float(gripper),
            "eef_pose_mm_deg": None,
            "error_code": 0,
            "status": "ok",
            "source": "hardware",
        }
        state_rows.append(st)
        seq += 1
        t += state_period_ns
    if state_mutator is not None:
        state_mutator(state_rows)
    _write_jsonl(ep / "robot_state.jsonl", state_rows)

    # Actions: request at grid, dispatch 5 ms later; requested label equals dispatched target.
    action_rows = []
    for k, tr in enumerate(act_times):
        target = {"joint_targets_deg": list(joints), "gripper_target": float(gripper)}
        rec = {
            "seq": k,
            "t_request_mono_ns": int(tr),
            "t_request_wall_ns": base_wall + int(tr - base_ns),
            "t_validate_mono_ns": int(tr + 1_000_000),
            "t_dispatch_mono_ns": int(tr + 5_000_000),
            "t_dispatch_wall_ns": base_wall + int(tr - base_ns) + 5_000_000,
            "requested": copy.deepcopy(target),
            "accepted": True,
            "dispatched": True,
            "dry_run": False,
            "violations": [],
            "dispatched_action": copy.deepcopy(target),
            "dispatch_trace": {"transport": "fixture", "partial_dispatch": False},
            "feedback_state": {
                "t_mono_ns": int(tr + 7_000_000),
                "t_wall_ns": base_wall + int(tr - base_ns) + 7_000_000,
                "joints_deg": list(joints),
                "gripper_value": float(gripper),
                "error_code": 0,
                "status": "ok",
            },
            "note": "",
        }
        action_rows.append(rec)
    if action_mutator is not None:
        action_mutator(action_rows)
    _write_jsonl(ep / "actions.jsonl", action_rows)

    events = [
        {"t_mono_ns": int(base_ns - 150_000_000), "t_wall_ns": base_wall - 150_000_000, "type": "recording_started"},
    ]
    if state_mutator is not None:
        pass
    # Camera frames: raw 20 fps grid + optional post-decision frame at request+3 ms.
    cam_offsets = {"external_a": 0, "external_b": 1_000_000, "wrist": -1_000_000}
    frame_end_abs = base_ns + end_rel_ns
    for cam_idx, cam in enumerate(cameras):
        cdir = ep / f"camera_{cam}"
        (cdir / "frames").mkdir(parents=True, exist_ok=True)
        times = []
        t = base_ns + int(frame_start_relative_ms * 1e6)
        while t <= frame_end_abs:
            times.append(int(t))
            t += frame_period_ns
        if extra_post_decision_frame:
            # strictly between request (base) and dispatch (base+5ms): must NOT be selected by sample 0
            times.append(int(base_ns + 3_000_000))
        times = sorted(set(times))
        rows = []
        color = CAM_COLORS.get(cam, (100, 100, 100))
        for fi, ft in enumerate(times):
            ts = int(ft + cam_offsets.get(cam, 0))
            img = np.full((H, W, 3), color, dtype=np.uint8)
            img[:, :, 0] = np.uint8((int(color[0]) + fi * 3) % 256)
            img[2:8, 2:8, :] = np.uint8((fi * 17) % 255)
            fn = f"frames/{fi:06d}_{ts}.png"
            ok = cv2.imwrite(str(ep / f"camera_{cam}" / fn), img)
            assert ok
            rows.append(
                {
                    "camera_name": cam,
                    "frame_index": fi,
                    "t_capture_mono_ns": ts,
                    "t_capture_wall_ns": base_wall + (ts - base_ns),
                    "t_write_mono_ns": ts + 2_000_000,
                    "t_write_wall_ns": base_wall + (ts - base_ns) + 2_000_000,
                    "t_receive_mono_ns": ts,
                    "t_receive_wall_ns": base_wall + (ts - base_ns),
                    "t_device_ns": None,
                    "t_driver_ns": None,
                    "timestamp_source": "user_space_receive",
                    "orientation_applied": "none",
                    "write_duration_ms": 1.0,
                    "filename": fn,
                    "width": W,
                    "height": H,
                    "channels": 3,
                    "pixel_format": "BGR",
                    "color_order": "BGR",
                    "dropped_since_prev": 0,
                    "queue_depth": 0,
                }
            )
        _write_jsonl(cdir / "frames.jsonl", rows)

    meta = _tls_meta(formal=formal)
    meta["episode_id"] = episode_id
    meta["created_mono_ns"] = int(base_ns - 150_000_000)
    meta["created_wall_ns"] = base_wall - 150_000_000
    meta["ended_mono_ns"] = int(last_req + 300_000_000)
    meta["ended_wall_ns"] = base_wall + int(last_req - base_ns) + 300_000_000
    if meta_overrides:
        _deep_update(meta, meta_overrides)
    _atomic_write(ep / "meta.json", meta)
    events.append({"t_mono_ns": int(last_req + 300_000_000), "t_wall_ns": base_wall + int(last_req - base_ns) + 300_000_000, "type": "recording_finalized"})
    _write_jsonl(ep / "events.jsonl", events)
    if complete:
        _atomic_write(
            ep / "COMPLETE",
            {
                "schema_version": "nosd-real-robot/1",
                "episode_id": episode_id,
                "status": meta["status"],
                "success": meta.get("success"),
                "manual_abort": bool(meta.get("manual_abort")),
            },
        )
    return ep


def _formal_cfg(**kw) -> ConverterConfig:
    base = dict(mode="formal", task_id=TASK_ID, instruction=INSTRUCTION, action_horizon=3, sample_stride=1, val_ratio=0.5)
    base.update(kw)
    return ConverterConfig(**base)


def _test_cfg(**kw) -> ConverterConfig:
    base = dict(mode="test_only", task_id=TASK_ID, instruction=INSTRUCTION, action_horizon=3, sample_stride=1, val_ratio=0.5)
    base.update(kw)
    return ConverterConfig(**base)


def test_formal_conversion_three_camera_views_chunks_causality_and_openpi(tmp_path):
    root = tmp_path / "episodes"
    (root).mkdir()
    make_episode(root, "ep_train_01", joint_offset=0.0, gripper=50.0, base_ns=1_000_000_000)
    make_episode(root, "ep_train_02", joint_offset=1.0, gripper=51.0, base_ns=2_000_000_000)
    make_episode(root, "ep_val_01", joint_offset=30.0, gripper=80.0, base_ns=3_000_000_000, extra_post_decision_frame=True)

    out = tmp_path / "dataset_formal"
    conv = RealRobotDatasetConverter(_formal_cfg(val_episode_ids=["ep_val_01"]), validator_config=ValidatorConfig())
    manifest = conv.convert(root, out)

    assert manifest["schema_version"] == DATASET_SCHEMA
    assert manifest["mode"] == "formal" and manifest["formal"] is True and manifest["test_only"] is False
    assert not (out / TEST_ONLY_MARKER).exists()
    assert manifest["isolation"]["formal_training_allowed"] is True
    assert manifest["task_id"] == TASK_ID and manifest["instruction"] == INSTRUCTION
    assert manifest["language_instruction"] == {"shared": True, "source": "config.instruction", "value": INSTRUCTION}
    assert manifest["camera_roles"]["nominal_scene"] == "external_a"
    assert manifest["camera_roles"]["perturbed_scene"] == "external_b"
    assert manifest["camera_roles"]["shared_wrist"] == "wrist"
    assert manifest["camera_roles"]["camera_order"] == ["external_a", "external_b", "wrist"]
    views = manifest["observation_views"]
    assert views["augfm"] == views["nosd_student"] == ["perturbed_scene", "shared_wrist"]
    assert views["nosd_teacher"] == ["nominal_scene", "shared_wrist"]
    assert views["same_view_teacher"] == "reuse_student_observation_verbatim"
    counts = manifest["counts"]
    assert counts["episodes_discovered"] == 3 and counts["episodes_accepted"] == 3 and counts["episodes_rejected"] == 0
    assert counts["train_episodes"] == 2 and counts["val_episodes"] == 1
    assert counts["samples_total"] == 18 and counts["samples_train"] == 12 and counts["samples_val"] == 6
    assert counts["rejected_samples_total"] == 0
    for f in ("samples.jsonl", "rejected_samples.jsonl", "splits.json", "norm_stats.json", "quality_report.json", "quality_report.md", "samples_train.npz", "samples_val.npz", "manifest.json"):
        assert (out / f).is_file(), f

    splits = json.loads((out / "splits.json").read_text())
    assert splits["train_episodes"] == ["ep_train_01", "ep_train_02"]
    assert splits["val_episodes"] == ["ep_val_01"]
    assert set(splits["train_episodes"]).isdisjoint(splits["val_episodes"])
    assert splits["leakage_check"] == "passed"
    assert "ep_train_01" not in splits["val_episodes"] and "ep_val_01" not in splits["train_episodes"]

    samples = [json.loads(x) for x in (out / "samples.jsonl").read_text().splitlines() if x.strip()]
    assert len(samples) == 18
    rejected = [json.loads(x) for x in (out / "rejected_samples.jsonl").read_text().splitlines() if x.strip()]
    assert rejected == []
    by_ep: dict[str, list[dict]] = {}
    for s in samples:
        by_ep.setdefault(s["episode_id"], []).append(s)
    assert set(by_ep) == {"ep_train_01", "ep_train_02", "ep_val_01"}
    # split integrity: all samples from an episode in one split
    for pid, rows in by_ep.items():
        assert {r["split"] for r in rows} == ({"val"} if pid == "ep_val_01" else {"train"})

    # causal selection: frames strictly after decision cutoff never used; post-decision frame not picked
    val_samples = sorted(by_ep["ep_val_01"], key=lambda s: s["action_index"])
    first = val_samples[0]
    cutoff = first["timestamps"]["t_decision_cutoff_mono_ns"]
    assert cutoff == first["timestamps"]["t_request_mono_ns"]
    assert first["timestamps"]["t_dispatch_mono_ns"] > cutoff
    expected_rel_ms = {"external_a": -10_000_000, "external_b": -9_000_000, "wrist": -11_000_000}
    for cam in ("external_a", "external_b", "wrist"):
        trel = first["timestamps"]["t_capture_mono_ns"][cam] - 3_000_000_000
        assert trel == expected_rel_ms[cam], (cam, trel)  # base-10ms grid, NOT the +3ms post-decision frame
        assert first["timestamps"]["t_capture_mono_ns"][cam] <= cutoff
    # no selected frame for any sample is the special post-decision frame
    assert all(tc != 3_000_000_003 for s in samples for tc in s["timestamps"]["t_capture_mono_ns"].values())
    for s in samples:
        c = s["timestamps"]["t_decision_cutoff_mono_ns"]
        assert c == min(s["timestamps"]["t_request_mono_ns"], s["timestamps"]["t_dispatch_mono_ns"])
        assert s["timestamps"]["t_state_mono_ns"] <= c
        for cam, tc in s["timestamps"]["t_capture_mono_ns"].items():
            assert tc <= c, (s["sample_id"], cam)
        assert s["timestamps"]["t_dispatch_mono_ns"] >= c
        assert s["skews_ms"]["image_action_decision"] >= 0.0
        assert s["skews_ms"]["image_action_execution"] >= 0.0

    # views: 2 slots only; student external_b+wrist; teacher external_a+same wrist object values
    for s in samples:
        assert s["instruction"] == INSTRUCTION and s["instruction_shared"] is True
        assert s["task_id"] == TASK_ID
        assert s["camera_order"] == ["external_a", "external_b", "wrist"]
        assert s["camera_valid_mask"] == {"list": [True, True, True], "by_camera": {"external_a": True, "external_b": True, "wrist": True}}
        v = s["views"]
        assert v["slots"] == ["scene", "wrist"] and v["same_view_teacher"] == "student"
        student = v["student"]
        teacher = v["teacher_nominal"]
        assert len(student) == 2 and len(teacher) == 2
        assert [x["slot"] for x in student] == ["scene", "wrist"]
        assert [x["slot"] for x in teacher] == ["scene", "wrist"]
        assert student[0]["camera"] == "external_b" and teacher[0]["camera"] == "external_a"
        assert student[1]["camera"] == teacher[1]["camera"] == "wrist"
        assert student[1] == teacher[1], "wrist observation must be identical across student and teacher views"
        assert student[0] != teacher[0]
        all_cams = {student[0]["camera"], student[1]["camera"]}
        assert len(all_cams) == 2 and "external_a" not in all_cams
        t_cams = {teacher[0]["camera"], teacher[1]["camera"]}
        assert len(t_cams) == 2 and "external_b" not in t_cams
        assert set(s["source_frames"].keys()) == {"external_a", "external_b", "wrist"}
        for entry in student + teacher:
            img_path = (out / entry["image_path"]).resolve()
            assert img_path.is_file(), entry
            assert entry["timestamp_source"] == "user_space_receive"
        # wrist entry in source_frames matches
        assert s["source_frames"]["wrist"] == student[1]
        assert s["source_frames"]["external_a"] == teacher[0]
        assert s["source_frames"]["external_b"] == student[0]

    # action chunks: raw requested labels, valid mask, repeated last action on padding
    first = val_samples[0]
    assert first["action_chunk"]["horizon"] == 3
    assert first["action_chunk"]["valid_mask"] == [True, True, True]
    assert first["action_chunk"]["pad_length"] == 0
    assert first["raw_expert_action"] == [40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 80.0]
    for s in samples:
        idx = s["action_index"]
        expected_valid = [idx + j < 6 for j in range(3)]
        assert s["action_chunk"]["valid_mask"] == expected_valid
        assert s["action_chunk"]["pad_length"] == expected_valid.count(False)
        if not all(expected_valid):
            # padded entries repeat the last real action label
            assert s["raw_expert_action"] == [10.0 + (30.0 if s["episode_id"] == "ep_val_01" else (1.0 if s["episode_id"] == "ep_train_02" else 0.0)) + i * 10.0 for i in range(6)] + [80.0 if s["episode_id"] == "ep_val_01" else (51.0 if s["episode_id"] == "ep_train_02" else 50.0)]
        # chunk indices: consecutive seq values, padded entries repeat last seq
        inds = s["action_chunk"]["indices"]
        for j, ok in enumerate(expected_valid):
            if ok:
                assert inds[j] == idx + j
            else:
                assert inds[j] == 5
        assert s["raw_expert_action"] == s["raw_dispatched_action"]
        assert s["action_equal_requested_dispatched"] is True

    # arrays and OpenPI 32-D adapter
    ns = json.loads((out / "norm_stats.json").read_text())
    assert ns["metadata"]["statistics_source"] == "train_split_only"
    assert ns["metadata"]["real_state_dim"] == 7 and ns["metadata"]["real_action_dim"] == 7
    assert ns["metadata"]["openpi_action_dim"] == 32
    assert ns["metadata"]["train_episode_ids"] == ["ep_train_01", "ep_train_02"]
    assert ns["metadata"]["val_episode_ids"] == ["ep_val_01"]
    st = ns["norm_stats"]["state"]
    act = ns["norm_stats"]["actions"]
    # train states joints 10..61 and gripper 50..51; val joints 40..91/gripper 80 must NOT leak into stats
    assert st["q01"][0] == pytest.approx(10.0) and st["q99"][0] == pytest.approx(11.0)
    assert st["q99"][6] == pytest.approx(51.0)
    assert act["q01"][0] == pytest.approx(10.0) and act["q99"][0] == pytest.approx(11.0)
    assert act["q99"][6] == pytest.approx(51.0)

    tr = np.load(out / "samples_train.npz", allow_pickle=False)
    va = np.load(out / "samples_val.npz", allow_pickle=False)
    assert tr["state_raw"].shape == (12, 7)
    assert tr["actions_raw"].shape == (12, 3, 7)
    assert tr["action_valid_mask"].shape == (12, 3) and tr["action_valid_mask"].dtype == bool
    assert int((~tr["action_valid_mask"]).sum()) == 6  # per episode last two chunks padded: 1 + 2; two train episodes
    assert va["state_raw"].shape == (6, 7) and va["actions_raw"].shape == (6, 3, 7)
    assert int((~va["action_valid_mask"]).sum()) == 3  # one val episode: 1 + 2 padded entries
    assert np.all(tr["camera_valid_mask"]) and tr["camera_valid_mask"].shape == (12, 3)
    assert list(tr["camera_order"]) == ["external_a", "external_b", "wrist"]
    assert tr["openpi_state_norm32"].shape == (12, 32)
    assert tr["openpi_actions_norm32"].shape == (12, 3, 32)
    assert tr["openpi_action_channel_mask"].shape == (32,)
    assert tr["openpi_action_channel_mask"].tolist() == [True] * 7 + [False] * 25
    assert np.all(tr["openpi_state_norm32"][:, 7:] == 0.0)
    assert np.all(tr["openpi_actions_norm32"][:, :, 7:] == 0.0)
    # train-only stats and normalized values reproduce adapter
    for i in range(12):
        raw_state = tr["state_raw"][i].astype(np.float64)
        expect_state = oa.to_openpi_state(raw_state, ns)
        assert np.allclose(tr["openpi_state_norm32"][i], expect_state, atol=1e-6)
        expect_act = oa.to_openpi_actions(tr["actions_raw"][i].astype(np.float64), ns)
        assert np.allclose(tr["openpi_actions_norm32"][i], expect_act, atol=1e-6)
        assert np.all(np.abs(tr["openpi_state_norm32"][i, :7]) <= 1.0 + 1e-6)
    # val uses train stats (values outside train range can exceed +-1 because no clipping)
    assert np.any(va["openpi_state_norm32"][:, 0] > 1.0)
    # roundtrip adapter (real dims only); padded channels are zero and ignored
    rec = oa.from_openpi_actions(tr["openpi_actions_norm32"][0].astype(np.float64), ns)
    assert np.allclose(rec, tr["actions_raw"][0].astype(np.float64), atol=1e-3)
    assert np.all(oa.openpi_action_channel_mask() == tr["openpi_action_channel_mask"])
    manifest_adapter = manifest["openpi_adapter"]
    assert manifest_adapter["real_state_dim"] == 7 and manifest_adapter["real_action_dim"] == 7 and manifest_adapter["openpi_action_dim"] == 32
    assert manifest_adapter["action_channel_mask"] == [True] * 7 + [False] * 25
    assert len(manifest_adapter["norm_stats_digest"]) == 16

    q = json.loads((out / "quality_report.json").read_text())
    assert q["counts"]["valid_samples_total"] == 18 and q["counts"]["valid_sample_ratio"] == 1.0
    assert q["skew_summary_ms"]["camera_triplet_skew_ms"]["count"] == 18
    assert q["skew_summary_ms"]["image_state_skew_ms"]["count"] == 18
    assert q["skew_summary_ms"]["image_action_decision_skew_ms"]["max"] <= 250.0
    assert q["skew_summary_ms"]["image_state_skew_ms"]["max"] <= 11.0 + 1e-6
    assert q["camera_drop_quality"]["wrist"]["dropped_total_accepted_episodes"] == 0
    assert "Real-robot dataset quality report" in (out / "quality_report.md").read_text()


def test_validation_report_accepts_fixture_episode(tmp_path):
    # sanity check of fixture itself (not converter) using validator directly
    from real_robot.validator import DatasetValidator

    root = tmp_path / "eps"
    ep = make_episode(root, "ep_ok")
    rep = DatasetValidator(ValidatorConfig()).validate_episode(ep)
    assert rep.errors == [], [e.to_dict() for e in rep.errors]
    assert rep.valid_demonstration is True


@pytest.mark.parametrize(
    "name,builder_kwargs,meta_overrides,action_mutator,expected_reason",
    [
        ("missing_complete", {"complete": False}, None, None, "missing_complete_marker"),
        ("dry_run", {}, {"dry_run": True}, None, "dry_run_episode"),
        ("success_false", {}, {"success": False}, None, "success_not_marked_true"),
        ("aborted", {}, {"status": "aborted", "success": None, "manual_abort": True}, None, "episode_not_completed:aborted"),
        ("synthetic_camera", {"formal": False}, {}, None, "synthetic_camera_in_meta"),
        (
            "mock_backend_and_unverified_safety",
            {},
            {
                "config_snapshot": {
                    "robot": {"backend": "mock", "allow_hardware_writes": False},
                    "safety": {"profile_id": "mock-test-only", "verified": False},
                }
            },
            None,
            "mock_backend_in_config_snapshot",
        ),
        ("write_disabled", {}, {"write_enabled": False}, None, "write_not_enabled"),
        ("mock_state_source", {}, {}, None, "mock_state_source"),
        (
            "unexecuted_action",
            {},
            {},
            lambda rows: rows[2].update({"dispatched": False, "dispatched_action": None}),
            "unexecuted_or_unaccepted_actions",
        ),
        (
            "clock_sync_poor",
            {},
            {
                "distributed": {
                    "timesync_calibration": {
                        "offset_ns": 0.0,
                        "rtt_min_ns": 1_000_000.0,
                        "rtt_median_ns": 100_000_000.0,
                        "rtt_p95_ns": 120_000_000.0,
                        "drift_ppm": 0.0,
                        "residual_rms_ns": 1_000_000.0,
                        "samples_used": 8,
                        "samples_total": 8,
                        "method": "test",
                    }
                }
            },
            None,
            "clock_sync_quality_exceeds",
        ),
    ],
)
def test_formal_mode_rejects_mock_dryrun_unexecuted_aborted_and_quality_failures(
    tmp_path, name, builder_kwargs, meta_overrides, action_mutator, expected_reason
):
    root = tmp_path / f"eps_{name}"
    root.mkdir()
    state_mutator = (lambda rows: [r.update({"source": "mock"}) for r in rows]) if name == "mock_state_source" else None
    make_episode(root, f"ep_{name}", meta_overrides=meta_overrides, action_mutator=action_mutator, state_mutator=state_mutator, **builder_kwargs)
    out = tmp_path / f"out_{name}"
    conv = RealRobotDatasetConverter(_formal_cfg(), validator_config=ValidatorConfig())
    with pytest.raises(ConversionError) as ei:
        conv.convert(root, out)
    assert expected_reason in str(ei.value)
    assert not (out / "manifest.json").exists()


def test_formal_rejects_missing_camera_and_quality_ratio_below_threshold(tmp_path):
    root1 = tmp_path / "eps_missing"
    root1.mkdir()
    make_episode(root1, "ep_missing", cameras=("external_a", "external_b"))
    conv = RealRobotDatasetConverter(_formal_cfg(), validator_config=ValidatorConfig())
    with pytest.raises(ConversionError) as ei:
        conv.convert(root1, tmp_path / "out_missing")
    assert "missing_camera_wrist" in str(ei.value)

    # frames stop early -> late samples lack fresh causal observations -> valid ratio below 0.8
    root2 = tmp_path / "eps_quality"
    root2.mkdir()
    make_episode(root2, "ep_quality", frame_end_relative_ms=300.0)  # early frames: valid 3/6 samples, ratio 0.5 < 0.8
    # Verify fixture really produces rejected samples by running test_only first
    out_t = tmp_path / "out_quality_t"
    RealRobotDatasetConverter(_test_cfg(min_valid_sample_ratio=0.8), validator_config=ValidatorConfig()).convert(root2, out_t)
    mtest = json.loads((out_t / "manifest.json").read_text())
    assert mtest["test_only"] is True and (out_t / TEST_ONLY_MARKER).is_file()
    rej = [json.loads(x) for x in (out_t / "rejected_samples.jsonl").read_text().splitlines() if x.strip()]
    assert len(rej) >= 1 and any("too_old" in r for r in rej for r in r["reasons"])
    with pytest.raises(ConversionError) as ei2:
        conv.convert(root2, tmp_path / "out_quality_f")
    assert "valid_sample_ratio_below_threshold" in str(ei2.value)


def test_test_only_output_isolation_and_mock_data_never_formal(tmp_path):
    root = tmp_path / "eps_mock"
    root.mkdir()
    # synthetic/mock/dry-run-like episode that only test_only mode will accept
    make_episode(
        root,
        "ep_mock",
        formal=False,
        meta_overrides={
            "dry_run": True,
            "write_enabled": False,
            "config_snapshot": {
                "robot": {"backend": "mock", "allow_hardware_writes": False},
                "safety": {"profile_id": "mock-test-only", "verified": False},
            },
        },
    )
    out_t = tmp_path / "out_test_only"
    m = RealRobotDatasetConverter(_test_cfg(), validator_config=ValidatorConfig()).convert(root, out_t)
    assert m["mode"] == "test_only" and m["test_only"] is True and m["formal"] is False
    assert m["isolation"]["formal_training_allowed"] is False
    assert m["isolation"]["test_only_marker"] == TEST_ONLY_MARKER
    assert (out_t / TEST_ONLY_MARKER).read_text().startswith("TEST ONLY OUTPUT")
    assert "TEST ONLY OUTPUT" in (out_t / "quality_report.md").read_text()
    q = json.loads((out_t / "quality_report.json").read_text())
    assert q["test_only"] is True
    assert m["counts"]["episodes_accepted"] == 1

    # formal conversion refuses to write into (or reuse) TEST_ONLY directory
    with pytest.raises(ConversionError) as ei:
        RealRobotDatasetConverter(_formal_cfg(), validator_config=ValidatorConfig()).convert(root, out_t)
    assert "TEST_ONLY" in str(ei.value) or "empty or absent" in str(ei.value)

    # even if TEST_ONLY marker were removed, an existing non-empty output cannot be reused
    (out_t / TEST_ONLY_MARKER).unlink()
    with pytest.raises(ConversionError) as ei2:
        RealRobotDatasetConverter(_formal_cfg(), validator_config=ValidatorConfig()).convert(root, out_t)
    assert "empty or absent" in str(ei2.value)

    # an existing formal output directory cannot be overwritten in test_only mode
    out_f = tmp_path / "out_formal"
    root_ok = tmp_path / "eps_ok"
    root_ok.mkdir()
    make_episode(root_ok, "ep_ok")
    RealRobotDatasetConverter(_formal_cfg(), validator_config=ValidatorConfig()).convert(root_ok, out_f)
    assert not (out_f / TEST_ONLY_MARKER).exists()
    with pytest.raises(ConversionError) as ei3:
        RealRobotDatasetConverter(_test_cfg(), validator_config=ValidatorConfig()).convert(root, out_f)
    assert "empty or absent" in str(ei3.value) or "formal" in str(ei3.value)

    # fresh output with formal converter on mock episode is rejected (gates), and no manifest written
    out_bad = tmp_path / "out_bad_formal"
    with pytest.raises(ConversionError) as ei4:
        RealRobotDatasetConverter(_formal_cfg(), validator_config=ValidatorConfig()).convert(root, out_bad)
    msg = str(ei4.value)
    for reason in ("dry_run_episode", "write_not_enabled", "mock_backend_in_config_snapshot", "synthetic_camera_in_meta", "config_snapshot_safety_not_verified"):
        assert reason in msg, reason
    assert not (out_bad / "manifest.json").exists()


def test_converter_config_validation_and_adapter_edge_cases(tmp_path):
    with pytest.raises(ValueError):
        RealRobotDatasetConverter(ConverterConfig(nominal_camera="external_a", perturbed_camera="external_a", wrist_camera="wrist"))
    with pytest.raises(ValueError):
        ConverterConfig(mode="invalid")
    with pytest.raises(ValueError):
        ConverterConfig(action_horizon=0)
    # non-empty output refused
    out = tmp_path / "out_nonempty"
    out.mkdir()
    (out / "junk.txt").write_text("x")
    root = tmp_path / "eps"
    root.mkdir()
    make_episode(root, "ep_a")
    with pytest.raises(ConversionError):
        RealRobotDatasetConverter(_test_cfg(), validator_config=ValidatorConfig()).convert(root, out)

    # adapter: quantile math, no clip, zero pad, channel mask, stats
    stats = {"state": {"q01": [0.0] * 7, "q99": [2.0] * 7}, "actions": {"q01": [0.0] * 7, "q99": [2.0] * 7}}
    raw = np.full((3, 7), 3.0)  # out of q01..q99 range -> > 1, deliberately not clipped
    q01 = np.asarray(stats["state"]["q01"], dtype=np.float64)
    q99 = np.asarray(stats["state"]["q99"], dtype=np.float64)
    norm = oa.quantile_normalize(raw, q01, q99)
    assert np.all(norm > 1.0)
    assert np.allclose(oa.quantile_denormalize(norm, q01, q99), raw)
    padded = oa.pad_to_dim(raw, 32)
    assert padded.shape == (3, 32) and np.all(padded[:, 7:] == 0.0)
    mask = oa.openpi_action_channel_mask()
    assert mask.tolist() == [True] * 7 + [False] * 25
    # stats builder shape
    states = np.arange(14, dtype=np.float64).reshape(2, 7)
    actions = np.arange(21, dtype=np.float64).reshape(3, 7)
    built = oa.build_norm_stats(states, actions, metadata={"x": 1})
    assert built["metadata"]["statistics_source"] == "train_split_only"
    assert len(built["norm_stats"]["state"]["q01"]) == 7
    assert len(built["norm_stats"]["actions"]["q99"]) == 7
