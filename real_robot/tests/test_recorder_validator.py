"""Integration tests: recorder episodes, mock runtime, and DatasetValidator."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from real_robot.config import mock_config
from real_robot.joystick import MockJoystickSource
from real_robot.runtime import DryRunRuntime
from real_robot.validator import DatasetValidator


def _run_episode(
    tmp_path: Path,
    *,
    num_cameras: int = 1,
    duration_s: float = 1.0,
    episode_id: str = "ep_test",
    aborted: bool = False,
    mark_success: bool = True,
    verified_safety: bool = True,
):
    cfg = mock_config(verified_safety=verified_safety, num_cameras=num_cameras, frame_size=(96, 72))
    cfg.recorder.episodes_dir = str(tmp_path)
    cfg.validator.max_action_state_skew_ms = 250.0
    runtime = DryRunRuntime(
        cfg,
        joystick_source=MockJoystickSource(axes={1: -30000, 5: 32767}, auto_cycle_axis=1),
        mock_allow_write=verified_safety,
    )
    runtime.start()
    time.sleep(0.5)
    runtime.start_recording(
        "pick_block", "pick up the red block and place it in the tray", episode_id=episode_id, operator="tester"
    )
    time.sleep(duration_s)
    if mark_success:
        assert runtime.mark_success(True)
    if aborted:
        meta = runtime.stop_recording(aborted=True, reason="test_manual_abort")
    else:
        meta = runtime.stop_recording(aborted=False, reason="test_operator_stop")
    runtime.stop()
    return cfg, tmp_path / episode_id, meta


def _load_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _write_jsonl(path: Path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def test_valid_mock_episode_end_to_end_and_metadata(tmp_path):
    cfg, ep_dir, meta = _run_episode(tmp_path, num_cameras=1, episode_id="ep_valid")
    assert meta["status"] == "completed" and meta["success"] is True
    for rel in ("meta.json", "COMPLETE", "events.jsonl", "robot_state.jsonl", "actions.jsonl", "camera_cam0/frames.jsonl"):
        assert (ep_dir / rel).exists(), rel
    meta_json = json.loads((ep_dir / "meta.json").read_text())
    assert meta_json["schema_version"] == "nosd-real-robot/1"
    assert meta_json["task_id"] == "pick_block"
    assert meta_json["instruction"].startswith("pick up the red block")
    assert meta_json["operator"] == "tester"
    assert meta_json["config_version"] == cfg.config_version()
    assert meta_json["software_version"]
    assert meta_json["cameras"][0]["position_label"] == "mock_view_0"
    assert meta_json["safety_profile"]["profile_id"] == "mock-test-only"
    assert meta_json["dry_run"] is False and meta_json["write_enabled"] is True

    states = _load_jsonl(ep_dir / "robot_state.jsonl")
    actions = _load_jsonl(ep_dir / "actions.jsonl")
    frames = _load_jsonl(ep_dir / "camera_cam0/frames.jsonl")
    assert len(states) >= 5 and len(actions) >= 5 and len(frames) >= 5
    assert all(len(s["joints_deg"]) == 6 and len(s["eef_pose_mm_deg"]) == 6 for s in states)
    assert all(a["accepted"] and a["dispatched"] and not a["dry_run"] for a in actions)
    assert all(a["dispatched_action"] == a["requested"] for a in actions)
    assert all(a["feedback_state"] is not None for a in actions)
    assert all(a["t_dispatch_mono_ns"] is not None for a in actions)
    # raw images are present and decoded at configured size (no resize in acquisition)
    import cv2

    for fr in frames[:3]:
        img = cv2.imread(str(ep_dir / "camera_cam0" / fr["filename"]))
        assert img is not None and img.shape[:2] == (fr["height"], fr["width"])
        assert fr["width"] == 96 and fr["height"] == 72

    report = DatasetValidator(cfg.validator).validate_episode(ep_dir)
    assert report.valid_demonstration and not report.errors and not report.demo_invalid_reasons
    assert report.metrics["state_samples"] == len(states)
    assert report.metrics["action_requests"] == len(actions)
    assert report.metrics["action_state_skew_ms"]["max"] <= cfg.validator.max_action_state_skew_ms
    assert report.metrics["cameras"]["cam0"]["frames"] == len(frames)


def test_two_camera_mock_episode_and_skew_metric(tmp_path):
    cfg, ep_dir, meta = _run_episode(tmp_path, num_cameras=2, duration_s=1.2, episode_id="ep_two")
    report = DatasetValidator(cfg.validator).validate_episode(ep_dir)
    assert report.valid_demonstration and not report.errors, [e.message for e in report.errors]
    assert set(report.metrics["cameras"].keys()) == {"cam0", "cam1"}
    assert report.metrics["cameras"]["cam0"]["frames"] >= 5
    assert report.metrics["cameras"]["cam1"]["frames"] >= 5
    pair = report.metrics["camera_pair_skew_ms"]["cam0__cam1"]
    assert pair["paired"] > 0 and pair["median_abs_ms"] is not None
    assert pair["median_abs_ms"] <= cfg.validator.max_camera_skew_ms


def test_aborted_episode_never_becomes_success(tmp_path):
    cfg, ep_dir, meta = _run_episode(tmp_path, duration_s=0.8, episode_id="ep_abort", aborted=True, mark_success=True)
    assert meta["status"] == "aborted"
    assert meta["manual_abort"] is True
    assert meta["success"] is None
    report = DatasetValidator(cfg.validator).validate_episode(ep_dir)
    assert not report.valid_demonstration
    assert any(e.code == "episode_not_completed" for e in report.errors)
    assert "manual_abort" in report.demo_invalid_reasons
    assert "success_not_true" in report.demo_invalid_reasons


def test_missing_complete_marker_and_recording_status_is_incomplete(tmp_path):
    cfg, ep_dir, _ = _run_episode(tmp_path, duration_s=0.7, episode_id="ep_done")
    bad_dir = tmp_path / "ep_incomplete"
    shutil.copytree(ep_dir, bad_dir)
    meta = json.loads((bad_dir / "meta.json").read_text())
    meta["episode_id"] = "ep_incomplete"
    meta["status"] = "recording"
    meta["success"] = True  # forged success must still be rejected
    (bad_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (bad_dir / "COMPLETE").unlink()
    report = DatasetValidator(cfg.validator).validate_episode(bad_dir)
    codes = {e.code for e in report.errors}
    assert "incomplete_episode" in codes
    assert "episode_still_recording" in codes
    assert "success_on_incomplete_episode" in codes
    assert not report.valid_demonstration
    assert "missing_complete_marker" in report.demo_invalid_reasons


def test_corrupt_frames_nan_state_bad_action_and_timestamp_errors(tmp_path):
    cfg, ep_dir, _ = _run_episode(tmp_path, duration_s=0.7, episode_id="ep_clean")
    bad_dir = tmp_path / "ep_corrupt"
    shutil.copytree(ep_dir, bad_dir)
    meta = json.loads((bad_dir / "meta.json").read_text())
    meta["episode_id"] = "ep_corrupt"
    (bad_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    complete = json.loads((bad_dir / "COMPLETE").read_text())
    complete["episode_id"] = "ep_corrupt"
    (bad_dir / "COMPLETE").write_text(json.dumps(complete), encoding="utf-8")

    # NaN state + non-monotonic state timestamp
    states = _load_jsonl(bad_dir / "robot_state.jsonl")
    states[1]["joints_deg"][0] = float("nan")
    states[2]["t_mono_ns"] = states[0]["t_mono_ns"] - 1
    _write_jsonl(bad_dir / "robot_state.jsonl", states)

    # out-of-bounds / invalid action
    actions = _load_jsonl(bad_dir / "actions.jsonl")
    actions[0]["requested"]["joint_targets_deg"][0] = 999.0
    _write_jsonl(bad_dir / "actions.jsonl", actions)

    # remove a raw image file
    frames = _load_jsonl(bad_dir / "camera_cam0/frames.jsonl")
    (bad_dir / "camera_cam0" / frames[0]["filename"]).unlink()

    report = DatasetValidator(cfg.validator).validate_episode(bad_dir)
    codes = {e.code for e in report.errors}
    assert "invalid_state" in codes
    assert "state_timestamp_non_monotonic" in codes
    assert "action_joint_out_of_bounds" in codes
    assert "camera_frame_file_missing" in codes or "invalid_camera_frame" in codes
    assert not report.valid_demonstration


def test_multicamera_skew_error_detected(tmp_path):
    cfg, ep_dir, _ = _run_episode(tmp_path, num_cameras=2, duration_s=0.8, episode_id="ep_skew")
    bad_dir = tmp_path / "ep_skew_bad"
    shutil.copytree(ep_dir, bad_dir)
    meta = json.loads((bad_dir / "meta.json").read_text())
    meta["episode_id"] = "ep_skew_bad"
    (bad_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    complete = json.loads((bad_dir / "COMPLETE").read_text())
    complete["episode_id"] = "ep_skew_bad"
    (bad_dir / "COMPLETE").write_text(json.dumps(complete), encoding="utf-8")
    cam1_idx = bad_dir / "camera_cam1/frames.jsonl"
    rows = _load_jsonl(cam1_idx)
    shift_ns = 500_000_000
    for r in rows:
        r["t_capture_mono_ns"] += shift_ns
        r["t_capture_wall_ns"] += shift_ns
    _write_jsonl(cam1_idx, rows)
    report = DatasetValidator(cfg.validator).validate_episode(bad_dir)
    assert any(e.code == "camera_skew_exceeds" for e in report.errors)
    assert not report.valid_demonstration


def test_unverified_dry_run_record_refuses_actions_but_stores_episode(tmp_path):
    cfg, ep_dir, meta = _run_episode(
        tmp_path, duration_s=0.6, episode_id="ep_unverified", mark_success=False, verified_safety=False
    )
    assert meta["dry_run"] is True and meta["write_enabled"] is False
    actions = _load_jsonl(ep_dir / "actions.jsonl")
    assert actions and all(not a["accepted"] and not a["dispatched"] for a in actions)
    assert all(any("safety_profile_unverified" in v for v in a["violations"]) for a in actions)
    assert meta["counts"]["actions_rejected"] == len(actions)
    events = _load_jsonl(ep_dir / "events.jsonl")
    assert any(e["type"] == "action_rejected" for e in events)
    report = DatasetValidator(cfg.validator).validate_episode(ep_dir)
    assert not report.valid_demonstration
    assert "dry_run_episode" in report.demo_invalid_reasons


def test_dropped_frames_detected_with_strict_threshold(tmp_path):
    cfg, ep_dir, _ = _run_episode(tmp_path, duration_s=0.6, episode_id="ep_drop")
    idx = ep_dir / "camera_cam0/frames.jsonl"
    rows = _load_jsonl(idx)
    rows[1]["dropped_since_prev"] = 2
    _write_jsonl(idx, rows)
    strict_cfg = mock_config(verified_safety=True).validator
    strict_cfg.max_dropped_frames_per_camera = 0
    report = DatasetValidator(strict_cfg).validate_episode(ep_dir)
    assert any(e.code == "dropped_frames_detected" for e in report.errors)
    assert not report.valid_demonstration


def test_dataset_report_mixed_valid_and_invalid(tmp_path):
    cfg, ep_valid, _ = _run_episode(tmp_path, duration_s=0.6, episode_id="ep_ok")
    # copy valid as invalid + delete COMPLETE
    bad = tmp_path / "ep_bad"
    shutil.copytree(ep_valid, bad)
    (bad / "COMPLETE").unlink()
    report = DatasetValidator(cfg.validator).validate_dataset(tmp_path)
    assert report.summary["episodes_total"] == 2
    assert report.summary["valid_demonstrations"] == 1
    assert report.summary["errors_total"] >= 1
    md = report.to_markdown()
    assert "Dataset validation report" in md and "ep_bad" in md and "ep_ok" in md
    d = report.to_dict()
    assert len(d["episodes"]) == 2
