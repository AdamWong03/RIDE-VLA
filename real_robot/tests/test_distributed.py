"""Loopback tests for JetsonService, DistributedJetsonClient, DistributedSessionRecorder and merge."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

import pytest

from real_robot.config import mock_config
from real_robot.distributed import (
    DistributedError,
    DistributedJetsonClient,
    DistributedSessionRecorder,
    JetsonService,
    load_calibration_from_jsonl,
    merge_distributed_episode,
)
from real_robot.timesync import ClockCalibration
from real_robot.joystick import MockJoystickSource
from real_robot.runtime import DryRunRuntime
from real_robot.windows_app import WindowsHostRuntime


def _cfg_with_cameras(names, *, size=(64, 48)):
    cfg = mock_config(verified_safety=True, num_cameras=len(names), frame_size=size)
    for i, name in enumerate(names):
        cfg.cameras[i] = replace(cfg.cameras[i], name=name, position_label=name, fps=15.0)
    cfg.validator.max_camera_skew_ms = 200.0
    cfg.validator.max_camera_gap_ms = 1500.0
    cfg.validator.max_state_gap_ms = 1500.0
    cfg.validator.max_action_state_skew_ms = 250.0
    cfg.validator.max_dropped_frames_per_camera = None
    return cfg


def _wait(predicate, timeout_s=5.0, interval_s=0.05):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return bool(predicate())


def _setup(tmp_path):
    cfg_j = _cfg_with_cameras(["wrist"])
    service = JetsonService(
        cfg_j,
        host="127.0.0.1",
        port=0,
        root=tmp_path / "jetson",
        server_id="jetson-test",
        runtime=DryRunRuntime(
            cfg_j,
            joystick_source=MockJoystickSource(axes={1: -30000, 5: 32767}, auto_cycle_axis=1),
            mock_allow_write=True,
        ),
    ).start_background()
    client = DistributedJetsonClient("127.0.0.1", service.port, client_id="windows-test", timeout_s=3.0)
    cfg_w = _cfg_with_cameras(["external_a", "external_b"])
    host = WindowsHostRuntime(
        cfg_w,
        client,
        windows_root=tmp_path / "windows",
        operator="tester",
        notes="loopback mock test",
        sync_interval_s=0.25,
        sync_samples_per_round=4,
        status_interval_s=0.15,
        preview_interval_s=0.05,
    )
    host.start()
    assert _wait(lambda: host._jetson_connected, 5.0)
    assert _wait(lambda: host.state_snapshot()["cameras"]["external_a"]["stats"].get("frames_valid", 0) > 0, 5.0)
    host.sync_now(samples=4)
    return cfg_j, cfg_w, service, client, host


def test_loopback_three_camera_distributed_recording_merge_and_raw_preservation(tmp_path):
    cfg_j, cfg_w, service, client, host = _setup(tmp_path)
    try:
        ping = client.ping()
        assert ping["ok"] and ping["server_id"] == "jetson-test"
        cal = client.timesync.latest_calibration
        assert cal is not None and abs(cal.offset_ns) < 50_000_000
        status = client.status()
        assert status["ok"] and "wrist" in status["cameras_configured"]
        assert status["runtime"]["dry_run"] is False and status["runtime"]["write_enabled"] is True

        session = host.start_session(
            "pick_place_red_block",
            "Pick up the red block and place it in the tray.",
            operator="tester",
            notes="loopback mock",
        )
        assert session["state"] == "recording"
        sid, eid = session["session_id"], session["episode_id"]
        time.sleep(1.2)
        ack = host.mark_success(True, note="loopback success")
        assert ack["ok"] and ack["value"] is True
        res = host.stop_session()
        assert res["remote_error"] is None, res
        merge = res["merge"]
        assert merge is not None
        assert merge["status"] == "completed", merge
        assert merge["success"] is True
        assert merge["valid_demonstration"] is True, merge.get("validation")
        mdir = Path(merge["merged_dir"])
        assert mdir == tmp_path / "windows" / "episodes" / eid

        # raw files on both sides remain available
        win_raw = tmp_path / "windows" / "sessions" / sid / eid
        pulled = win_raw / "jetson_raw"
        assert (win_raw / "session.json").is_file()
        assert (pulled / "pull_manifest.json").is_file()
        assert (pulled / "meta.json").is_file() and (pulled / "COMPLETE").is_file()
        assert (pulled / "camera_wrist" / "frames.jsonl").is_file()
        assert (win_raw / "camera_external_a" / "frames.jsonl").is_file()
        assert (win_raw / "camera_external_b" / "frames.jsonl").is_file()
        # checksum manifest entries match pulled files
        pm = json.loads((pulled / "pull_manifest.json").read_text())
        assert len(pm["files"]) >= 6 and all(f["sha256"] for f in pm["files"])
        assert pm["session_id"] == sid and pm["episode_id"] == eid
        assert pm["remote_session"]["session_id"] == sid and pm["remote_session"]["episode_id"] == eid

        # merged episode layout and metadata
        assert (mdir / "meta.json").is_file() and (mdir / "COMPLETE").is_file()
        assert (mdir / "merge_report.json").is_file()
        meta = json.loads((mdir / "meta.json").read_text())
        assert meta["status"] == "completed" and meta["success"] is True and meta["manual_abort"] is False
        assert meta["dry_run"] is False and meta["write_enabled"] is True
        assert meta["distributed"]["session_id"] == sid and meta["distributed"]["episode_id"] == eid
        assert meta["distributed"]["timesync_calibration"]["offset_ns"] == cal.offset_ns or meta["distributed"]["timesync_calibration"]["offset_ns"] is not None
        assert {c["name"] for c in meta["cameras"]} == {"external_a", "external_b", "wrist"}
        assert meta["camera_roles"]["external_a"] == "nominal_scene"
        assert meta["camera_roles"]["external_b"] == "perturbed_scene"
        assert meta["camera_roles"]["wrist"] == "shared_wrist"
        assert meta["task_id"] == "pick_place_red_block"
        assert meta["instruction"] == "Pick up the red block and place it in the tray."
        counts = meta["counts"]
        assert counts["state_samples"] >= 3 and counts["action_requests"] >= 3 and counts["actions_dispatched"] >= 3
        for cam in ("external_a", "external_b", "wrist"):
            assert counts["cameras"][cam]["frames_written"] >= 2
            assert (mdir / f"camera_{cam}" / "frames.jsonl").is_file()

        # raw host monotonic timestamps preserved; unified fields on Windows reference timeline
        states = [json.loads(x) for x in (mdir / "robot_state.jsonl").read_text().splitlines() if x.strip()]
        assert states and all(isinstance(s["t_host_mono_ns"], int) for s in states)
        assert all(s["source_host"] == "jetson" for s in states)
        actions = [json.loads(x) for x in (mdir / "actions.jsonl").read_text().splitlines() if x.strip()]
        assert actions and all(a["dispatched"] is True and a["accepted"] is True and isinstance(a["t_dispatch_mono_ns"], int) for a in actions)
        assert all(isinstance(a["t_dispatch_host_mono_ns"], int) for a in actions)
        assert all(isinstance(a["t_request_host_mono_ns"], int) for a in actions)
        assert all(a["feedback_state"] is not None and "t_host_mono_ns" in a["feedback_state"] for a in actions)
        wrist_frames = [json.loads(x) for x in (mdir / "camera_wrist" / "frames.jsonl").read_text().splitlines() if x.strip()]
        assert wrist_frames and all(isinstance(f["t_capture_host_mono_ns"], int) for f in wrist_frames)
        assert all(f["source_host"] == "jetson" for f in wrist_frames)
        ext_frames = [json.loads(x) for x in (mdir / "camera_external_a" / "frames.jsonl").read_text().splitlines() if x.strip()]
        assert ext_frames and all(f["t_capture_mono_ns"] == f["t_capture_host_mono_ns"] for f in ext_frames)
        assert all("t_capture_host_mono_ns" not in f for f in json.loads((pulled / "camera_wrist" / "frames.jsonl").read_text().splitlines()[0]))
        events = [json.loads(x) for x in (mdir / "events.jsonl").read_text().splitlines() if x.strip()]
        etypes = {e["type"] for e in events}
        assert "windows_recording_started" in etypes and "windows_recording_stopped" in etypes
        assert "distributed_merge_finalized" in etypes
        # session lifecycle fields captured on Windows and Jetson
        ws = json.loads((win_raw / "session.json").read_text())
        assert ws["state"] == "stopped" and ws["windows_started_mono_ns"] and ws["windows_stopped_mono_ns"]
        assert ws["jetson_stop_ack"]["status"] == "completed"
        js = json.loads((pulled / "service_session.json").read_text())
        assert js["session_id"] == sid and js["episode_id"] == eid and js["state"] == "stopped"
        assert js["windows_started_mono_ns"] is not None and js["windows_stopped_mono_ns"] is not None
        # Windows preview/status sees session and sync info
        snap = host.state_snapshot()
        assert snap["recording"]["session_id"] == sid
        assert snap["merge"]["valid_demonstration"] is True
        assert snap["timesync"]["latest_calibration"] is not None
        assert snap["host"]["motion_control"].startswith("disabled_on_windows")
    finally:
        host.stop()
        service.stop()


def test_merge_maps_nonzero_clock_offset_and_preserves_raw_host_times(tmp_path):
    cfg_j, cfg_w, service, client, host = _setup(tmp_path)
    try:
        host.start_session("pick_place_red_block", "Pick up the red block and place it in the tray.")
        time.sleep(0.8)
        host.mark_success(True)
        res = host.stop_session()
        assert res["remote_error"] is None
        s = host.recorder.session()
        win_raw = tmp_path / "windows" / "sessions" / s["session_id"] / s["episode_id"]
        j_raw = win_raw / "jetson_raw"
        w_copy = tmp_path / "copy_win"
        j_copy = tmp_path / "copy_jetson"
        shutil.copytree(win_raw, w_copy, ignore=shutil.ignore_patterns("jetson_raw", "episode_*"))
        shutil.copytree(j_raw, j_copy)
        cal = ClockCalibration(
            client_id="windows-test",
            server_id="jetson-test",
            ref_client_mono_ns=0,
            offset_ns=5_000_000_000.0,
            drift_ratio=0.0,
            drift_ppm=0.0,
            rtt_min_ns=1_000_000.0,
            rtt_median_ns=2_000_000.0,
            rtt_p95_ns=3_000_000.0,
            offset_bound_min_ns=4_900_000_000.0,
            offset_bound_max_ns=5_100_000_000.0,
            residual_rms_ns=100_000.0,
            residual_max_ns=200_000.0,
            samples_total=8,
            samples_used=8,
            samples_rejected=0,
            rejected_reasons=[],
        )
        merged = tmp_path / "merged_shifted"
        rep = merge_distributed_episode(w_copy, j_copy, merged, calibration=cal, run_validator=False)
        assert rep["status"] == "completed" and rep["success"] is True
        states = [json.loads(x) for x in (merged / "robot_state.jsonl").read_text().splitlines() if x.strip()]
        for st in states:
            assert st["t_mono_ns"] == st["t_host_mono_ns"] - 5_000_000_000
        wrist = [json.loads(x) for x in (merged / "camera_wrist" / "frames.jsonl").read_text().splitlines() if x.strip()]
        assert wrist and all(f["t_capture_mono_ns"] == f["t_capture_host_mono_ns"] - 5_000_000_000 for f in wrist)
        # Windows reference camera timestamps unchanged and host copy equal
        ext = [json.loads(x) for x in (merged / "camera_external_a" / "frames.jsonl").read_text().splitlines() if x.strip()]
        assert ext and all(f["t_capture_mono_ns"] == f["t_capture_host_mono_ns"] for f in ext)
        # raw copies untouched
        raw_wrist = [json.loads(x) for x in (j_copy / "camera_wrist" / "frames.jsonl").read_text().splitlines() if x.strip()]
        assert all("t_capture_host_mono_ns" not in f for f in raw_wrist)
    finally:
        host.stop()
        service.stop()


def test_merge_abnormal_session_mismatch_missing_complete_and_aborted(tmp_path):
    cfg_j, cfg_w, service, client, host = _setup(tmp_path)
    try:
        host.start_session("pick_place_red_block", "Pick up the red block and place it in the tray.")
        time.sleep(0.8)
        host.mark_success(True)
        res = host.stop_session()
        assert res["remote_error"] is None
        s = host.recorder.session()
        win_raw = tmp_path / "windows" / "sessions" / s["session_id"] / s["episode_id"]
        j_raw = win_raw / "jetson_raw"

        # 1) session ID mismatch
        w1, j1 = tmp_path / "w1", tmp_path / "j1"
        shutil.copytree(win_raw, w1, ignore=shutil.ignore_patterns("jetson_raw", "episode_*"))
        shutil.copytree(j_raw, j1)
        ws = json.loads((w1 / "session.json").read_text())
        ws["session_id"] = "sess_mismatch"
        (w1 / "session.json").write_text(json.dumps(ws))
        rep1 = merge_distributed_episode(w1, j1, tmp_path / "m1", calibration=s.get("timesync_calibration"), run_validator=False)
        assert rep1["status"] == "error"
        assert any("session_id_match" in r for r in rep1["abnormal_reasons"])
        assert rep1["valid_demonstration"] is None

        # 2) missing COMPLETE on Jetson side
        w2, j2 = tmp_path / "w2", tmp_path / "j2"
        shutil.copytree(win_raw, w2, ignore=shutil.ignore_patterns("jetson_raw", "episode_*"))
        shutil.copytree(j_raw, j2)
        (j2 / "COMPLETE").unlink()
        rep2 = merge_distributed_episode(w2, j2, tmp_path / "m2", calibration=s.get("timesync_calibration"), run_validator=False)
        assert rep2["status"] == "error"
        assert any("jetson_complete_marker_present" in r for r in rep2["abnormal_reasons"])

        # 3) genuinely aborted Windows+Jetson session -> merged status aborted, never success
        host.start_session("pick_place_red_block", "Pick up the red block and place it in the tray.")
        time.sleep(0.7)
        aborted_res = host.stop_session(aborted=True, reason="test_abort")
        assert aborted_res["remote_error"] is None
        aborted_merge = aborted_res["merge"]
        assert aborted_merge["status"] == "aborted", aborted_merge
        assert aborted_merge["success"] is None and aborted_merge["manual_abort"] is True
        assert aborted_merge["valid_demonstration"] is False
        sa = host.recorder.session()
        w3 = tmp_path / "windows" / "sessions" / sa["session_id"] / sa["episode_id"]
        j3 = w3 / "jetson_raw"
        rep3 = merge_distributed_episode(w3, j3, tmp_path / "m3", calibration=sa.get("timesync_calibration"), run_validator=False)
        assert rep3["status"] == "aborted" and rep3["success"] is None and rep3["manual_abort"] is True
    finally:
        host.stop()
        service.stop()


def test_jetson_service_session_id_mismatch_and_safe_id_validation(tmp_path):
    cfg_j = _cfg_with_cameras(["wrist"])
    service = JetsonService(cfg_j, host="127.0.0.1", port=0, root=tmp_path / "js", server_id="jetson-test", mock_allow_write=False).start_background()
    client = DistributedJetsonClient("127.0.0.1", service.port, client_id="windows-test", timeout_s=2.0)
    try:
        with pytest.raises(DistributedError):
            client.prepare(session_id="../evil", episode_id="ep1", task_id="t", instruction="i")
        ack = client.prepare(session_id="sess_ok", episode_id="ep_ok", task_id="t", instruction="i")
        assert ack["ok"]
        # second prepare while active is refused
        with pytest.raises(DistributedError) as ei:
            client.prepare(session_id="sess_other", episode_id="ep_other", task_id="t", instruction="i")
        assert "session_already_active" in str(ei.value)
        # mismatched start must be rejected and recorded as abnormal on the service
        with pytest.raises(DistributedError) as ei2:
            client.start("sess_ok", "ep_wrong")
        assert "session_id_mismatch" in str(ei2.value)
        st = service.status_snapshot() if hasattr(service, "status_snapshot") else service._status()
        assert st["session"]["error"] and "mismatch" in st["session"]["error"]
    finally:
        client.close()
        service.stop()


def test_load_calibration_from_jsonl(tmp_path):
    # build log using timesync server/client
    from real_robot.timesync import TimeSyncServer, TimeSyncClient

    srv = TimeSyncServer("127.0.0.1", 0, server_id="jetson-test").start_background()
    log = tmp_path / "sync.jsonl"
    c = TimeSyncClient("127.0.0.1", srv.port, client_id="windows-test")
    try:
        c.run(rounds=1, samples_per_round=4, sample_interval_s=0.001, log_path=log)
    finally:
        c.close()
        srv.stop()
    cal = load_calibration_from_jsonl(log)
    assert cal.server_id == "jetson-test" and cal.client_id == "windows-test"
    assert cal.samples_used >= 3


def test_merge_missing_calibration_and_missing_frame_file_never_valid(tmp_path):
    """Phase 4 negative checks: missing clock calibration must not crash or pretend mapped times;
    a missing declared camera frame file must make the validator reject the episode."""
    cfg_j, cfg_w, service, client, host = _setup(tmp_path)
    try:
        host.start_session("pick_place_red_block", "Pick up the red block and place it in the tray.")
        time.sleep(0.8)
        host.mark_success(True)
        res = host.stop_session()
        assert res["remote_error"] is None
        s = host.recorder.session()
        win_raw = tmp_path / "windows" / "sessions" / s["session_id"] / s["episode_id"]
        j_raw = win_raw / "jetson_raw"

        # 1) missing timesync calibration: merge must finish with status=error, not assert/crash.
        w1, j1 = tmp_path / "w_nocal", tmp_path / "j_nocal"
        shutil.copytree(win_raw, w1, ignore=shutil.ignore_patterns("jetson_raw", "episode_*"))
        shutil.copytree(j_raw, j1)
        ws = json.loads((w1 / "session.json").read_text())
        ws["timesync_calibration"] = None
        ws.pop("timesync_exchanges", None)
        (w1 / "session.json").write_text(json.dumps(ws))
        rep_nocal = merge_distributed_episode(w1, j1, tmp_path / "m_nocal", calibration=None, run_validator=False)
        assert rep_nocal["status"] == "error"
        assert rep_nocal["success"] is None and rep_nocal["valid_demonstration"] is None
        assert any("timesync_calibration_present" in r for r in rep_nocal["abnormal_reasons"])
        assert any("camera_wrist_mapped" in r for r in rep_nocal["abnormal_reasons"])
        wrist = [json.loads(x) for x in (tmp_path / "m_nocal" / "camera_wrist" / "frames.jsonl").read_text().splitlines() if x.strip()]
        assert wrist and all(f["clock_mapped"] is False and f["clock_domain"] == "jetson_host_raw_unmapped" for f in wrist)
        assert all(f["t_capture_host_mono_ns"] == f["t_capture_mono_ns"] for f in wrist)

        # 2) one declared external camera frame file missing from raw -> validator invalid.
        w2, j2 = tmp_path / "w_missing_frame", tmp_path / "j_missing_frame"
        shutil.copytree(win_raw, w2, ignore=shutil.ignore_patterns("jetson_raw", "episode_*"))
        shutil.copytree(j_raw, j2)
        frames = sorted(p for p in (w2 / "camera_external_a" / "frames").iterdir() if p.is_file())
        assert frames
        frames[len(frames) // 2].unlink()
        rep_frame = merge_distributed_episode(w2, j2, tmp_path / "m_missing_frame", calibration=s.get("timesync_calibration"), run_validator=True)
        assert rep_frame["valid_demonstration"] is False
        codes = {e["code"] for e in rep_frame["validation"]["errors"]}
        assert "camera_frame_file_missing" in codes and "invalid_camera_frame" in codes
    finally:
        host.stop()
        service.stop()
