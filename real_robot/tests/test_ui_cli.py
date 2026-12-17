"""Tests for the local read-only UI server and CLI entry points (mock/synthetic only)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

from real_robot.config import mock_config
from real_robot.joystick import MockJoystickSource
from real_robot.runtime import DryRunRuntime
from real_robot.ui import make_server

REPO_ROOT = Path(__file__).resolve().parents[2]


def _http_json(url: str):
    with urllib.request.urlopen(url, timeout=3) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_ui_server_read_only_endpoints_and_mjpeg_stream():
    cfg = mock_config(verified_safety=True, num_cameras=1, frame_size=(64, 48))
    runtime = DryRunRuntime(cfg, mock_allow_write=False)
    runtime.start()
    server = make_server(runtime, "127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        time.sleep(0.3)
        with urllib.request.urlopen(base + "/", timeout=3) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "DRY-RUN" in html and "READ-ONLY UI" in html
            assert "/stream" in html and "/state" in html

        status, health = _http_json(base + "/healthz")
        assert status == 200 and health == {"ok": True, "read_only": True}

        status, state = _http_json(base + "/state")
        assert status == 200
        assert state["dry_run"] is True and state["write_enabled"] is False
        assert state["robot_backend"] == "mock"
        assert state["robot"]["state"]["joints_deg"] and len(state["robot"]["state"]["joints_deg"]) == 6
        assert state["robot"]["state"]["error_code"] == 0
        assert "cam0" in state["cameras"] and state["cameras"]["cam0"]["stats"]["frames_valid"] >= 1
        assert state["recording"]["active"] is False
        assert state["safety_verified"] is True  # profile metadata; writes still disabled by runtime

        # MJPEG endpoint yields a real JPEG frame and then closes with max_frames=1
        with urllib.request.urlopen(base + "/stream?camera=cam0&max_frames=1", timeout=5) as resp:
            ctype = resp.headers.get("Content-Type", "")
            data = resp.read()
        assert "multipart/x-mixed-replace" in ctype
        assert data.startswith(b"--frame\r\n")
        assert b"Content-Type: image/jpeg" in data
        assert b"\xff\xd8\xff" in data and b"\xff\xd9" in data

        # every POST is rejected: there is no motion or recording control endpoint in the UI
        for path in ("/move", "/api/action", "/recording/start", "/state"):
            req = urllib.request.Request(base + path, data=b"{}", method="POST")
            try:
                urllib.request.urlopen(req, timeout=3)
                raise AssertionError("POST unexpectedly succeeded")
            except urllib.error.HTTPError as exc:
                assert exc.code == 405
                body = json.loads(exc.read().decode("utf-8"))
                assert body == {"error": "read_only_ui"}

        assert runtime.robot.dry_run is True
        assert runtime.robot.allow_write is False
        assert runtime.robot.backend.write_calls == []
    finally:
        server.stopping.set()
        server.shutdown()
        server.server_close()
        runtime.stop()


def _run_cli(args, timeout=60):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "real_robot", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_cli_mock_robot_state_camera_preview_collect_diagnose_joystick_teleop(tmp_path):
    # robot-state (mock)
    r = _run_cli(["robot-state", "--mock", "--samples", "2", "--interval", "0.01"])
    assert r.returncode == 0, r.stderr
    lines = [json.loads(x) for x in r.stdout.splitlines() if x.strip()]
    assert len(lines) == 2 and all(len(x["joints_deg"]) == 6 for x in lines)
    assert lines[0]["source"] == "mock" and lines[0]["error_code"] == 0

    # camera-preview (synthetic) with snapshot
    snap = tmp_path / "preview.png"
    r = _run_cli(["camera-preview", "--mock", "--max-frames", "3", "--snapshot", str(snap)])
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["frames_displayed"] == 3 and out["stats"]["frames_valid"] == 3
    assert snap.exists() and snap.stat().st_size > 0

    # camera-collect with 2 synthetic cameras
    coll = tmp_path / "collection"
    r = _run_cli(["camera-collect", "--mock", "2", "--out", str(coll), "--seconds", "0.5"])
    assert r.returncode == 0, r.stderr
    manifest = json.loads((coll / "manifest.json").read_text())
    assert {c["name"] for c in manifest["cameras"]} == {"cam0", "cam1"}
    assert set(manifest["writers"].keys()) == {"cam0", "cam1"}
    assert (coll / "camera_cam0/frames.jsonl").exists() and (coll / "camera_cam1/frames.jsonl").exists()

    # camera-diagnose over the collection directory (timestamp-based only)
    diag_json = tmp_path / "diag.json"
    r = _run_cli(["camera-diagnose", "--path", str(coll), "--expected-fps", "10", "--report-json", str(diag_json)])
    assert r.returncode == 0, r.stderr
    diag = json.loads(diag_json.read_text())
    assert "cam0__cam1" in diag["pairs"]
    assert "never frame indices" in diag["note"]
    assert set(diag["streams"].keys()) == {"cam0", "cam1"}

    # joystick-probe (mock) prints inspectable mapping
    r = _run_cli(["joystick-probe", "--mock", "--seconds", "0"])
    assert r.returncode == 0, r.stderr
    js = json.loads(r.stdout)
    assert js["snapshot"]["connected"] is True
    assert "axis_bindings" in js["mapping"] and "button_joint_bindings" in js["mapping"]

    # teleop dry-run (non-interactive, fixed duration): never enables writes
    r = _run_cli(["teleop", "--mock", "--duration", "0.7", "--status-every-s", "0.3"])
    assert r.returncode == 0, r.stderr
    assert "Dry-run teleop started (writes disabled)" in r.stdout
    assert "dry_run=True" in r.stdout


def test_cli_validate_reports_valid_and_invalid_episode(tmp_path):
    cfg = mock_config(verified_safety=True, num_cameras=1, frame_size=(64, 48))
    cfg.recorder.episodes_dir = str(tmp_path / "episodes")
    cfg.validator.max_action_state_skew_ms = 250.0
    cfg_path = tmp_path / "mock_validator_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")
    runtime = DryRunRuntime(
        cfg,
        joystick_source=MockJoystickSource(axes={1: -30000, 5: 32767}, auto_cycle_axis=1),
        mock_allow_write=True,
    )
    runtime.start()
    try:
        time.sleep(0.4)
        runtime.start_recording("pick_block", "pick the red block", episode_id="ep_cli", operator="tester")
        time.sleep(0.7)
        assert runtime.mark_success(True)
        meta = runtime.stop_recording(aborted=False, reason="operator_stop")
        assert meta["status"] == "completed" and meta["success"] is True
    finally:
        runtime.stop()

    report_json = tmp_path / "report.json"
    report_md = tmp_path / "report.md"
    r = _run_cli(
        [
            "validate",
            "--config",
            str(cfg_path),
            "--episodes",
            str(tmp_path / "episodes"),
            "--report-json",
            str(report_json),
            "--report-md",
            str(report_md),
        ]
    )
    assert r.returncode == 0, r.stdout + r.stderr
    summary = json.loads(report_json.read_text())
    assert summary["summary"]["episodes_total"] == 1
    assert summary["summary"]["valid_demonstrations"] == 1
    assert "ep_cli" in report_md.read_text()

    # remove COMPLETE from a copy -> validator must fail with exit code 2
    import shutil

    bad = tmp_path / "bad_episodes" / "ep_bad"
    shutil.copytree(tmp_path / "episodes" / "ep_cli", bad)
    (bad / "COMPLETE").unlink()
    r2 = _run_cli(["validate", "--config", str(cfg_path), "--episodes", str(tmp_path / "bad_episodes")])
    assert r2.returncode == 2
    assert "incomplete_episode" in r2.stdout


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_cli_ui_starts_and_stops_read_only():
    port = _free_port()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [sys.executable, "-m", "real_robot", "ui", "--mock", "--host", "127.0.0.1", "--port", str(port), "--duration", "1.5"],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 8
        state = None
        while time.time() < deadline:
            try:
                _, state = _http_json(f"http://127.0.0.1:{port}/state")
                break
            except Exception:
                time.sleep(0.1)
        assert state is not None
        assert state["dry_run"] is True and state["write_enabled"] is False
        out, err = proc.communicate(timeout=10)
        assert proc.returncode == 0, out + err
        assert "Read-only UI" in out
    finally:
        if proc.poll() is None:
            proc.kill()
