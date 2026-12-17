"""HTTP tests for the local unified Windows UI (loopback, synthetic external cameras)."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

import pytest

from real_robot.config import mock_config
from real_robot.distributed import DistributedJetsonClient, JetsonService
from real_robot.joystick import MockJoystickSource
from real_robot.runtime import DryRunRuntime
from real_robot.windows_app import WindowsHostRuntime, make_unified_server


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


def _http(base, method, path, body=None, timeout=15.0):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _json_resp(resp):
    status, headers, raw = resp
    return status, json.loads(raw.decode("utf-8"))


FAKE_DEVICES = {
    "schema_version": "nosd-windows-camera-probe/1",
    "is_windows": True,
    "backend": "dshow",
    "devices": [
        {"opencv_index": 0, "guid": "guid-cam-a", "directshow_name": "USB Camera A", "width": 640, "height": 480, "fps": 30.0, "first_frame_ok": True},
        {"opencv_index": 1, "guid": "guid-cam-b", "directshow_name": "USB Camera B", "width": 1280, "height": 720, "fps": 30.0, "first_frame_ok": True},
    ],
    "notes": ["injected fake device inventory for test; not a physical probe"],
}


@pytest.fixture()
def ui_env(tmp_path):
    cfg_j = _cfg_with_cameras(["wrist"])
    service = JetsonService(
        cfg_j,
        host="127.0.0.1",
        port=0,
        root=tmp_path / "jetson",
        server_id="jetson-ui-test",
        runtime=DryRunRuntime(
            cfg_j,
            joystick_source=MockJoystickSource(axes={1: -30000, 5: 32767}, auto_cycle_axis=1),
            mock_allow_write=True,
        ),
    ).start_background()
    client = DistributedJetsonClient("127.0.0.1", service.port, client_id="windows-ui-test", timeout_s=3.0)
    cfg_w = _cfg_with_cameras(["external_a", "external_b"])
    host = WindowsHostRuntime(
        cfg_w,
        client,
        windows_root=tmp_path / "windows",
        device_lister=lambda: json.loads(json.dumps(FAKE_DEVICES)),
        operator="ui-tester",
        notes="ui test",
        sync_interval_s=0.3,
        sync_samples_per_round=4,
        status_interval_s=0.15,
        preview_interval_s=0.05,
    )
    host.start()
    assert _wait(lambda: host._jetson_connected, 5.0)
    assert _wait(lambda: host.state_snapshot()["cameras"]["wrist"]["started"] is True, 5.0)
    server = make_unified_server(host, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield {"base": base, "host": host, "client": client, "server": server, "tmp": tmp_path, "service": service}
    finally:
        server.stopping.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        host.stop()
        service.stop()


def test_ui_index_health_state_three_cameras_and_mjpeg(ui_env):
    base = ui_env["base"]
    status, headers, raw = _http(base, "GET", "/")
    assert status == 200 and "text/html" in headers.get("Content-Type", "")
    html = raw.decode("utf-8")
    assert "external_a" in html and "external_b" in html and "wrist" in html
    assert "/stream?camera=" in html and "/api/session/start" in html
    assert "pick_place_red_block" in html

    status, obj = _json_resp(_http(base, "GET", "/healthz"))
    assert status == 200 and obj["ok"] is True and "disabled_on_windows" in obj["motion_control"]

    # wait until local cameras and sync have fresh state
    assert _wait(lambda: _json_resp(_http(base, "GET", "/state"))[1]["cameras"]["external_b"]["stats"].get("frames_valid", 0) > 0, 5.0)
    status, state = _json_resp(_http(base, "GET", "/state"))
    assert status == 200
    assert state["schema_version"] == "nosd-unified-windows-ui/1"
    assert state["host"]["jetson_connected"] is True
    assert state["host"]["motion_control"].startswith("disabled_on_windows")
    assert state["cameras"]["external_a"]["role"] == "nominal_scene"
    assert state["cameras"]["external_b"]["role"] == "perturbed_scene"
    assert state["cameras"]["wrist"]["role"] == "shared_wrist"
    assert state["cameras"]["wrist"]["location"] == "jetson"
    assert state["cameras"]["wrist"]["timestamp_source"] == "user_space_receive"
    assert state["robot"]["state"] is not None
    assert state["joystick"] is not None
    assert state["tasks"]["task_id"] == "pick_place_red_block"
    assert "Pick up the red block" in state["tasks"]["instruction"]
    assert state["timesync"]["latest_calibration"] is not None
    assert state["recording"] == {}
    assert state["motion_endpoints"] == []

    # three MJPEG streams each deliver a real JPEG frame from their own source
    for cam in ("external_a", "external_b", "wrist"):
        status, headers, raw = _http(base, "GET", f"/stream?camera={cam}&max_frames=1", timeout=10.0)
        assert status == 200, (cam, status, raw[:200])
        assert "multipart/x-mixed-replace" in headers.get("Content-Type", "")
        assert b"--frame" in raw and b"\xff\xd8" in raw and b"\xff\xd9" in raw, cam
    status, obj = _json_resp(_http(base, "GET", "/stream?camera=nope&max_frames=1"))
    assert status == 404 and "unknown camera" in obj["error"]


def test_ui_motion_endpoints_forbidden_and_device_assignment_persisted(ui_env):
    base = ui_env["base"]
    for path in ("/api/motion/move", "/api/robot/start_move", "/api/session/move"):
        status, obj = _json_resp(_http(base, "POST", path, {"joint_targets": [1, 2, 3, 4, 5, 6], "gripper": 50}))
        assert status == 403, (path, status, obj)
        assert obj["ok"] is False and obj["error"] == "motion_disabled_on_windows"
    status, obj = _json_resp(_http(base, "POST", "/api/unknown", {}))
    assert status == 404

    status, devs = _json_resp(_http(base, "GET", "/api/devices?refresh=1"))
    assert status == 200 and devs["schema_version"] == "nosd-windows-camera-probe/1"
    assert [d["guid"] for d in devs["devices"]] == ["guid-cam-a", "guid-cam-b"]
    # snapshot records injected inventory; endpoint is a probe cache only
    status, state = _json_resp(_http(base, "GET", "/state"))
    assert state["cameras"]["external_a"]["started"] is True

    # reassign external_a by OpenCV index: server enriches GUID / expected name from device cache
    status, obj = _json_resp(
        _http(
            base,
            "POST",
            "/api/cameras/assign",
            {"role": "external_a", "device": {"windows_index": 1}, "orientation": {"rotate_deg": 180, "flip_h": True, "flip_v": False}},
        )
    )
    assert status == 200 and obj["ok"] is True, obj
    cfg = obj["assigned"]["config"]
    assert cfg["windows_index"] == 1 and cfg["windows_guid"] == "guid-cam-b" and cfg["windows_expected_name"] == "USB Camera B"
    assert cfg["rotate_deg"] == 180 and cfg["flip_h"] is True and cfg["flip_v"] is False
    # local machine-specific assignments file written on host only (gitignored *.local.json)
    local_file = ui_env["tmp"] / "windows" / "camera_assignments.local.json"
    assert local_file.is_file()
    saved = json.loads(local_file.read_text())
    assert saved["external_a"]["windows_guid"] == "guid-cam-b"
    assert saved["external_a"]["rotate_deg"] == 180
    # stream keeps running after reassignment; other role unaffected
    assert _wait(lambda: _json_resp(_http(base, "GET", "/state"))[1]["cameras"]["external_a"]["stats"].get("frames_valid", 0) > 0, 5.0)
    status, headers, raw = _http(base, "GET", "/stream?camera=external_a&max_frames=1", timeout=10.0)
    assert status == 200 and b"\xff\xd8" in raw
    status, state = _json_resp(_http(base, "GET", "/state"))
    assert state["camera_assignments"]["external_a"]["rotate_deg"] == 180
    # invalid role rejected with 400
    status, obj = _json_resp(_http(base, "POST", "/api/cameras/assign", {"role": "wrist", "device": {}}))
    assert status == 400


def test_ui_session_lifecycle_success_failure_abort_and_merge(ui_env):
    base = ui_env["base"]
    # sync now endpoint
    status, obj = _json_resp(_http(base, "POST", "/api/sync/now", {}))
    assert status == 200 and obj["ok"] is True
    assert obj["round"]["calibration"] is not None or obj["round"].get("samples", 0) >= 0
    assert _json_resp(_http(base, "GET", "/state"))[1]["timesync"]["latest_calibration"] is not None

    # invalid start is 400
    status, obj = _json_resp(_http(base, "POST", "/api/session/start", {"task_id": "", "instruction": ""}))
    assert status == 400

    status, obj = _json_resp(
        _http(
            base,
            "POST",
            "/api/session/start",
            {"task_id": "pick_place_red_block", "instruction": "Pick up the red block and place it in the tray.", "operator": "ui-tester", "notes": "ep1"},
        )
    )
    assert status == 200 and obj["ok"] is True, obj
    session = obj["session"]
    assert session["state"] == "recording" and session["task_id"] == "pick_place_red_block"
    # second start while recording -> 409
    status, obj = _json_resp(_http(base, "POST", "/api/session/start", {"task_id": "pick_place_red_block", "instruction": "x"}))
    assert status == 409
    # camera assignment refused while recording -> 409
    status, obj = _json_resp(_http(base, "POST", "/api/cameras/assign", {"role": "external_b", "device": {"windows_index": 0}}))
    assert status == 409

    time.sleep(1.0)
    status, obj = _json_resp(_http(base, "POST", "/api/session/mark_success", {"value": True, "note": "manual success"}))
    assert status == 200 and obj["ok"] is True
    status, state = _json_resp(_http(base, "GET", "/state"))
    assert state["recording"]["state"] == "recording" and state["recording"]["success_marked"] is True

    status, obj = _json_resp(_http(base, "POST", "/api/session/stop", {"aborted": False, "reason": "operator_stop"}, timeout=20.0))
    assert status == 200 and obj["ok"] is True, obj
    res = obj["result"]
    assert res["remote_error"] is None
    merge = res["merge"]
    assert merge["status"] == "completed" and merge["success"] is True and merge["valid_demonstration"] is True, merge
    status, state = _json_resp(_http(base, "GET", "/state"))
    assert state["recording"]["state"] == "stopped"
    assert state["merge"]["merge_status"] == "completed" and state["merge"]["valid_demonstration"] is True
    assert state["merge"]["pulled_files"] >= 6
    assert _wait(lambda: any(e.get("type") == "session_stopped" for e in _json_resp(_http(base, "GET", "/state"))[1]["recent_events"]), 2.0)

    # failure-marked (success=False) recording is stored but not a valid demo
    status, obj = _json_resp(_http(base, "POST", "/api/session/start", {"task_id": "pick_place_red_block", "instruction": "Pick up the red block and place it in the tray."}))
    assert status == 200
    time.sleep(0.8)
    status, obj = _json_resp(_http(base, "POST", "/api/session/mark_success", {"value": False, "note": "manual failure"}))
    assert status == 200
    status, obj = _json_resp(_http(base, "POST", "/api/session/stop", {"aborted": False, "reason": "operator_stop"}, timeout=20.0))
    assert status == 200
    merge_fail = obj["result"]["merge"]
    assert merge_fail["status"] == "completed" and merge_fail["success"] is False
    assert merge_fail["valid_demonstration"] is False, merge_fail.get("validation")

    # abort endpoint marks aborted and never valid
    status, obj = _json_resp(_http(base, "POST", "/api/session/start", {"task_id": "pick_place_red_block", "instruction": "Pick up the red block and place it in the tray."}))
    assert status == 200
    time.sleep(0.7)
    status, obj = _json_resp(_http(base, "POST", "/api/session/abort", {"reason": "ui_abort"}, timeout=20.0))
    assert status == 200
    merge_abort = obj["result"]["merge"]
    assert merge_abort["status"] == "aborted" and merge_abort["success"] is None and merge_abort["valid_demonstration"] is False
