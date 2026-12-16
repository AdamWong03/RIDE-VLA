"""Tests for Windows camera probe/source and timestamp/orientation metadata."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from real_robot.cameras import CameraFrame, CameraFrameWriter, CameraInterface, SyntheticCameraSource
from real_robot.config import CameraConfig
from real_robot.windows_camera import (
    WindowsCameraSource,
    parse_cim_camera_json,
    probe_windows_cameras,
)


class FakeCapture:
    def __init__(self, index: int, backend: str, guid: str, *, fail_open: bool = False) -> None:
        self.index = index
        self.backend = backend
        self.guid = guid
        self.opened = not fail_open
        self.released = False
        self.props = {
            cv2.CAP_PROP_FRAME_WIDTH: 320.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 240.0,
            cv2.CAP_PROP_FPS: 15.0,
            cv2.CAP_PROP_FOURCC: float(cv2.VideoWriter_fourcc(*"MJPG")),
        }
        self.set_calls = []

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.set_calls.append((prop, value))
        if prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS):
            self.props[prop] = float(value)
        if prop == cv2.CAP_PROP_FOURCC:
            self.props[prop] = float(value)
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_GUID:
            return self.guid
        return self.props.get(prop, 0.0)

    def read(self):
        if not self.opened or self.released:
            return False, None
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        img[:, :, self.index % 3] = 200
        return True, img

    def release(self):
        self.released = True
        self.opened = False


def test_parse_cim_camera_json_robustness():
    assert parse_cim_camera_json("") == []
    assert parse_cim_camera_json("null") == []
    assert parse_cim_camera_json("not json") == []
    one = parse_cim_camera_json(json.dumps({"Name": "USB Camera", "DeviceID": "USB\\VID_1\\1", "PNPClass": "Camera"}))
    assert one == [
        {
            "name": "USB Camera",
            "manufacturer": None,
            "status": None,
            "pnp_class": "Camera",
            "device_id": "USB\\VID_1\\1",
            "service": None,
            "present": None,
        }
    ]
    two = parse_cim_camera_json(json.dumps([{"Name": "A", "DeviceID": "1"}, {"Name": "B", "DeviceID": "2"}]))
    assert [d["name"] for d in two] == ["A", "B"]


def test_probe_windows_cameras_with_fake_capture_factory():
    guids = {0: "guid-0", 1: "guid-1"}

    def factory(index, backend):
        if index not in guids:
            return FakeCapture(index, backend, "x", fail_open=True)
        return FakeCapture(index, backend, guids[index])

    data = probe_windows_cameras(
        indices=[0, 1, 2],
        backend="dshow",
        capture_factory=factory,
        run_cim=False,
        test_modes=True,
    )
    assert data["backend"] == "dshow"
    assert data["is_windows"] is False  # sandbox: reported honestly, no fabricated OS
    idxs = [d["opencv_index"] for d in data["devices"]]
    assert idxs == [0, 1]
    assert data["devices"][0]["guid"] == "guid-0"
    assert data["devices"][0]["reported_width"] == 640  # initial mode request applied
    assert all(d["first_frame_ok"] for d in data["devices"])
    assert data["devices"][1]["tested_modes"]


def test_windows_camera_source_guid_match_and_user_space_timestamp():
    guids = {0: "AAA", 1: "BBB"}

    def factory(index, backend):
        return FakeCapture(index, backend, guids.get(index, "none"), fail_open=index not in guids)

    cfg = CameraConfig(
        name="external_a",
        source="windows",
        windows_guid="bbb",
        windows_index=None,
        width=640,
        height=480,
        fps=30.0,
        fourcc="MJPG",
    )
    src = WindowsCameraSource(cfg, capture_factory=factory, require_windows=False, device_enum_fn=lambda: {"ok": True, "devices": []}, directshow_names_fn=lambda: None)
    src.open()
    try:
        info = src.info()
        assert info["path_source"] == "guid_match"
        assert info["opened_index"] == 1
        assert info["width"] == 640 and info["height"] == 480
        assert info["timestamp_source"] == "user_space_receive"
        assert info["supports_device_timestamps"] is False
        img = src.read()
        assert img is not None and img.shape == (240, 320, 3)
        ts = src.last_timestamps
        assert ts["timestamp_source"] == "user_space_receive"
        assert ts["t_device_ns"] is None and ts["t_driver_ns"] is None
    finally:
        src.close()


def test_windows_camera_source_name_match_and_index_fallback():
    def factory(index, backend):
        return FakeCapture(index, backend, f"guid-{index}", fail_open=index not in (0, 1, 2))

    cfg = CameraConfig(name="external_b", source="windows", windows_expected_name="USB Camera B", width=320, height=240)
    src = WindowsCameraSource(
        cfg,
        capture_factory=factory,
        require_windows=False,
        directshow_names_fn=lambda: ["USB Camera A", "USB Camera B", "USB Camera C"],
        device_enum_fn=lambda: {"ok": True, "devices": []},
    )
    src.open()
    try:
        assert src.info()["opened_index"] == 1
        assert src.info()["path_source"] == "directshow_name_match"
        assert src.info()["windows_guid_observed"] == "guid-1"
    finally:
        src.close()

    cfg2 = CameraConfig(
        name="external_b",
        source="windows",
        windows_index=2,
        windows_device_id="USB\\VID_1234\\2",
        width=320,
        height=240,
    )
    src2 = WindowsCameraSource(
        cfg2,
        capture_factory=factory,
        require_windows=False,
        directshow_names_fn=lambda: None,
        device_enum_fn=lambda: {"ok": True, "devices": [{"device_id": "USB\\VID_1234\\2"}]},
    )
    src2.open()
    try:
        assert src2.info()["opened_index"] == 2
        assert src2.info()["path_source"] == "index_fallback_unverified"
    finally:
        src2.close()

    # device id absent from PnP inventory -> refuse index fallback
    cfg3 = CameraConfig(name="external_b", source="windows", windows_index=2, windows_device_id="USB\\MISSING", width=320, height=240)
    src3 = WindowsCameraSource(
        cfg3,
        capture_factory=factory,
        require_windows=False,
        directshow_names_fn=lambda: None,
        device_enum_fn=lambda: {"ok": True, "devices": [{"device_id": "USB\\OTHER"}]},
    )
    with pytest.raises(Exception):
        src3.open()

    # no identity at all -> refuse
    cfg4 = CameraConfig(name="external_b", source="windows")
    src4 = WindowsCameraSource(cfg4, capture_factory=factory, require_windows=False, directshow_names_fn=lambda: None, device_enum_fn=lambda: {"ok": True, "devices": []})
    with pytest.raises(Exception):
        src4.open()


def test_camera_interface_orientation_and_timestamp_fields(tmp_path):
    cfg = CameraConfig(name="external_a", source="synthetic", width=96, height=72, fps=30.0, rotate_deg=90, flip_h=True)
    src = SyntheticCameraSource(cfg)
    cam = CameraInterface(cfg, source=src)
    cam.open()
    try:
        fr = cam.read_frame()
        assert fr is not None
        # rotate 90 swaps width/height
        assert fr.image.shape == (96, 72, 3) and fr.width == 72 and fr.height == 96
        assert fr.orientation_applied == "rotate_90+flip_h"
        assert fr.t_receive_mono_ns == fr.t_capture_mono_ns
        assert fr.t_receive_wall_ns == fr.t_capture_wall_ns
        assert fr.timestamp_source == "user_space_receive"
        assert fr.t_device_ns is None and fr.t_driver_ns is None
        assert cam.info()["orientation"] == {"rotate_deg": 90, "flip_h": True, "flip_v": False}
        writer = CameraFrameWriter(tmp_path / "cam", cfg)
        writer.start()
        assert writer.submit(fr)
        st = writer.close()
        assert st["frames_written"] == 1
        rec = json.loads((tmp_path / "cam" / "frames.jsonl").read_text().splitlines()[0])
        assert rec["timestamp_source"] == "user_space_receive"
        assert rec["t_receive_mono_ns"] == rec["t_capture_mono_ns"]
        assert rec["t_device_ns"] is None and rec["t_driver_ns"] is None
        assert rec["orientation_applied"] == "rotate_90+flip_h"
        assert (tmp_path / "cam" / rec["filename"]).is_file()
    finally:
        cam.close()
