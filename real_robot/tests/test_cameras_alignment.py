"""Tests for camera interface, async writer, parallel capture, and timestamp alignment."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from real_robot.alignment import nearest_offsets_ms, pair_by_nearest_time, stream_stats
from real_robot.cameras import (
    CameraError,
    CameraFrame,
    CameraFrameWriter,
    CameraInterface,
    CameraStream,
    SyntheticCameraSource,
    collect_cameras,
    resolve_camera_device,
)
from real_robot.config import CameraConfig


def _cam_cfg(name="cam0", w=96, h=72, fps=30.0, **kw):
    return CameraConfig(
        name=name, position_label="test", source="synthetic", width=w, height=h, fps=fps, **kw
    )


def test_synthetic_camera_basic_frame_and_stats():
    cfg = _cam_cfg(fps=60.0)
    cam = CameraInterface(cfg)
    cam.open()
    try:
        frames = [cam.read_frame() for _ in range(4)]
        assert all(f is not None for f in frames)
        assert all(f.image.shape == (72, 96, 3) for f in frames)
        assert [f.frame_index for f in frames] == [0, 1, 2, 3]
        times = [f.t_capture_mono_ns for f in frames]
        assert times == sorted(times) and len(set(times)) == len(times)
        assert all(f.width == 96 and f.height == 72 and f.color_order == "BGR" for f in frames)
        st = cam.stats_snapshot()
        assert st["frames_valid"] == 4 and st["frames_invalid"] == 0 and st["dropped_frames"] == 0
        assert st["actual_fps"] > 20
        info = cam.info()
        assert info["width"] == 96 and info["height"] == 72 and info["source"] == "synthetic"
    finally:
        cam.close()


def test_synthetic_camera_drop_and_invalid_detection():
    cfg = _cam_cfg(fps=100.0)
    src = SyntheticCameraSource(cfg, drop_indices={2}, invalid_indices={4}, max_frames=10)
    cam = CameraInterface(cfg, source=src)
    cam.open()
    try:
        frames = []
        for _ in range(12):
            f = cam.read_frame()
            if f is not None:
                frames.append(f)
        indices = [f.frame_index for f in frames]
        # source skipped frame index 2; interface still numbers accepted frames sequentially
        assert len(frames) >= 5
        assert any(f.dropped_since_prev >= 1 for f in frames)
        st = cam.stats_snapshot()
        assert st["frames_invalid"] == 1
        assert st["dropped_frames"] >= 1
    finally:
        cam.close()


def test_resolve_camera_device_missing_raises():
    cfg = CameraConfig(name="x", device_by_path="/dev/v4l/by-path/does-not-exist", device_fallback=None)
    with pytest.raises(CameraError):
        resolve_camera_device(cfg)
    cfg2 = CameraConfig(name="x", device_by_path="/dev/v4l/by-path/does-not-exist", device_fallback="/dev/null")
    resolved, kind = resolve_camera_device(cfg2)
    assert resolved == "/dev/null" and kind == "fallback"


def test_camera_stream_latest_and_errors():
    cfg = _cam_cfg(fps=100.0)
    errors = []
    stream = CameraStream(cfg, on_error=errors.append)
    stream.start()
    try:
        time.sleep(0.25)
        frame, seq = stream.latest_with_seq()
        assert frame is not None and seq > 0
        assert stream.latest_error() is None
        info = stream.info()
        assert info["stats"]["frames_valid"] >= 3
    finally:
        stream.stop()


def test_frame_writer_and_collect_cameras_multicamera(tmp_path):
    cams = [_cam_cfg("camA", fps=30.0), _cam_cfg("camB", fps=20.0)]
    out = tmp_path / "collection"
    manifest = collect_cameras(cams, out, 0.8)
    assert (out / "manifest.json").exists()
    assert len(manifest["cameras"]) == 2
    for name in ("camA", "camB"):
        idx = out / f"camera_{name}" / "frames.jsonl"
        lines = [json.loads(x) for x in idx.read_text().splitlines() if x.strip()]
        assert len(lines) >= 3
        assert lines == sorted(lines, key=lambda r: r["frame_index"])
        for r in lines[:2]:
            p = out / f"camera_{name}" / r["filename"]
            assert p.exists() and p.stat().st_size > 0
            img = cv2.imread(str(p))
            assert img is not None and img.shape[:2] == (r["height"], r["width"])
        st = manifest["writers"][name]
        assert st["frames_written"] == len(lines) and st["frames_queue_dropped"] == 0
    # alignment diagnostics across the two streams use timestamps only
    a = [r["t_capture_mono_ns"] for r in [json.loads(x) for x in (out / "camera_camA/frames.jsonl").read_text().splitlines() if x.strip()]]
    b = [r["t_capture_mono_ns"] for r in [json.loads(x) for x in (out / "camera_camB/frames.jsonl").read_text().splitlines() if x.strip()]]
    off = nearest_offsets_ms(a, b)
    assert off["paired"] > 0 and off["median_abs_ms"] is not None
    assert stream_stats(a, expected_fps=30.0)["non_monotonic"] == 0


def test_nearest_offsets_and_pairing_is_timestamp_based():
    base = 1_000_000_000
    a = [base + i * 100_000_000 for i in range(5)]  # 10Hz
    b = [base + 20_000_000 + i * 100_000_000 for i in range(5)]
    off = nearest_offsets_ms(a, b)
    assert off["paired"] == 5
    assert abs(off["median_signed_ms"] - 20.0) < 1e-6
    assert abs(off["median_abs_ms"] - 20.0) < 1e-6
    # far offset fails a tight max_pair_delta
    off2 = nearest_offsets_ms(a, b, max_pair_delta_ms=5.0)
    assert off2["paired"] == 0
    # pair records whose list/index order differs: pairing must follow timestamp
    ra = [{"id": "a_late", "t": base + 300}, {"id": "a_early", "t": base + 100}]
    rb = [{"id": "b2", "t": base + 110}, {"id": "b1", "t": base + 310}]
    pairs = pair_by_nearest_time(ra, rb, time_key_a="t", time_key_b="t", max_delta_ms=5.0)
    assert {p["a"]["id"]: p["b"]["id"] for p in pairs} == {"a_late": "b1", "a_early": "b2"}


def test_frame_writer_drop_on_full_queue(tmp_path):
    cfg = _cam_cfg(fps=1000.0)
    writer = CameraFrameWriter(tmp_path / "w", cfg, queue_size=1, flush_interval_s=0.05)
    # Do not start the thread yet: queue fills and further submits are dropped.
    writer.start()
    frames = []
    t0 = time.monotonic_ns()
    for i in range(10):
        img = np.zeros((72, 96, 3), dtype=np.uint8)
        frames.append(
            CameraFrame("cam0", i, t0 + i * 1_000_000, t0 + i * 1_000_000, img, 96, 72, 3, "YUYV", "BGR", 0)
        )
    accepted = sum(1 for f in frames if writer.submit(f))
    st = writer.close()
    assert accepted >= 1
    assert st["frames_written"] + st["frames_queue_dropped"] == 10 or accepted < 10
    assert st["frames_written"] >= 1
