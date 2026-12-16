"""Tests for four-timestamp TimeSync math, calibration fitting, logging and anomaly detection."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from real_robot.timesync import (
    ClockCalibration,
    TimeSyncClient,
    TimeSyncServer,
    compute_exchange,
    fit_clock_calibration,
)


def test_compute_exchange_asymmetric_delay_bounds_and_rtt():
    # true offset: server clock = client clock + 5_000_000_000 ns
    true_offset = 5_000_000_000
    t1 = 1_000_000_000
    d_out = 2_000_000  # 2 ms
    d_in = 8_000_000  # 8 ms
    processing = 100_000  # 0.1 ms
    t2 = t1 + d_out + true_offset
    t3 = t2 + processing
    t4 = t1 + d_out + processing + d_in
    ex = compute_exchange(t1, t2, t3, t4, client_id="windows", server_id="jetson", seq=7)
    assert ex["ok"] is True and ex["error"] is None
    assert ex["rtt_ns"] == d_out + d_in
    assert ex["offset_min_ns"] == t3 - t4
    assert ex["offset_max_ns"] == t2 - t1
    assert ex["offset_min_ns"] <= true_offset <= ex["offset_max_ns"]
    assert ex["offset_ns"] == pytest.approx(((t2 - t1) + (t3 - t4)) / 2.0)
    assert ex["uncertainty_ns"] == pytest.approx((d_out + d_in) / 2.0)
    bad = compute_exchange(0, 10, 100, 20)
    assert bad["ok"] is False and bad["error"] == "negative_rtt"


def test_fit_clock_calibration_drift_low_rtt_filter_and_mapping_roundtrip():
    true_offset0 = 3_000_000_000.0
    drift = 2.5e-6  # 2.5 ppm
    ref = 10_000_000_000
    samples = []
    for i in range(30):
        t1 = ref + i * 1_000_000_000
        client_mid = t1 + 500_000
        true_offset = true_offset0 + drift * (client_mid - ref)
        d_out = 500_000 + (i % 3) * 100_000
        d_in = 600_000 + (i % 4) * 100_000
        processing = 50_000
        # a few high-RTT outlier samples
        if i in (7, 19):
            d_out += 50_000_000
            d_in += 40_000_000
        t2 = t1 + d_out + true_offset
        t3 = t2 + processing
        t4 = t1 + d_out + processing + d_in
        ex = compute_exchange(t1, int(t2), int(t3), int(t4), client_id="windows", server_id="jetson", seq=i)
        samples.append(ex)
    # add one failed exchange
    samples.append({"ok": False, "error": "timeout", "t1_client_mono_ns": 0})
    cal = fit_clock_calibration(samples)
    assert cal.samples_total == 31
    assert cal.samples_used >= 20
    assert cal.samples_rejected >= 3
    assert any("high_rtt" in r for r in cal.rejected_reasons)
    # midpoint is biased by delay asymmetry (~50-100us), but drift and bounds should recover true values
    assert cal.drift_ppm == pytest.approx(2.5, rel=0.05, abs=0.4)
    err_offset = abs(cal.offset_ns - true_offset0)
    assert err_offset < 2_000_000  # < 2 ms (midpoint asymmetry + noise)
    boundary_margin = (cal.offset_bound_max_ns - cal.offset_bound_min_ns) / 2
    assert boundary_margin > 0
    # mapping roundtrip near calibration reference is consistent in both directions
    t_client = cal.ref_client_mono_ns + 5_000_000_000
    t_server = cal.client_to_server_ns(t_client)
    back = cal.server_to_client_ns(int(round(t_server)))
    assert abs(back - t_client) < 500.0
    # and server_to_client inverts the fitted line at least as accurately as 1 us
    cal0 = ClockCalibration.from_dict(cal.to_dict())
    assert cal0.server_to_client_int(cal0.client_to_server_int(t_client)) == pytest.approx(t_client, abs=500)


def test_fit_with_single_sample_and_constant_channel():
    ex = compute_exchange(1000, 1100, 1200, 2500)
    cal = fit_clock_calibration([ex])
    assert cal.samples_used == 1 and cal.drift_ratio == 0.0
    assert cal.drift_estimated is False and cal.drift_ppm == 0.0
    assert cal.client_to_server_int(5000) == 5000 + round(cal.offset_ns)


def test_short_span_round_does_not_fabricate_ppm_drift():
    # 8 samples ~80 ms apart: offset noise of <1 ms must not be reported as hundreds of ppm drift
    samples = []
    for i in range(8):
        t1 = 5_000_000_000 + i * 10_000_000
        off = 7_000_000_000 + (300_000 if i % 2 else -300_000)
        t2 = t1 + 2_000_000 + off       # outbound delay 2 ms
        t3 = t2 + 100_000               # server processing 0.1 ms
        t4 = t1 + 4_100_000             # symmetric: inbound delay 2 ms -> midpoint unbiased
        samples.append(compute_exchange(t1, int(t2), int(t3), int(t4), seq=i))
    cal = fit_clock_calibration(samples)
    assert cal.drift_estimated is False
    assert cal.drift_ratio == 0.0 and cal.drift_ppm == 0.0
    assert cal.drift_span_ns < 2_000_000_000
    assert cal.method == "low_rtt_midpoint_offset_only"
    assert abs(cal.offset_ns - 7_000_000_000) < 1_000_000


def test_timesync_client_server_full_log_and_anomalies(tmp_path):
    server = TimeSyncServer("127.0.0.1", 0, server_id="jetson-test").start_background()
    log_path = tmp_path / "timesync.jsonl"
    client = TimeSyncClient("127.0.0.1", server.port, client_id="windows-test", timeout_s=1.0)
    try:
        res = client.run(rounds=2, const_interval_s=0.01, samples_per_round=5, sample_interval_s=0.001, log_path=log_path)
        assert res["rounds"] == 2 and res["last_calibration"] is not None
        cal = client.latest_calibration
        assert cal is not None
        # same host loopback: offset is small, RTT is low, drift finite
        assert abs(cal.offset_ns) < 20_000_000
        assert cal.rtt_median_ns >= 0 and cal.rtt_median_ns < 100_000_000
        records = [json.loads(x) for x in log_path.read_text().splitlines() if x.strip()]
        kinds = [r.get("type") for r in records]
        assert kinds.count("session_start") == 1 and kinds.count("session_end") == 1
        assert kinds.count("round") == 2
        exchanges = [r for r in records if r.get("type") == "exchange"]
        assert len(exchanges) == 10
        for ex in exchanges:
            assert ex["ok"] and all(k in ex for k in ("t1_client_mono_ns", "t2_server_mono_ns", "t3_server_mono_ns", "t4_client_mono_ns", "rtt_ns", "offset_ns", "offset_min_ns", "offset_max_ns", "uncertainty_ns"))
        # offset shift anomaly detection
        client._last_round_rtt_median_ns = cal.rtt_median_ns  # avoid unrelated rtt spike
        client._last_round_offset_ns = cal.offset_ns - 200_000_000.0
        rr = client.run_round(samples_per_round=3, sample_interval_s=0.001)
        kinds_a = [a.get("kind") for a in rr.get("anomalies", [])]
        assert "offset_shift" in kinds_a
        # wall clock jump detection (client side)
        client._prev_client_wall_offset_ns = 0
        fake = {
            "type": "exchange",
            "ok": True,
            "seq": 999,
            "client_wall_ns": 500_000_000,
            "t1_client_mono_ns": 100,
            "server_wall_ns": 500_000_100,
            "t3_server_mono_ns": 100,
        }
        anomalies = client._detect_anomalies(fake)
        assert any(a["kind"] == "client_wall_jump" for a in anomalies)
        assert any(a["kind"] == "server_wall_jump" for a in anomalies)
        # failed exchange is logged as failed and flagged by anomaly detector
        client2 = TimeSyncClient("127.0.0.1", server.port, client_id="windows-test", timeout_s=0.2)
        try:
            bad = {"type": "exchange", "ok": False, "error": "timeout", "seq": 1}
            assert any(a["kind"] == "exchange_failed" for a in client2._detect_anomalies(bad))
        finally:
            client2.close()
    finally:
        client.close()
        server.stop()
