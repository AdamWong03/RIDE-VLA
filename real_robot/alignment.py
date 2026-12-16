"""Timestamp-based alignment diagnostics (never index-based frame pairing)."""

from __future__ import annotations

import bisect
import math
from typing import Any, Iterable, Sequence


def stream_stats(timestamps_ns: Sequence[int], expected_fps: float | None = None) -> dict[str, Any]:
    ts = [int(x) for x in timestamps_ns]
    if not ts:
        return {
            "count": 0,
            "duration_s": 0.0,
            "fps": 0.0,
            "median_interval_ms": None,
            "p95_interval_ms": None,
            "max_gap_ms": None,
            "gaps_over_threshold": 0,
            "non_monotonic": 0,
        }
    non_mono = sum(1 for i in range(1, len(ts)) if ts[i] <= ts[i - 1])
    intervals_ms = sorted((ts[i] - ts[i - 1]) / 1e6 for i in range(1, len(ts)) if ts[i] > ts[i - 1])
    duration_s = (ts[-1] - ts[0]) / 1e9 if len(ts) > 1 else 0.0
    fps = (len(ts) - 1) / duration_s if duration_s > 0 else 0.0
    med = intervals_ms[len(intervals_ms) // 2] if intervals_ms else None
    p95 = None
    if intervals_ms:
        idx = min(len(intervals_ms) - 1, max(0, math.ceil(0.95 * len(intervals_ms)) - 1))
        p95 = intervals_ms[idx]
    max_gap = max(intervals_ms) if intervals_ms else 0.0
    threshold_ms = (1000.0 / expected_fps) * 2.0 if expected_fps else None
    gaps = sum(1 for v in intervals_ms if threshold_ms is not None and v > threshold_ms)
    return {
        "count": len(ts),
        "duration_s": duration_s,
        "fps": fps,
        "median_interval_ms": med,
        "p95_interval_ms": p95,
        "max_gap_ms": max_gap,
        "gaps_over_threshold": gaps,
        "non_monotonic": non_mono,
        "gap_threshold_ms": threshold_ms,
    }


def nearest_offsets_ms(
    a_ns: Sequence[int], b_ns: Sequence[int], *, max_pair_delta_ms: float | None = None
) -> dict[str, Any]:
    """For each timestamp in A, find the nearest timestamp in B (by time, bisect based).

    Every A timestamp is paired with its nearest B timestamp by absolute time difference
    (never by list index); ``max_pair_delta_ms`` optionally rejects distant matches.
    ``overlap_start_ns`` / ``overlap_end_ns`` describe the common time range.
    """
    a = sorted(int(x) for x in a_ns)
    b = sorted(int(x) for x in b_ns)
    if not a or not b:
        return {
            "count": 0,
            "paired": 0,
            "median_abs_ms": None,
            "p95_abs_ms": None,
            "max_abs_ms": None,
            "median_signed_ms": None,
            "overlap_start_ns": None,
            "overlap_end_ns": None,
            "max_pair_delta_ms": max_pair_delta_ms,
        }
    deltas_ns: list[int] = []
    b_min, b_max = b[0], b[-1]
    for t in a:
        idx = bisect.bisect_left(b, t)
        candidates = []
        if idx < len(b):
            candidates.append(b[idx] - t)
        if idx > 0:
            candidates.append(b[idx - 1] - t)
        delta = min(candidates, key=abs)
        if max_pair_delta_ms is not None and abs(delta) / 1e6 > max_pair_delta_ms:
            continue
        deltas_ns.append(delta)
    if not deltas_ns:
        return {
            "count": len(a),
            "paired": 0,
            "median_abs_ms": None,
            "p95_abs_ms": None,
            "max_abs_ms": None,
            "median_signed_ms": None,
            "overlap_start_ns": max(min(a), b_min),
            "overlap_end_ns": min(max(a), b_max),
            "max_pair_delta_ms": max_pair_delta_ms,
        }
    abs_ms = sorted(abs(d) / 1e6 for d in deltas_ns)
    signed_ms = sorted(d / 1e6 for d in deltas_ns)
    p95_idx = min(len(abs_ms) - 1, max(0, math.ceil(0.95 * len(abs_ms)) - 1))
    return {
        "count": len(a),
        "paired": len(deltas_ns),
        "median_abs_ms": abs_ms[len(abs_ms) // 2],
        "p95_abs_ms": abs_ms[p95_idx],
        "max_abs_ms": abs_ms[-1],
        "median_signed_ms": signed_ms[len(signed_ms) // 2],
        "overlap_start_ns": max(min(a), b_min),
        "overlap_end_ns": min(max(a), b_max),
        "max_pair_delta_ms": max_pair_delta_ms,
    }


def pair_by_nearest_time(
    a_records: Sequence[dict[str, Any]],
    b_records: Sequence[dict[str, Any]],
    *,
    time_key_a: str = "t_capture_mono_ns",
    time_key_b: str = "t_capture_mono_ns",
    max_delta_ms: float | None = None,
) -> list[dict[str, Any]]:
    """Return nearest-time pairs (a, b, delta_ms) using timestamps only."""
    b_sorted = sorted(b_records, key=lambda r: int(r[time_key_b]))
    b_times = [int(r[time_key_b]) for r in b_sorted]
    out: list[dict[str, Any]] = []
    if not b_times:
        return out
    for a in sorted(a_records, key=lambda r: int(r[time_key_a])):
        t = int(a[time_key_a])
        idx = bisect.bisect_left(b_times, t)
        best_i = None
        best_delta = None
        for j in (idx - 1, idx):
            if 0 <= j < len(b_times):
                d = b_times[j] - t
                if best_delta is None or abs(d) < abs(best_delta):
                    best_delta = d
                    best_i = j
        if best_i is None:
            continue
        if max_delta_ms is not None and abs(best_delta) / 1e6 > max_delta_ms:
            continue
        out.append({"a": a, "b": b_sorted[best_i], "delta_ms": best_delta / 1e6})
    return out
