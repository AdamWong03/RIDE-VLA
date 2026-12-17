#!/usr/bin/env python3
"""Summarize actual control-cycle and communication timing from a recorded episode.

Read-only offline analysis of existing `robot_state.jsonl`, `actions.jsonl` and
`events.jsonl` (no hardware access, no new robot commands).  Useful for on-site
acceptance measurements: state read latency, observed state/action cadence, dispatch
call durations, dispatch-to-feedback latency and latched stop events.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Optional


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _stats_ms(values_ns: Iterable[float]) -> Optional[dict[str, float]]:
    vals = sorted(float(v) / 1e6 for v in values_ns if v is not None and math.isfinite(float(v)))
    if not vals:
        return None
    n = len(vals)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    return {
        "count": n,
        "min_ms": round(vals[0], 3),
        "median_ms": round(vals[n // 2], 3),
        "p95_ms": round(vals[p95_idx], 3),
        "max_ms": round(vals[-1], 3),
        "mean_ms": round(sum(vals) / n, 3),
    }


def _stats_plain(values: Iterable[float], name: str = "value") -> Optional[dict[str, float]]:
    vals = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not vals:
        return None
    n = len(vals)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    return {
        "count": n,
        "min_ms": round(vals[0], 3),
        "median_ms": round(vals[n // 2], 3),
        "p95_ms": round(vals[p95_idx], 3),
        "max_ms": round(vals[-1], 3),
        "mean_ms": round(sum(vals) / n, 3),
    }


def _diffs_ns(times: list[int]) -> list[int]:
    return [b - a for a, b in zip(times, times[1:]) if isinstance(a, int) and isinstance(b, int) and b > a]


def summarize_episode(episode_dir: str | Path) -> dict[str, Any]:
    ep = Path(episode_dir)
    meta_path = ep / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    states = _read_jsonl(ep / "robot_state.jsonl")
    actions = _read_jsonl(ep / "actions.jsonl")
    events = _read_jsonl(ep / "events.jsonl")

    state_times = [int(s["t_mono_ns"]) for s in states if isinstance(s.get("t_mono_ns"), int)]
    state_span_s = ((max(state_times) - min(state_times)) / 1e9) if len(state_times) >= 2 else 0.0
    state_read_latency = [
        float(s["read_latency_ms"]) for s in states if isinstance(s.get("read_latency_ms"), (int, float))
    ]

    action_request_times = [int(a["t_request_mono_ns"]) for a in actions if isinstance(a.get("t_request_mono_ns"), int)]
    action_span_s = (
        (max(action_request_times) - min(action_request_times)) / 1e9 if len(action_request_times) >= 2 else 0.0
    )
    dispatched = [a for a in actions if a.get("dispatched")]

    send_angles_ns: list[int] = []
    set_gripper_ns: list[int] = []
    dispatch_total_ns: list[int] = []
    request_to_dispatch_ns: list[int] = []
    dispatch_to_feedback_ns: list[int] = []
    request_to_feedback_ns: list[int] = []
    for a in dispatched:
        trace = a.get("dispatch_trace") or {}
        for call in trace.get("calls") or []:
            started = call.get("started_mono_ns")
            completed = call.get("completed_mono_ns")
            if not (isinstance(started, int) and isinstance(completed, int) and completed >= started):
                continue
            if call.get("method") == "send_angles":
                send_angles_ns.append(completed - started)
            elif call.get("method") == "set_gripper_value":
                set_gripper_ns.append(completed - started)
        ds = a.get("dispatch_started_mono_ns")
        dc = a.get("dispatch_completed_mono_ns")
        if isinstance(ds, int) and isinstance(dc, int) and dc >= ds:
            dispatch_total_ns.append(dc - ds)
        req = a.get("t_request_mono_ns")
        if isinstance(req, int) and isinstance(dc, int) and dc >= req:
            request_to_dispatch_ns.append(dc - req)
        fb = a.get("feedback_t_mono_ns")
        if isinstance(fb, int) and isinstance(dc, int) and fb >= dc:
            dispatch_to_feedback_ns.append(fb - dc)
        if isinstance(req, int) and isinstance(fb, int) and fb >= req:
            request_to_feedback_ns.append(fb - req)

    stop_events = []
    for ev in events:
        if ev.get("type") != "safety_stop":
            continue
        stop_result = ev.get("stop_result") or {}
        trace = stop_result.get("backend_trace") if isinstance(stop_result, dict) else None
        stop_ms = None
        if isinstance(trace, dict):
            st, ct = trace.get("started_mono_ns"), trace.get("completed_mono_ns")
            if isinstance(st, int) and isinstance(ct, int) and ct >= st:
                stop_ms = round((ct - st) / 1e6, 3)
        stop_events.append(
            {
                "t_mono_ns": ev.get("t_mono_ns"),
                "reason": ev.get("reason"),
                "fault": ev.get("fault"),
                "backend_stop_called": ev.get("backend_stop_called", stop_result.get("backend_stop_called")),
                "dry_run": ev.get("dry_run", stop_result.get("dry_run")),
                "error": ev.get("error", stop_result.get("error")),
                "backend_stop_call_ms": stop_ms,
            }
        )

    return {
        "episode_dir": str(ep),
        "meta": {
            "episode_id": meta.get("episode_id"),
            "task_id": meta.get("task_id"),
            "instruction": meta.get("instruction"),
            "status": meta.get("status"),
            "success": meta.get("success"),
            "dry_run": meta.get("dry_run"),
            "write_enabled": meta.get("write_enabled"),
            "config_version": meta.get("config_version"),
            "duration_s": meta.get("duration_s"),
        },
        "counts": {
            "state_samples": len(states),
            "action_requests": len(actions),
            "actions_dispatched": len(dispatched),
            "actions_rejected": sum(1 for a in actions if not a.get("accepted")),
            "safety_stop_events": len(stop_events),
        },
        "state_read": {
            "observed_hz": round((len(state_times) - 1) / state_span_s, 3) if state_span_s > 0 else None,
            "interval_ms": _stats_ms(_diffs_ns(state_times)),
            "read_latency_ms": _stats_plain(state_read_latency),
        },
        "action_cycle": {
            "observed_hz": round((len(action_request_times) - 1) / action_span_s, 3) if action_span_s > 0 else None,
            "request_interval_ms": _stats_ms(_diffs_ns(action_request_times)),
            "request_to_dispatch_complete_ms": _stats_ms(request_to_dispatch_ns),
            "dispatch_complete_to_feedback_state_ms": _stats_ms(dispatch_to_feedback_ns),
            "request_to_feedback_state_ms": _stats_ms(request_to_feedback_ns),
        },
        "dispatch_calls": {
            "send_angles_ms": _stats_ms(send_angles_ns),
            "set_gripper_value_ms": _stats_ms(set_gripper_ns),
            "dispatch_total_ms": _stats_ms(dispatch_total_ns),
        },
        "safety_stop_events": stop_events,
        "note": (
            "All durations are host monotonic timestamps around SDK call returns, not hardware "
            "exposure or actuator completion times. Feedback state timestamp is taken after the "
            "controlled readback queries complete."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("episode_dir")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    out = summarize_episode(args.episode_dir)
    text = json.dumps(out, ensure_ascii=False, indent=2)
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
