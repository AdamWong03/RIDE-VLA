"""Application-layer four-timestamp clock synchronisation for Windows <-> Jetson.

Each exchange follows the NTP four-timestamp pattern on the client's and server's raw
monotonic clocks:

    client t1 ---- request ----> server t2 (receive)
    client t4 <--- response --- server t3 (send)

With server_clock = client_clock + offset (ignoring drift over the exchange):

    offset = ((t2 - t1) + (t3 - t4)) / 2        (symmetric-delay point estimate)
    rtt    = (t4 - t1) - (t3 - t2)
    offset bounds: [t3 - t4, t2 - t1]           (valid for any non-negative path delays)

The midpoint is a point estimate; the bounds and RTT/2 uncertainty make no assumption that
the outbound and inbound network delays are symmetric.  Multiple samples are collected,
high-RTT / inconsistent samples are filtered, a line is fitted against the local clock to
estimate drift (ppm), and periodic recalibration replaces the active mapping while the full
raw exchange log is preserved as JSONL.

All timestamps in the log are raw host monotonic nanoseconds; wall-clock values are stored
only to detect wall-clock jumps and for human-readable inspection.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from .netlink import JsonLineClient, JsonLineServer


def compute_exchange(
    t1: int, t2: int, t3: int, t4: int, *, client_id: str = "client", server_id: str = "server", seq: int = 0
) -> dict[str, Any]:
    """Compute NTP-style quantities for one four-timestamp exchange (all ns)."""
    t1, t2, t3, t4 = int(t1), int(t2), int(t3), int(t4)
    out = {
        "t1_client_mono_ns": t1,
        "t2_server_mono_ns": t2,
        "t3_server_mono_ns": t3,
        "t4_client_mono_ns": t4,
        "client_id": client_id,
        "server_id": server_id,
        "seq": int(seq),
    }
    rtt = (t4 - t1) - (t3 - t2)
    if rtt < 0:
        out.update(
            {
                "ok": False,
                "error": "negative_rtt",
                "rtt_ns": rtt,
                "offset_ns": None,
                "offset_min_ns": None,
                "offset_max_ns": None,
                "uncertainty_ns": None,
            }
        )
        return out
    offset = ((t2 - t1) + (t3 - t4)) / 2.0
    off_min = t3 - t4  # lower bound on server - client
    off_max = t2 - t1  # upper bound on server - client
    out.update(
        {
            "ok": True,
            "error": None,
            "rtt_ns": rtt,
            "offset_ns": offset,
            "offset_min_ns": int(off_min),
            "offset_max_ns": int(off_max),
            "uncertainty_ns": rtt / 2.0,
            "server_processing_ns": t3 - t2,
        }
    )
    return out


@dataclass
class ClockCalibration:
    """Linear map between client monotonic clock and server monotonic clock."""

    client_id: str
    server_id: str
    ref_client_mono_ns: int
    offset_ns: float  # server_mono - client_mono at ref_client_mono_ns
    drift_ratio: float  # d(offset)/d(client_mono); dimensionless
    drift_ppm: float
    rtt_min_ns: float
    rtt_median_ns: float
    rtt_p95_ns: float
    offset_bound_min_ns: float
    offset_bound_max_ns: float
    residual_rms_ns: float
    residual_max_ns: float
    samples_total: int
    samples_used: int
    samples_rejected: int
    rejected_reasons: list[str]
    method: str = "low_rtt_midpoint_linear_fit"
    drift_estimated: bool = True
    drift_span_ns: float = 0.0

    def client_to_server_ns(self, t_client_ns: int) -> float:
        return float(t_client_ns) + self.offset_ns + self.drift_ratio * (float(t_client_ns) - float(self.ref_client_mono_ns))

    def server_to_client_ns(self, t_server_ns: int) -> float:
        ts = float(t_server_ns)
        tc = ts - self.offset_ns
        # solve tc = ts - offset_ref - drift*(tc - ref); one correction is sufficient for ppm-level drift
        tc = ts - self.offset_ns - self.drift_ratio * (tc - float(self.ref_client_mono_ns))
        return tc

    def server_to_client_int(self, t_server_ns: int) -> int:
        return int(round(self.server_to_client_ns(t_server_ns)))

    def client_to_server_int(self, t_client_ns: int) -> int:
        return int(round(self.client_to_server_ns(t_client_ns)))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["type"] = "calibration"
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClockCalibration":
        fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in fields})


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    return float(s[n // 2]) if n % 2 else float((s[n // 2 - 1] + s[n // 2]) / 2.0)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return float(s[idx])


def fit_clock_calibration(
    samples: list[dict[str, Any]],
    *,
    low_rtt_multiplier: float = 1.5,
    low_rtt_floor_ns: float = 200_000.0,
    min_keep: int = 3,
    residual_threshold_ns: float = 2_000_000.0,
    min_drift_span_ns: float = 2_000_000_000.0,
) -> ClockCalibration:
    """Fit offset (+ drift only when the sample time span supports it) from raw exchanges.

    Steps: reject failed/negative-RTT samples; keep low-RTT samples (best available path
    delay proxy, not an assumption of symmetry); fit offset(client_time).  A linear drift
    slope is reported only when the kept samples span at least ``min_drift_span_ns``
    (default 2 s); a short single round cannot separate sub-millisecond offset noise from
    ppm-level clock drift, so in that case drift_ratio=0 and ``drift_estimated=False``
    instead of asserting a noisy ppm value.  Large-residual samples are rejected and the
    fit is repeated once.  Full raw records remain in the sync log.
    """
    rejected: list[str] = []
    valid: list[dict[str, Any]] = []
    for i, s in enumerate(samples):
        if not s.get("ok", True) or s.get("error"):
            rejected.append(f"sample[{i}]:error={s.get('error')}")
            continue
        try:
            t1 = int(s["t1_client_mono_ns"])
            t2 = int(s["t2_server_mono_ns"])
            t3 = int(s["t3_server_mono_ns"])
            t4 = int(s["t4_client_mono_ns"])
            rtt = int(s["rtt_ns"])
            offset = float(s["offset_ns"])
        except Exception as exc:
            rejected.append(f"sample[{i}]:missing_fields:{exc}")
            continue
        if rtt < 0 or not all(math.isfinite(v) for v in (offset, float(t1), float(t2), float(t3), float(t4))):
            rejected.append(f"sample[{i}]:invalid_numbers")
            continue
        valid.append(
            {
                "t1": t1,
                "t2": t2,
                "t3": t3,
                "t4": t4,
                "rtt": rtt,
                "offset": offset,
                "x": (t1 + t4) / 2.0,
            }
        )
    if not valid:
        raise ValueError("no valid time-sync samples")
    rtts = sorted(v["rtt"] for v in valid)
    rtt_min = float(rtts[0])
    rtt_threshold = max(rtt_min * float(low_rtt_multiplier), rtt_min + float(low_rtt_floor_ns))
    low = [v for v in valid if v["rtt"] <= rtt_threshold]
    if len(low) < min_keep:
        low = sorted(valid, key=lambda v: v["rtt"])[: min(len(valid), max(int(min_keep), len(low)))]
    else:
        # cap dominant cluster outlier? keep all truly low-RTT samples; mark the rest rejected
        pass
    low_ids = {id(v) for v in low}
    for idx, v in enumerate(valid):
        if id(v) not in low_ids:
            rejected.append(f"sample[{idx}]:high_rtt={v['rtt']}ns>{int(rtt_threshold)}ns")

    def _fit(points: list[dict[str, Any]]) -> tuple[float, float, float, bool]:
        n = len(points)
        xs = [p["x"] for p in points]
        ys = [p["offset"] for p in points]
        x_mean = sum(xs) / n
        y_mean = sum(ys) / n
        var = sum((x - x_mean) ** 2 for x in xs)
        span = (max(xs) - min(xs)) if n >= 2 else 0.0
        can_estimate_drift = bool(n >= 3 and var > 0 and span >= float(min_drift_span_ns))
        if can_estimate_drift:
            slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / var
        else:
            slope = 0.0
        x_ref = int(round(x_mean))
        offset_ref = y_mean + slope * (float(x_ref) - x_mean)
        return float(offset_ref), float(slope), float(x_ref), can_estimate_drift

    # outlier rejection on residuals relative to low-RTT fit
    offset_ref, slope, x_ref, drift_estimated = _fit(low)
    residuals = [p["offset"] - (offset_ref + slope * (p["x"] - x_ref)) for p in low]
    med_res = _median(residuals)
    mad = _median([abs(r - med_res) for r in residuals])
    limit = max(float(residual_threshold_ns), 6.0 * 1.4826 * mad)
    kept = [p for p, r in zip(low, residuals) if abs(r - med_res) <= limit]
    if len(kept) < max(2, min_keep) or len(kept) == len(low):
        kept = low if len(low) >= 2 else low
    else:
        kept_ids = {id(p) for p in kept}
        for idx, p in enumerate(low):
            if id(p) not in kept_ids:
                rejected.append(f"low_rtt_sample[{idx}]:residual_outlier")
    offset_ref, slope, x_ref, drift_estimated = _fit(kept)
    if len(kept) == 1:
        slope = 0.0
        drift_estimated = False
    kept_span_ns = (max(p["x"] for p in kept) - min(p["x"] for p in kept)) if len(kept) >= 2 else 0.0
    residuals_kept = [p["offset"] - (offset_ref + slope * (p["x"] - x_ref)) for p in kept]
    rms = math.sqrt(sum(r * r for r in residuals_kept) / len(residuals_kept)) if residuals_kept else 0.0
    rtt_used = [p["rtt"] for p in kept]
    bound_min = _median([float(p["t3"] - p["t4"]) for p in kept])
    bound_max = _median([float(p["t2"] - p["t1"]) for p in kept])
    # server_id / client_id from first valid sample
    first = valid[0]
    client_id = str(samples[0].get("client_id", "client")) if samples else "client"
    server_id = str(samples[0].get("server_id", "server")) if samples else "server"
    return ClockCalibration(
        client_id=client_id,
        server_id=server_id,
        ref_client_mono_ns=int(x_ref),
        offset_ns=offset_ref,
        drift_ratio=slope,
        drift_ppm=slope * 1e6,
        rtt_min_ns=min(rtt_used),
        rtt_median_ns=_median([float(v) for v in rtt_used]),
        rtt_p95_ns=_percentile([float(v) for v in rtt_used], 0.95),
        offset_bound_min_ns=bound_min,
        offset_bound_max_ns=bound_max,
        residual_rms_ns=rms,
        residual_max_ns=max((abs(r) for r in residuals_kept), default=0.0),
        samples_total=len(samples),
        samples_used=len(kept),
        samples_rejected=len(rejected),
        rejected_reasons=rejected,
        method="low_rtt_midpoint_linear_fit" if drift_estimated else "low_rtt_midpoint_offset_only",
        drift_estimated=bool(drift_estimated),
        drift_span_ns=float(kept_span_ns),
    )


def make_timesync_handler(server_id: str = "jetson"):
    """Return a JsonLineServer handler implementing the timesync request."""

    def handler(req: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        if req.get("type") != "timesync":
            return {"ok": False, "error": f"unsupported_request_type:{req.get('type')!r}"}
        t2 = int(ctx["recv_mono_ns"])
        t3 = time.monotonic_ns()
        return {
            "ok": True,
            "type": "timesync_reply",
            "server_id": server_id,
            "client_id": req.get("client_id"),
            "seq": req.get("seq"),
            "t2_mono_ns": t2,
            "t3_mono_ns": t3,
            "server_wall_ns": time.time_ns(),
        }

    return handler


class TimeSyncServer:
    """Standalone four-timestamp TCP responder (also embedded in the Jetson service)."""

    def __init__(self, host: str, port: int, *, server_id: str = "jetson", on_request=None) -> None:
        self.server = JsonLineServer(
            host, port, make_timesync_handler(server_id), name="timesync", on_request=on_request
        )
        self.host = self.server.host
        self.port = self.server.port

    def start_background(self) -> "TimeSyncServer":
        self.server.start_background()
        self.port = self.server.port
        return self

    def stop(self) -> None:
        self.server.stop()


class TimeSyncClient:
    """Collects repeated four-timestamp exchanges, logs them, and fits/recalibrates mappings."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        client_id: str = "windows",
        timeout_s: float = 1.0,
        connect_timeout_s: float = 1.5,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.client_id = str(client_id)
        self._link = JsonLineClient(
            host, port, timeout_s=timeout_s, connect_timeout_s=connect_timeout_s, client_id=client_id
        )
        self._seq = 0
        self._lock = threading.RLock()
        self.latest_calibration: Optional[ClockCalibration] = None
        self._prev_client_wall_offset_ns: Optional[int] = None
        self._prev_server_wall_offset_ns: Optional[int] = None
        self._last_round_rtt_median_ns: Optional[float] = None
        self._last_round_offset_ns: Optional[float] = None
        self.log_path: Optional[Path] = None
        self._log_lock = threading.Lock()
        self._log_file = None

    def close(self) -> None:
        self._link.close()
        with self._log_lock:
            if self._log_file is not None:
                try:
                    self._log_file.flush()
                    self._log_file.close()
                except Exception:
                    pass
                self._log_file = None

    def _open_log(self) -> None:
        if self.log_path is None:
            return
        if self._log_file is not None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log_path.open("a", encoding="utf-8")

    def _log(self, record: dict[str, Any]) -> None:
        self._open_log()
        self._log_file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._log_file.flush()

    def sample(self, *, log: bool = True) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            seq = self._seq
            t1 = time.monotonic_ns()
            client_wall_ns = time.time_ns()
            req = {
                "type": "timesync",
                "seq": seq,
                "client_id": self.client_id,
                "t1_mono_ns": t1,
                "client_wall_ns": client_wall_ns,
            }
            try:
                resp = self._link.request(req)
                t4 = time.monotonic_ns()
                if not resp.get("ok"):
                    rec = {
                        "type": "exchange",
                        "ok": False,
                        "error": resp.get("error", "server_error"),
                        "seq": seq,
                        "client_id": self.client_id,
                        "t1_client_mono_ns": t1,
                        "t4_client_mono_ns": t4,
                        "client_wall_ns": client_wall_ns,
                    }
                else:
                    rec = {
                        "type": "exchange",
                        "client_wall_ns": client_wall_ns,
                        "server_wall_ns": resp.get("server_wall_ns"),
                        **compute_exchange(
                            t1,
                            int(resp["t2_mono_ns"]),
                            int(resp["t3_mono_ns"]),
                            t4,
                            client_id=self.client_id,
                            server_id=str(resp.get("server_id", "jetson")),
                            seq=seq,
                        ),
                    }
            except Exception as exc:
                t4 = time.monotonic_ns()
                rec = {
                    "type": "exchange",
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "seq": seq,
                    "client_id": self.client_id,
                    "t1_client_mono_ns": t1,
                    "t4_client_mono_ns": t4,
                    "client_wall_ns": client_wall_ns,
                }
            if log:
                try:
                    self._log(rec)
                except Exception:
                    pass
            return rec

    def _detect_anomalies(self, rec: dict[str, Any]) -> list[dict[str, Any]]:
        anomalies: list[dict[str, Any]] = []
        if not rec.get("ok"):
            anomalies.append({"type": "anomaly", "kind": "exchange_failed", "seq": rec.get("seq"), "error": rec.get("error")})
        # wall clock jump detection on client and server (wall_ns vs mono_ns offset)
        if rec.get("ok"):
            c_off = int(rec["client_wall_ns"]) - int(rec["t1_client_mono_ns"])
            if self._prev_client_wall_offset_ns is not None:
                d = c_off - self._prev_client_wall_offset_ns
                if abs(d) > 200_000_000:
                    anomalies.append({"type": "anomaly", "kind": "client_wall_jump", "delta_ns": d, "seq": rec.get("seq")})
            self._prev_client_wall_offset_ns = c_off
            if rec.get("server_wall_ns") is not None:
                s_off = int(rec["server_wall_ns"]) - int(rec["t3_server_mono_ns"])
                if self._prev_server_wall_offset_ns is not None:
                    d = s_off - self._prev_server_wall_offset_ns
                    if abs(d) > 200_000_000:
                        anomalies.append({"type": "anomaly", "kind": "server_wall_jump", "delta_ns": d, "seq": rec.get("seq")})
                self._prev_server_wall_offset_ns = s_off
        return anomalies

    def run_round(self, samples_per_round: int = 8, sample_interval_s: float = 0.01) -> dict[str, Any]:
        with self._lock:
            exchanges: list[dict[str, Any]] = []
            anomalies: list[dict[str, Any]] = []
            for i in range(max(1, int(samples_per_round))):
                rec = self.sample(log=True)
                exchanges.append(rec)
                for a in self._detect_anomalies(rec):
                    anomalies.append(a)
                    try:
                        self._log(a)
                    except Exception:
                        pass
                if i + 1 < samples_per_round and sample_interval_s > 0:
                    time.sleep(float(sample_interval_s))
            ok_records = [r for r in exchanges if r.get("ok")]
            cal: Optional[ClockCalibration] = None
            error: Optional[str] = None
            if ok_records:
                try:
                    cal = fit_clock_calibration(exchanges)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            else:
                error = "no_valid_samples_in_round"
            round_rec: dict[str, Any] = {
                "type": "round",
                "round_mono_ns": time.monotonic_ns(),
                "samples": len(exchanges),
                "valid_samples": len(ok_records),
                "error": error,
                "anomalies": anomalies,
            }
            if cal is not None:
                # network anomaly: RTT median spike relative to previous round
                if self._last_round_rtt_median_ns is not None and cal.rtt_median_ns > max(
                    5.0 * self._last_round_rtt_median_ns, self._last_round_rtt_median_ns + 50_000_000.0
                ):
                    anomalies.append(
                        {
                            "type": "anomaly",
                            "kind": "rtt_spike",
                            "previous_median_ns": self._last_round_rtt_median_ns,
                            "current_median_ns": cal.rtt_median_ns,
                        }
                    )
                # offset shift/drift jump detection
                if self._last_round_offset_ns is not None:
                    shift = cal.offset_ns - self._last_round_offset_ns
                    if abs(shift) > 100_000_000.0:
                        anomalies.append(
                            {
                                "type": "anomaly",
                                "kind": "offset_shift",
                                "delta_ns": shift,
                                "previous_offset_ns": self._last_round_offset_ns,
                                "current_offset_ns": cal.offset_ns,
                            }
                        )
                self._last_round_rtt_median_ns = cal.rtt_median_ns
                self._last_round_offset_ns = cal.offset_ns
                self.latest_calibration = cal
                round_rec["calibration"] = cal.to_dict()
                round_rec["anomalies"] = anomalies
                try:
                    self._log(round_rec)
                except Exception:
                    pass
                for a in anomalies:
                    if a.get("kind") in ("rtt_spike", "offset_shift"):
                        try:
                            self._log(a)
                        except Exception:
                            pass
            else:
                round_rec["anomalies"] = anomalies
                try:
                    self._log(round_rec)
                except Exception:
                    pass
            return round_rec

    def run(
        self,
        *,
        duration_s: Optional[float] = None,
        rounds: Optional[int] = None,
        const_interval_s: float = 5.0,
        samples_per_round: int = 8,
        sample_interval_s: float = 0.01,
        log_path: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        if log_path is not None:
            self.log_path = Path(log_path)
        start_ns = time.monotonic_ns()
        started_wall_ns = time.time_ns()
        deadline_ns = None if duration_s is None else start_ns + int(float(duration_s) * 1e9)
        self._log(
            {
                "type": "session_start",
                "client_id": self.client_id,
                "server": f"{self.host}:{self.port}",
                "started_mono_ns": start_ns,
                "started_wall_ns": started_wall_ns,
                "parameters": {
                    "duration_s": duration_s,
                    "rounds": rounds,
                    "interval_s": const_interval_s,
                    "samples_per_round": samples_per_round,
                    "sample_interval_s": sample_interval_s,
                },
            }
        )
        round_results: list[dict[str, Any]] = []
        n = 0
        try:
            while True:
                if rounds is not None and n >= int(rounds):
                    break
                if deadline_ns is not None and time.monotonic_ns() >= deadline_ns:
                    break
                t_round = time.monotonic()
                rr = self.run_round(samples_per_round=samples_per_round, sample_interval_s=sample_interval_s)
                round_results.append(rr)
                n += 1
                if rounds is not None and n >= int(rounds):
                    break
                elapsed = time.monotonic() - t_round
                if deadline_ns is not None:
                    remaining_s = max(0.0, (deadline_ns - time.monotonic_ns()) / 1e9)
                    wait = min(max(0.0, float(const_interval_s) - elapsed), remaining_s)
                else:
                    wait = max(0.0, float(const_interval_s) - elapsed)
                if wait > 0:
                    time.sleep(wait)
        finally:
            self._log(
                {
                    "type": "session_end",
                    "ended_mono_ns": time.monotonic_ns(),
                    "ended_wall_ns": time.time_ns(),
                    "rounds": len(round_results),
                }
            )
        usable = [r["calibration"] for r in round_results if "calibration" in r]
        return {
            "rounds": len(round_results),
            "calibrations": usable,
            "last_calibration": self.latest_calibration.to_dict() if self.latest_calibration else None,
            "round_results": round_results,
            "duration_ns": time.monotonic_ns() - start_ns,
        }

    def current_calibration(self) -> Optional[ClockCalibration]:
        """Return latest calibration, taking a fresh round if none exists yet."""
        if self.latest_calibration is None:
            self.run_round()
        return self.latest_calibration
