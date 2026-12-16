"""Command-line entry points for the NOSD real-robot acquisition stack.

All commands are read-only or dry-run with respect to the robot.  No command in this phase
opens a real-hardware write path.
"""

from __future__ import annotations

import argparse
import json
import select
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from .alignment import nearest_offsets_ms, stream_stats
from .cameras import CameraInterface, CameraError, collect_cameras
from .config import AppConfig, ValidatorConfig, load_config, mock_config
from .joystick import JoystickMapper, LinuxJoystick, MockJoystickSource, probe_joystick
from .robot import RobotInterface
from .runtime import DryRunRuntime
from .ui import make_server, serve_ui
from .validator import DatasetValidator


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _load_cfg(args: argparse.Namespace, *, mock_cameras: int = 1, mock_frame_size: tuple[int, int] = (320, 240)) -> AppConfig:
    if getattr(args, "mock", False):
        cfg = mock_config(num_cameras=mock_cameras, frame_size=mock_frame_size)
    else:
        if not getattr(args, "config", None):
            raise SystemExit("--config is required unless --mock is used")
        cfg = load_config(args.config)
    if getattr(args, "episodes_dir", None):
        cfg.recorder.episodes_dir = str(args.episodes_dir)
    return cfg


def cmd_robot_state(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    robot: Optional[RobotInterface] = None
    try:
        robot = RobotInterface.from_config(cfg)
        samples = max(1, int(args.samples))
        for i in range(samples):
            try:
                state = robot.read_state()
                print(json.dumps({"sample": i, **state.to_dict()}, ensure_ascii=False))
            except Exception as exc:
                print(json.dumps({"sample": i, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
                if i == 0 and not getattr(args, "continue_on_error", False):
                    return 2
            if i + 1 < samples:
                time.sleep(max(0.0, float(args.interval)))
        return 0
    finally:
        if robot is not None:
            robot.close()


def cmd_camera_preview(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    if not cfg.cameras:
        raise SystemExit("no cameras configured")
    cam_cfg = cfg.camera_by_name(args.camera) if getattr(args, "camera", None) else cfg.cameras[0]
    use_window = bool(getattr(args, "window", False))
    max_frames = int(args.max_frames) if getattr(args, "max_frames", None) else None
    seconds = float(args.seconds) if getattr(args, "seconds", None) else None
    import cv2

    cam = CameraInterface(cam_cfg)
    cam.open()
    info = cam.info()
    deadline = time.monotonic() + seconds if seconds is not None else None
    frames = 0
    last_img = None
    first_mono = None
    last_mono = None
    try:
        while True:
            if max_frames is not None and frames >= max_frames:
                break
            if deadline is not None and time.monotonic() >= deadline:
                break
            if use_window and not (cv2.getWindowProperty("camera-preview", cv2.WND_PROP_VISIBLE) >= 0):
                break
            frame = cam.read_frame()
            if frame is None:
                continue
            frames += 1
            last_img = frame.image
            if first_mono is None:
                first_mono = frame.t_capture_mono_ns
            last_mono = frame.t_capture_mono_ns
            if use_window:
                cv2.imshow("camera-preview", frame.image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if use_window:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        cam.close()
    if args.snapshot and last_img is not None:
        Path(args.snapshot).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.snapshot), last_img)
    stats = cam.stats_snapshot()
    out = {
        "camera": cam_cfg.name,
        "info": info,
        "frames_displayed": frames,
        "elapsed_s": ((last_mono - first_mono) / 1e9) if first_mono and last_mono else 0.0,
        "stats": stats,
        "snapshot": args.snapshot if args.snapshot and last_img is not None else None,
        "note": "raw frame (no rotation/resize); display-only preview" if use_window else "headless capture check",
    }
    print(_dump(out))
    return 0 if frames > 0 else 1


def _read_frame_records(path: Path) -> dict[str, list[int]]:
    """Read timestamps from a frames.jsonl or an episode/collection directory."""
    streams: dict[str, list[int]] = {}
    candidates: list[Path] = []
    if path.is_file():
        candidates.append(path)
    elif path.is_dir():
        if (path / "manifest.json").exists():
            for cam_file in sorted(path.glob("camera_*/frames.jsonl")):
                candidates.append(cam_file)
        else:
            for cam_file in sorted(path.glob("camera_*/frames.jsonl")):
                candidates.append(cam_file)
            if not candidates and (path / "frames.jsonl").exists():
                candidates.append(path / "frames.jsonl")
    for f in candidates:
        times: list[int] = []
        with f.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    t = rec.get("t_capture_mono_ns")
                    if isinstance(t, int):
                        times.append(t)
                except Exception:
                    continue
        label = f.parent.name if f.name == "frames.jsonl" else f.stem
        if label.startswith("camera_"):
            label = label[len("camera_") :]
        if label in streams:
            label = f"{label}_{f.parent.parent.name}"
        streams[label] = sorted(times)
    return streams


def cmd_camera_diagnose(args: argparse.Namespace) -> int:
    streams: dict[str, list[int]] = {}
    for p in args.path:
        streams.update(_read_frame_records(Path(p)))
    if not streams:
        print("no frames.jsonl records found", file=sys.stderr)
        return 2
    per_stream = {name: stream_stats(ts, expected_fps=float(args.expected_fps)) for name, ts in streams.items()}
    pairs: dict[str, Any] = {}
    names = sorted(streams)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs[f"{names[i]}__{names[j]}"] = nearest_offsets_ms(streams[names[i]], streams[names[j]])
    out = {
        "streams": per_stream,
        "pairs": pairs,
        "threshold_ms": float(args.threshold_ms),
        "within_threshold": all(
            (pm.get("median_abs_ms") is None or pm["median_abs_ms"] <= float(args.threshold_ms))
            for pm in pairs.values()
        )
        if pairs
        else None,
        "note": "alignment uses nearest timestamps, never frame indices",
    }
    print(_dump(out))
    if args.report_json:
        Path(args.report_json).write_text(_dump(out), encoding="utf-8")
    return 0


def cmd_camera_collect(args: argparse.Namespace) -> int:
    if args.mock:
        cfg = _load_cfg(args, mock_cameras=int(args.mock), mock_frame_size=(320, 240))
    else:
        cfg = _load_cfg(args)
    cams = [cfg.camera_by_name(n) for n in args.camera] if args.camera else list(cfg.cameras)
    if not cams:
        raise SystemExit("no cameras selected")
    manifest = collect_cameras(cams, args.out, float(args.seconds))
    print(_dump({k: v for k, v in manifest.items() if k != "cameras"}))
    print(_dump({"cameras": manifest.get("cameras", [])}))
    return 0


def cmd_joystick_probe(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    mapping = JoystickMapper(cfg.joystick).describe()
    if getattr(args, "mock", False):
        src = MockJoystickSource()
        snap = src.snapshot()
        intent = JoystickMapper(cfg.joystick).compute(
            snap,
            gripper_open_value=cfg.teleop.gripper_open_value,
            gripper_close_value=cfg.teleop.gripper_close_value,
        )
        out = {
            "device": "mock",
            "device_name": "MockJoystick",
            "snapshot": snap.to_dict(),
            "intent": intent.to_dict(),
            "mapping": mapping,
        }
        print(_dump(out))
        return 0
    probe = probe_joystick(cfg.joystick.device, float(args.seconds), print_events=bool(args.print_events))
    snap_dict = probe["snapshot"]
    # reconstruct snapshot for intent preview
    from .joystick import JoystickSnapshot

    snap = JoystickSnapshot(
        connected=bool(snap_dict.get("connected")),
        device=str(snap_dict.get("device")),
        axes={int(k): int(v) for k, v in (snap_dict.get("axes") or {}).items()},
        buttons={int(k): int(v) for k, v in (snap_dict.get("buttons") or {}).items()},
        backend=snap_dict.get("backend", "linux_js"),
    )
    intent = JoystickMapper(cfg.joystick).compute(
        snap,
        gripper_open_value=cfg.teleop.gripper_open_value,
        gripper_close_value=cfg.teleop.gripper_close_value,
    )
    out = {
        "device": probe["device"],
        "device_name": probe["device_name"],
        "snapshot": snap_dict,
        "intent": intent.to_dict(),
        "event_count": len(probe["events"]),
        "mapping": mapping,
        "note": "read-only probe; confirm each stick/button physically before relying on signs",
    }
    print(_dump(out))
    return 0 if snap_dict.get("connected") else 1


def _print_status(runtime: DryRunRuntime, line_no: int) -> None:
    snap = runtime.hub.snapshot()
    st = (snap.get("robot") or {}).get("state") or {}
    tp = snap.get("teleop") or {}
    rec = snap.get("recording") or {}
    cams = snap.get("cameras") or {}
    cam_summary = ", ".join(
        f"{n}:{((c.get('stats') or {}).get('frames_valid', 0))}" for n, c in sorted(cams.items())
    )
    print(
        f"[{line_no:04d}] state_err={st.get('error_code')} joints={st.get('joints_deg')} "
        f"cand={((tp.get('candidate_action') or {}).get('joint_targets_deg'))} "
        f"accepted={tp.get('accepted')} rec_active={rec.get('active')} "
        f"ep={rec.get('episode_id')} cam_frames={cam_summary}",
        flush=True,
    )


def cmd_teleop(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    runtime = DryRunRuntime(cfg, mock_allow_write=False)
    runtime.start()
    print(
        "Dry-run teleop started (writes disabled). Hotkeys: r=start/stop recording, "
        "s=mark success, f=mark failure, a=abort recording, q=quit",
        flush=True,
    )
    print(f"task_id={args.task_id!r} instruction={args.instruction!r} dry_run={runtime.robot.dry_run}", flush=True)
    interactive = sys.stdin.isatty()
    deadline = time.monotonic() + float(args.duration) if args.duration else None
    last_status = 0.0
    line_no = 0
    try:
        while True:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                break
            if now - last_status >= float(args.status_every_s):
                line_no += 1
                _print_status(runtime, line_no)
                last_status = now
            if interactive:
                r, _, _ = select.select([sys.stdin], [], [], 0.05)
                if r:
                    ch = sys.stdin.readline().strip().lower()[:1]
                    if ch == "q":
                        break
                    if ch == "r":
                        with runtime._recording_lock:
                            active = runtime._recorder is not None
                        if not active:
                            w = runtime.start_recording(args.task_id, args.instruction)
                            print(f"recording started: {w.episode_id} -> {w.episode_dir}", flush=True)
                        else:
                            meta = runtime.stop_recording(aborted=False, reason="operator_stop")
                            print(
                                f"recording stopped: {meta.get('episode_id')} status={meta.get('status')} "
                                f"success={meta.get('success')} counts={json.dumps(meta.get('counts', {}))}",
                                flush=True,
                            )
                    elif ch == "s":
                        print(f"mark_success(True) -> {runtime.mark_success(True)}", flush=True)
                    elif ch == "f":
                        print(f"mark_success(False) -> {runtime.mark_success(False)}", flush=True)
                    elif ch == "a":
                        with runtime._recording_lock:
                            active = runtime._recorder is not None
                        if active:
                            meta = runtime.stop_recording(aborted=True, reason="manual_abort")
                            print(f"aborted: {meta.get('episode_id')} status={meta.get('status')}", flush=True)
                        else:
                            print(json.dumps(runtime.safe_stop("operator_requested"), ensure_ascii=False), flush=True)
            else:
                time.sleep(0.05)
    except KeyboardInterrupt:
        print("\ninterrupted", flush=True)
    finally:
        with runtime._recording_lock:
            active = runtime._recorder is not None
        if active and args.stop_recording_on_exit:
            try:
                meta = runtime.stop_recording(aborted=False, reason="duration_elapsed")
                print(f"auto-stopped recording: {meta.get('episode_id')} status={meta.get('status')}", flush=True)
            except Exception as exc:
                print(f"auto-stop failed: {exc}", flush=True)
        runtime.stop()
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    if args.config:
        cfg = load_config(args.config)
        vcfg = cfg.validator
    else:
        vcfg = ValidatorConfig()
    if args.max_camera_skew_ms is not None:
        vcfg.max_camera_skew_ms = float(args.max_camera_skew_ms)
    if args.no_decode_images:
        vcfg.decode_images = False
    validator = DatasetValidator(vcfg)
    report = validator.validate_dataset(args.episodes)
    out = report.to_dict()
    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_json).write_text(_dump(out), encoding="utf-8")
    if args.report_md:
        Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_md).write_text(report.to_markdown(), encoding="utf-8")
    print(_dump(report.summary))
    for r in report.episode_reports:
        print(
            f"{r.episode_id}: status={r.status} complete={r.complete} success={r.success} "
            f"valid_demo={r.valid_demonstration} errors={len(r.errors)} warnings={len(r.warnings)} "
            f"reasons={','.join(r.demo_invalid_reasons)}",
            flush=True,
        )
        for e in r.errors:
            print(f"  ERROR {e.code}: {e.message}", flush=True)
        for w in r.warnings:
            print(f"  WARN  {w.code}: {w.message}", flush=True)
    return 0 if report.summary.get("errors_total", 0) == 0 else 2


def cmd_ui(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    if args.host:
        cfg.ui.host = args.host
    if args.port:
        cfg.ui.port = int(args.port)
    runtime = DryRunRuntime(cfg, mock_allow_write=False)
    runtime.start()
    server = make_server(runtime, cfg.ui.host, cfg.ui.port)
    print(f"Read-only UI on http://{cfg.ui.host}:{cfg.ui.port}/ (dry_run={runtime.robot.dry_run})", flush=True)
    timer = None
    if args.duration:
        def _shutdown() -> None:
            server.shutdown()
        timer = threading.Timer(float(args.duration), _shutdown)
        timer.daemon = True
        timer.start()
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if timer is not None:
            timer.cancel()
        server.stopping.set()
        server.server_close()
        runtime.stop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m real_robot", description="NOSD JetCobot real-robot acquisition tools")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser, mock: bool = False, include_mock: bool = True) -> None:
        sp.add_argument("--config", default=None, help="YAML config path")
        if include_mock:
            sp.add_argument("--mock", action="store_true", default=mock, help="use mock hardware/synthetic camera (tests only)")

    sp = sub.add_parser("robot-state", help="read-only robot state samples")
    add_common(sp)
    sp.add_argument("--samples", type=int, default=5)
    sp.add_argument("--interval", type=float, default=0.1)
    sp.add_argument("--continue-on-error", action="store_true")
    sp.set_defaults(func=cmd_robot_state)

    sp = sub.add_parser("camera-preview", help="single-camera preview/snapshot tool")
    add_common(sp)
    sp.add_argument("--camera", default=None)
    sp.add_argument("--seconds", type=float, default=None)
    sp.add_argument("--max-frames", type=int, default=None)
    sp.add_argument("--snapshot", default=None)
    sp.add_argument("--window", action="store_true", help="show OpenCV window (needs DISPLAY)")
    sp.set_defaults(func=cmd_camera_preview)

    sp = sub.add_parser("camera-collect", help="parallel multi-camera capture")
    add_common(sp, include_mock=False)
    sp.add_argument("--out", required=True)
    sp.add_argument("--seconds", type=float, default=3.0)
    sp.add_argument("--camera", action="append", default=None)
    sp.add_argument("--mock", nargs="?", const=1, type=int, default=None, help="N synthetic cameras")
    sp.set_defaults(func=cmd_camera_collect)

    sp = sub.add_parser("camera-diagnose", help="timestamp alignment diagnostics")
    sp.add_argument("--path", action="append", required=True, help="frames.jsonl, episode dir, or collection dir")
    sp.add_argument("--threshold-ms", type=float, default=50.0)
    sp.add_argument("--expected-fps", type=float, default=10.0)
    sp.add_argument("--report-json", default=None)
    sp.set_defaults(func=cmd_camera_diagnose)

    sp = sub.add_parser("joystick-probe", help="read-only joystick probe and mapping check")
    add_common(sp)
    sp.add_argument("--seconds", type=float, default=3.0)
    sp.add_argument("--print-events", action="store_true")
    sp.set_defaults(func=cmd_joystick_probe)

    sp = sub.add_parser("teleop", help="dry-run teleoperation with recording hotkeys")
    add_common(sp)
    sp.add_argument("--episodes-dir", default=None)
    sp.add_argument("--task-id", default="pilot_task")
    sp.add_argument("--instruction", default="pick up the object")
    sp.add_argument("--duration", type=float, default=None)
    sp.add_argument("--status-every-s", type=float, default=2.0)
    sp.add_argument("--stop-recording-on-exit", action="store_true", default=True)
    sp.set_defaults(func=cmd_teleop)

    sp = sub.add_parser("validate", help="validate an episodes directory")
    sp.add_argument("--episodes", required=True)
    sp.add_argument("--config", default=None)
    sp.add_argument("--report-json", default=None)
    sp.add_argument("--report-md", default=None)
    sp.add_argument("--max-camera-skew-ms", type=float, default=None)
    sp.add_argument("--no-decode-images", action="store_true")
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser("ui", help="local read-only visual UI (dry-run)")
    add_common(sp)
    sp.add_argument("--host", default=None)
    sp.add_argument("--port", type=int, default=None)
    sp.add_argument("--duration", type=float, default=None)
    sp.set_defaults(func=cmd_ui)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
