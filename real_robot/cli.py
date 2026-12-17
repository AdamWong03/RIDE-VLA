"""Command-line entry points for the NOSD real-robot acquisition stack.

Default configurations run dry-run/read-only.  A local on-site config that explicitly sets
`safety.verified: true` (complete audited profile) and `robot.allow_hardware_writes: true` can
enable real control through `teleop`; read-only diagnostic commands never open the write path.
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
        # Diagnostic state sampling is always read-only even if a verified local config
        # enables writes for teleoperation.
        robot = RobotInterface.from_config(cfg, allow_write=False)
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
        f"enable={tp.get('enable_held')} req={tp.get('action_requested')} "
        f"cand={((tp.get('candidate_action') or {}).get('joint_targets_deg'))} "
        f"accepted={tp.get('accepted')} fault={tp.get('fault_latched')} "
        f"rec_active={rec.get('active')} ep={rec.get('episode_id')} cam_frames={cam_summary}",
        flush=True,
    )


def cmd_teleop(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args)
    runtime = DryRunRuntime(cfg, mock_allow_write=False)
    runtime.set_teleop_task(args.task_id, args.instruction)
    runtime.start()
    if runtime.robot.dry_run:
        mode_line = "Dry-run teleop started (writes disabled)."
    else:
        mode_line = "REAL-WRITE teleop started (writes enabled; physical E-stop ready, deadman held required)."
    print(
        mode_line
        + " Hotkeys: r=start/stop recording, s=mark success, f=mark failure, "
        "a=abort recording, x=safe stop (latches), q=quit",
        flush=True,
    )
    print(
        "Joystick: hold L2(trigger axis5/button8)=deadman enable; left stick=J1/J2, D-pad UD=J3, "
        "right stick=J4/J5, B/X=J6+/-, A/Y=gripper +/- , R1=close preset, R2=open preset; "
        "L1=step+, left-stick click=step-; SELECT=reset preview (no motion); START=toggle recording. "
        "No auto-home/IK.",
        flush=True,
    )
    print(
        f"task_id={args.task_id!r} instruction={args.instruction!r} "
        f"backend={runtime.robot.backend_label} profile={cfg.safety.profile_id} "
        f"allow_write={runtime.robot.allow_write} dry_run={runtime.robot.dry_run}",
        flush=True,
    )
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
                            try:
                                w = runtime.start_recording(args.task_id, args.instruction)
                                print(f"recording started: {w.episode_id} -> {w.episode_dir}", flush=True)
                            except Exception as exc:
                                print(f"recording start failed: {type(exc).__name__}: {exc}", flush=True)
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
                            print(
                                "no active recording; use x for safe stop (latches)",
                                flush=True,
                            )
                    elif ch == "x":
                        print(
                            json.dumps(runtime.safe_stop("operator_key_x"), ensure_ascii=False),
                            flush=True,
                        )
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
        import signal

        def _term_handler(signum, frame):  # noqa: ANN001
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, _term_handler)
    except Exception:
        pass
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


def cmd_camera_probe(args: argparse.Namespace) -> int:
    import platform as _platform

    from .windows_camera import probe_windows_cameras

    if sys.platform.startswith("win"):
        out = probe_windows_cameras(backend=args.backend, max_indices=args.max_indices, test_modes=not args.no_modes)
    else:
        out = {
            "schema_version": "nosd-windows-camera-probe/1",
            "platform": sys.platform,
            "is_windows": False,
            "backend": args.backend,
            "cim": {"ok": False, "error": "not_running_on_windows", "devices": []},
            "directshow_names": None,
            "devices": [],
            "notes": [
                "Windows camera device detection/probing only runs on Windows hardware.",
                "The current execution environment cannot access Windows physical USB cameras; no device results are fabricated.",
                f"host platform: {_platform.platform()}",
            ],
        }
    print(_dump(out))
    return 0


def cmd_jetson_service(args: argparse.Namespace) -> int:
    from .distributed import JetsonService

    cfg = load_config(args.config)
    service = JetsonService(
        cfg,
        host=args.host,
        port=args.port,
        root=args.root,
        server_id=args.server_id,
    )
    service.start_background()
    mode = "DRY-RUN/read-only" if service.runtime.robot.dry_run else "REAL WRITES ENABLED (local safety active)"
    print(
        f"Jetson distributed service listening on {args.host}:{service.port} "
        f"(mode={mode}, backend={service.runtime.robot.backend_label}, profile={cfg.safety.profile_id}, "
        "no web motion endpoint; gamepad recording buttons disabled for UI-managed sessions)",
        flush=True,
    )
    try:
        import signal

        def _term_handler(signum, frame):  # noqa: ANN001
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, _term_handler)
    except Exception:
        pass
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        service.stop()
    return 0


def cmd_timesync(args: argparse.Namespace) -> int:
    from .timesync import TimeSyncClient

    client = TimeSyncClient(args.host, args.port, client_id=args.client_id, timeout_s=args.timeout, connect_timeout_s=args.timeout)
    try:
        res = client.run(
            duration_s=args.duration,
            rounds=args.rounds,
            const_interval_s=args.interval,
            samples_per_round=args.samples_per_round,
            sample_interval_s=args.sample_interval,
            log_path=args.log,
        )
    finally:
        client.close()
    last = res.get("last_calibration")
    out = {
        "rounds": res.get("rounds"),
        "last_calibration": last,
        "log": args.log,
        "anomalies": [a for r in res.get("round_results", []) for a in (r.get("anomalies") or [])],
        "summary": {
            "offset_ms": (last["offset_ns"] / 1e6) if last else None,
            "rtt_median_ms": (last["rtt_median_ns"] / 1e6) if last else None,
            "drift_ppm": last.get("drift_ppm") if last else None,
            "uncertainty_half_rtt_ms": (last["rtt_median_ns"] / 2e6) if last else None,
        },
    }
    print(_dump(out))
    return 0 if last else 1


def cmd_windows_app(args: argparse.Namespace) -> int:
    from .distributed import DistributedJetsonClient
    from .windows_app import WindowsHostRuntime, make_unified_server

    cfg = load_config(args.config)
    client = DistributedJetsonClient(
        args.jetson_host,
        args.jetson_port,
        client_id=args.client_id,
        timeout_s=args.timeout_s,
    )
    runtime = WindowsHostRuntime(
        cfg,
        client,
        windows_root=args.windows_root,
        operator=args.operator,
        notes=args.notes,
        sync_interval_s=args.sync_interval,
        sync_samples_per_round=args.sync_samples,
    )
    runtime.start()
    server = make_unified_server(runtime, args.host, args.port)
    print(
        f"Unified Windows UI on http://{args.host}:{server.server_address[1]}/ "
        f"(jetson={args.jetson_host}:{args.jetson_port}, local only, no motion endpoints)",
        flush=True,
    )
    timer = None
    if args.duration:
        def _shutdown() -> None:
            server.shutdown()
        timer = threading.Timer(float(args.duration), _shutdown)
        timer.daemon = True
        timer.start()
    try:
        import signal

        def _term_handler(signum, frame):  # noqa: ANN001
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, _term_handler)
    except Exception:
        pass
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


def cmd_convert(args: argparse.Namespace) -> int:
    from .converter import ConversionError, ConverterConfig, RealRobotDatasetConverter, load_converter_config

    if args.converter_config:
        cfg = load_converter_config(args.converter_config)
    else:
        cfg = ConverterConfig()
    if args.mode is not None:
        cfg.mode = args.mode
    if args.val_ratio is not None:
        cfg.val_ratio = float(args.val_ratio)
    if args.seed is not None:
        cfg.split_seed = int(args.seed)
    if args.action_horizon is not None:
        cfg.action_horizon = int(args.action_horizon)
    if args.sample_stride is not None:
        cfg.sample_stride = int(args.sample_stride)
    if args.task_id is not None:
        cfg.task_id = args.task_id
    if args.instruction is not None:
        cfg.instruction = args.instruction
    if args.nominal_camera is not None:
        cfg.nominal_camera = args.nominal_camera
    if args.perturbed_camera is not None:
        cfg.perturbed_camera = args.perturbed_camera
    if args.wrist_camera is not None:
        cfg.wrist_camera = args.wrist_camera
    try:
        cfg = ConverterConfig.from_dict(cfg.to_dict())
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": f"invalid converter config: {exc}"}, ensure_ascii=False, indent=2))
        return 2
    validator_cfg = load_config(args.validator_config).validator if args.validator_config else ValidatorConfig()
    try:
        manifest = RealRobotDatasetConverter(cfg, validator_cfg).convert(args.episodes, args.out)
    except ConversionError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    print(
        _dump(
            {
                "ok": True,
                "mode": manifest["mode"],
                "test_only": manifest["test_only"],
                "out": str(Path(args.out)),
                "counts": manifest["counts"],
                "task_id": manifest["task_id"],
                "instruction": manifest["instruction"],
                "norm_stats_digest": manifest["openpi_adapter"]["norm_stats_digest"],
                "files": manifest["files"],
            }
        )
    )
    return 0


def cmd_distributed_merge(args: argparse.Namespace) -> int:
    from .distributed import DistributedJetsonClient, pull_and_merge_cli_helper

    if args.session_id and args.episode_id:
        if not args.jetson_host:
            print(_dump({"ok": False, "error": "--jetson-host is required when pulling with --session-id/--episode-id"}))
            return 2
        client = DistributedJetsonClient(args.jetson_host, args.jetson_port, client_id=args.client_id)
        try:
            pulled = client.pull_episode(args.session_id, args.episode_id, args.jetson_raw)
        finally:
            client.close()
        print(_dump({"pulled_files": len(pulled.get("files", [])), "dest": pulled.get("dest_dir")}), file=sys.stderr)
    validator_cfg = load_config(args.config).validator if args.config else ValidatorConfig()
    try:
        report = pull_and_merge_cli_helper(
            args.windows_raw,
            args.jetson_raw,
            args.merged,
            calibration_json=args.calibration_json,
            sync_log=args.sync_log,
            validator_cfg=validator_cfg,
        )
    except Exception as exc:
        print(_dump({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 2
    print(
        _dump(
            {
                "merged_dir": report["merged_dir"],
                "session_id": report["session_id"],
                "episode_id": report["episode_id"],
                "status": report["status"],
                "success": report["success"],
                "abnormal_reasons": report["abnormal_reasons"],
                "valid_demonstration": report["valid_demonstration"],
                "counts": report["counts"],
                "merge_report": str(Path(report["merged_dir"]) / "merge_report.json"),
            }
        )
    )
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

    sp = sub.add_parser("camera-probe", help="probe Windows camera devices (run on Windows)")
    sp.add_argument("--backend", default="dshow", choices=["dshow", "msmf"])
    sp.add_argument("--max-indices", type=int, default=8)
    sp.add_argument("--no-modes", action="store_true")
    sp.set_defaults(func=cmd_camera_probe)

    sp = sub.add_parser("jetson-service", help="Jetson local wrist/robot recording + timesync/control service")
    sp.add_argument("--config", required=True)
    sp.add_argument("--host", default="0.0.0.0")
    sp.add_argument("--port", type=int, default=8766)
    sp.add_argument("--root", default="runs/real_robot/jetson")
    sp.add_argument("--server-id", default="jetson")
    sp.set_defaults(func=cmd_jetson_service)

    sp = sub.add_parser("timesync", help="four-timestamp clock sync client")
    sp.add_argument("--host", required=True)
    sp.add_argument("--port", type=int, default=8766)
    sp.add_argument("--client-id", default="windows")
    sp.add_argument("--timeout", type=float, default=1.5)
    sp.add_argument("--duration", type=float, default=None)
    sp.add_argument("--rounds", type=int, default=None)
    sp.add_argument("--interval", type=float, default=5.0)
    sp.add_argument("--samples-per-round", type=int, default=8)
    sp.add_argument("--sample-interval", type=float, default=0.01)
    sp.add_argument("--log", default=None)
    sp.set_defaults(func=cmd_timesync)

    sp = sub.add_parser("windows-app", help="Windows unified 3-camera preview + recording UI")
    sp.add_argument("--config", required=True)
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--jetson-host", default="192.168.124.36")
    sp.add_argument("--jetson-port", type=int, default=8766)
    sp.add_argument("--windows-root", default="runs/real_robot/windows")
    sp.add_argument("--operator", default="")
    sp.add_argument("--notes", default="")
    sp.add_argument("--client-id", default="windows")
    sp.add_argument("--timeout-s", type=float, default=5.0)
    sp.add_argument("--sync-interval", type=float, default=5.0)
    sp.add_argument("--sync-samples", type=int, default=8)
    sp.add_argument("--duration", type=float, default=None)
    sp.set_defaults(func=cmd_windows_app)

    sp = sub.add_parser("convert", help="real-robot dataset converter (formal or test_only)")
    sp.add_argument("--episodes", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--mode", default="formal", choices=["formal", "test_only"])
    sp.add_argument("--converter-config", default=None)
    sp.add_argument("--validator-config", default=None, help="full real_robot YAML whose validator section is used")
    sp.add_argument("--val-ratio", type=float, default=None)
    sp.add_argument("--seed", type=int, default=None)
    sp.add_argument("--action-horizon", type=int, default=None)
    sp.add_argument("--sample-stride", type=int, default=None)
    sp.add_argument("--task-id", default=None)
    sp.add_argument("--instruction", default=None)
    sp.add_argument("--nominal-camera", default=None)
    sp.add_argument("--perturbed-camera", default=None)
    sp.add_argument("--wrist-camera", default=None)
    sp.set_defaults(func=cmd_convert)

    sp = sub.add_parser("distributed-merge", help="pull/merge Windows + Jetson raw session into an episode")
    sp.add_argument("--windows-raw", required=True)
    sp.add_argument("--jetson-raw", required=True)
    sp.add_argument("--merged", required=True)
    sp.add_argument("--sync-log", default=None)
    sp.add_argument("--calibration-json", default=None)
    sp.add_argument("--config", default=None)
    sp.add_argument("--jetson-host", default=None)
    sp.add_argument("--jetson-port", type=int, default=8766)
    sp.add_argument("--session-id", default=None)
    sp.add_argument("--episode-id", default=None)
    sp.add_argument("--client-id", default="windows")
    sp.set_defaults(func=cmd_distributed_merge)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
