"""DatasetValidator: automatic quality checks for recorded episodes and datasets."""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from .alignment import nearest_offsets_ms, stream_stats
from .config import ValidatorConfig
from .types import INTERFACE_VERSION, JOINT_DIM, now_ns, wall_ns_to_iso


@dataclass
class Issue:
    severity: str  # "error" | "warning" | "info"
    code: str
    message: str
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeReport:
    episode_id: str
    path: str
    status: Optional[str] = None
    complete: bool = False
    success: Optional[bool] = None
    manual_abort: Optional[bool] = None
    dry_run: Optional[bool] = None
    valid_demonstration: bool = False
    demo_invalid_reasons: list[str] = field(default_factory=list)
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    infos: list[Issue] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "path": self.path,
            "status": self.status,
            "complete": self.complete,
            "success": self.success,
            "manual_abort": self.manual_abort,
            "dry_run": self.dry_run,
            "valid_demonstration": self.valid_demonstration,
            "demo_invalid_reasons": self.demo_invalid_reasons,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
            "infos": [i.to_dict() for i in self.infos],
            "metrics": self.metrics,
        }


@dataclass
class DatasetReport:
    root: str
    generated_mono_ns: int
    generated_wall_ns: int
    generated_iso: str
    validator_config: dict[str, Any]
    episode_reports: list[EpisodeReport] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "nosd-dataset-validation/1",
            "root": self.root,
            "generated_mono_ns": self.generated_mono_ns,
            "generated_wall_ns": self.generated_wall_ns,
            "generated_iso": self.generated_iso,
            "validator_config": self.validator_config,
            "summary": self.summary,
            "episodes": [r.to_dict() for r in self.episode_reports],
        }

    def to_markdown(self) -> str:
        s = self.summary
        lines = [
            "# Dataset validation report",
            "",
            f"- Root: `{self.root}`",
            f"- Generated: {self.generated_iso}",
            f"- Episodes: {s.get('episodes_total', 0)} (quality_ok={s.get('episodes_quality_ok', 0)}, "
            f"valid_demonstrations={s.get('valid_demonstrations', 0)})",
            f"- Errors: {s.get('errors_total', 0)}; Warnings: {s.get('warnings_total', 0)}",
            "",
            "| Episode | Status | Complete | Demo valid | States | Actions | Dispatched | Errors | Warnings |",
            "|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in self.episode_reports:
            m = r.metrics
            lines.append(
                f"| {r.episode_id} | {r.status} | {r.complete} | {r.valid_demonstration} | "
                f"{m.get('state_samples', 0)} | {m.get('action_requests', 0)} | {m.get('actions_dispatched', 0)} | "
                f"{len(r.errors)} | {len(r.warnings)} |"
            )
        lines.append("")
        for r in self.episode_reports:
            if r.errors or r.warnings or r.demo_invalid_reasons:
                lines.append(f"## {r.episode_id}")
                if r.demo_invalid_reasons:
                    lines.append(f"- Not a valid demonstration because: {', '.join(r.demo_invalid_reasons)}")
                for e in r.errors:
                    lines.append(f"- ERROR `{e.code}`: {e.message}")
                for w in r.warnings:
                    lines.append(f"- WARNING `{w.code}`: {w.message}")
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"


def _read_jsonl(path: Path, issues: list[Issue], kind: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        issues.append(Issue("error", f"missing_{kind}", f"missing file: {path.name}"))
        return records
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("not a JSON object")
                records.append(obj)
            except Exception as exc:
                issues.append(
                    Issue("error", f"invalid_{kind}_json", f"{path.name}:{line_no}: {type(exc).__name__}: {exc}")
                )
    return records


def _finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _nearest_delta_ms(sorted_times_ns: list[int], t_ns: int) -> Optional[float]:
    if not sorted_times_ns:
        return None
    i = bisect.bisect_left(sorted_times_ns, t_ns)
    cands = []
    if i < len(sorted_times_ns):
        cands.append(sorted_times_ns[i] - t_ns)
    if i > 0:
        cands.append(sorted_times_ns[i - 1] - t_ns)
    return min(cands, key=abs) / 1e6


class DatasetValidator:
    def __init__(self, cfg: Optional[ValidatorConfig] = None) -> None:
        self.cfg = cfg or ValidatorConfig()

    def validate_dataset(self, root: str | Path) -> DatasetReport:
        root = Path(root)
        t_mono, t_wall = now_ns()
        reports: list[EpisodeReport] = []
        if root.exists() and root.is_dir():
            for child in sorted(root.iterdir(), key=lambda p: p.name):
                if not child.is_dir():
                    continue
                if (child / "meta.json").exists() or (child / "robot_state.jsonl").exists() or (child / "COMPLETE").exists():
                    reports.append(self.validate_episode(child))
                else:
                    # Unknown directory inside an episodes root: report rather than silently ignore.
                    r = EpisodeReport(episode_id=child.name, path=str(child))
                    r.errors.append(Issue("error", "not_an_episode", "directory has no meta.json/robot_state.jsonl/COMPLETE"))
                    reports.append(r)
        errors_total = sum(len(r.errors) for r in reports)
        warnings_total = sum(len(r.warnings) for r in reports)
        summary = {
            "episodes_total": len(reports),
            "episodes_quality_ok": sum(1 for r in reports if r.ok),
            "episodes_with_errors": sum(1 for r in reports if r.errors),
            "valid_demonstrations": sum(1 for r in reports if r.valid_demonstration),
            "errors_total": errors_total,
            "warnings_total": warnings_total,
            "issue_codes": self._count_codes(reports),
        }
        return DatasetReport(
            root=str(root),
            generated_mono_ns=t_mono,
            generated_wall_ns=t_wall,
            generated_iso=wall_ns_to_iso(t_wall),
            validator_config=asdict(self.cfg),
            episode_reports=reports,
            summary=summary,
        )

    @staticmethod
    def _count_codes(reports: list[EpisodeReport]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in reports:
            for e in r.errors:
                counts[e.code] = counts.get(e.code, 0) + 1
        return dict(sorted(counts.items()))

    def validate_episode(self, episode_dir: str | Path) -> EpisodeReport:
        cfg = self.cfg
        ep = Path(episode_dir)
        report = EpisodeReport(episode_id=ep.name, path=str(ep))
        errors: list[Issue] = report.errors
        warnings: list[Issue] = report.warnings
        infos: list[Issue] = report.infos
        metrics: dict[str, Any] = report.metrics

        meta: dict[str, Any] = {}
        meta_path = ep / "meta.json"
        if not meta_path.exists():
            errors.append(Issue("error", "missing_meta", "meta.json is missing"))
            return report
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("meta.json is not an object")
        except Exception as exc:
            errors.append(Issue("error", "invalid_meta", f"cannot parse meta.json: {exc}"))
            return report

        report.episode_id = str(meta.get("episode_id", ep.name))
        if report.episode_id != ep.name:
            warnings.append(
                Issue("warning", "episode_id_dir_mismatch", f"meta episode_id={report.episode_id!r} dir={ep.name!r}")
            )
        if meta.get("schema_version") != INTERFACE_VERSION:
            warnings.append(
                Issue("warning", "schema_version", f"meta schema {meta.get('schema_version')!r} != {INTERFACE_VERSION!r}")
            )
        report.status = meta.get("status")
        report.success = meta.get("success")
        report.manual_abort = meta.get("manual_abort")
        report.dry_run = meta.get("dry_run")

        complete_path = ep / "COMPLETE"
        complete_doc: Optional[dict[str, Any]] = None
        if complete_path.exists():
            report.complete = True
            try:
                complete_doc = json.loads(complete_path.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(Issue("error", "invalid_complete_marker", f"cannot parse COMPLETE: {exc}"))
        else:
            errors.append(Issue("error", "incomplete_episode", "COMPLETE marker is missing (abnormal exit/incomplete episode)"))
        if report.status == "recording":
            errors.append(Issue("error", "episode_still_recording", "meta.status is still 'recording'"))
        if report.status not in ("completed", "aborted", "error"):
            errors.append(Issue("error", "invalid_status", f"unknown meta.status={report.status!r}"))
        if complete_doc is not None:
            if complete_doc.get("status") != report.status:
                errors.append(
                    Issue(
                        "error",
                        "complete_meta_mismatch",
                        f"COMPLETE status={complete_doc.get('status')!r} != meta status={report.status!r}",
                    )
                )
            if complete_doc.get("success") != report.success:
                errors.append(Issue("error", "complete_success_mismatch", "COMPLETE.success != meta.success"))

        manual_abort = bool(meta.get("manual_abort"))
        if report.status != "completed":
            errors.append(
                Issue("error", "episode_not_completed", f"episode status is {report.status!r}, not 'completed'")
            )
        if manual_abort and report.success is True:
            errors.append(Issue("error", "success_on_aborted_episode", "manual_abort episode cannot be marked success"))
        if report.success is True and report.status != "completed":
            errors.append(Issue("error", "success_on_incomplete_episode", "success=True on non-completed episode"))

        # Events
        events = _read_jsonl(ep / "events.jsonl", errors, "events")
        event_types: dict[str, int] = {}
        for ev in events:
            t = str(ev.get("type", ""))
            event_types[t] = event_types.get(t, 0) + 1
        metrics["event_counts"] = event_types
        for bad_event in ("state_read_error", "camera_error", "safety_stop", "episode_error", "state_invalid"):
            if event_types.get(bad_event, 0) > 0:
                errors.append(
                    Issue("error", f"event_{bad_event}", f"{event_types[bad_event]} '{bad_event}' event(s) recorded")
                )
        if event_types.get("aborted", 0) > 0 or report.status == "aborted":
            infos.append(Issue("info", "manual_abort", "episode was manually aborted"))
        metrics["action_rejected_events"] = event_types.get("action_rejected", 0)

        # States
        states = _read_jsonl(ep / "robot_state.jsonl", errors, "robot_state")
        metrics["state_samples"] = len(states)
        state_times: list[int] = []
        state_joint_lists: list[list[float]] = []
        allowed_error_codes = meta.get("safety_profile", {}).get("allowed_error_codes", [0])
        if not isinstance(allowed_error_codes, list):
            allowed_error_codes = [0]
        nonzero_error_samples = 0
        invalid_states = 0
        max_state_jump = 0.0
        for i, s in enumerate(states):
            ok = True
            t = s.get("t_mono_ns")
            if not isinstance(t, int):
                ok = False
            else:
                state_times.append(t)
            joints = s.get("joints_deg")
            if not (isinstance(joints, list) and len(joints) == JOINT_DIM and all(_finite_num(v) for v in joints)):
                ok = False
            else:
                state_joint_lists.append([float(v) for v in joints])
            if s.get("gripper_value") is not None and not _finite_num(s.get("gripper_value")):
                ok = False
            pose = s.get("eef_pose_mm_deg")
            if pose is not None and not (
                isinstance(pose, list) and len(pose) == JOINT_DIM and all(_finite_num(v) for v in pose)
            ):
                ok = False
            ec = s.get("error_code")
            if ec is not None:
                if not isinstance(ec, int):
                    ok = False
                elif ec not in allowed_error_codes:
                    nonzero_error_samples += 1
            if not ok:
                invalid_states += 1
        if len(states) < cfg.min_state_samples:
            errors.append(Issue("error", "too_few_state_samples", f"{len(states)} < {cfg.min_state_samples}"))
        if invalid_states:
            errors.append(Issue("error", "invalid_state", f"{invalid_states} state sample(s) have NaN/missing/invalid fields"))
        if nonzero_error_samples:
            errors.append(
                Issue(
                    "error",
                    "robot_error_code_nonzero",
                    f"{nonzero_error_samples} state sample(s) have error_code not in {allowed_error_codes}",
                )
            )
        non_mono_states = sum(1 for i in range(1, len(state_times)) if state_times[i] <= state_times[i - 1])
        if non_mono_states:
            errors.append(Issue("error", "state_timestamp_non_monotonic", f"{non_mono_states} non-increasing state timestamps"))
        if len(state_times) >= 2:
            st = stream_stats(sorted(state_times), expected_fps=float(meta.get("state_target_hz", cfg.state_hz_nominal)))
            metrics["state_stats"] = st
            max_gap = st.get("max_gap_ms") or 0.0
            if max_gap > cfg.max_state_gap_ms:
                errors.append(Issue("error", "state_gap_exceeds", f"max state gap {max_gap:.1f}ms > {cfg.max_state_gap_ms}ms"))
        if len(state_joint_lists) >= 2:
            for a, b in zip(state_joint_lists, state_joint_lists[1:]):
                d = max(abs(x - y) for x, y in zip(a, b))
                if d > max_state_jump:
                    max_state_jump = d
            metrics["max_state_jump_deg"] = max_state_jump
            if max_state_jump > cfg.max_state_jump_deg:
                errors.append(
                    Issue(
                        "error",
                        "state_jump_exceeds",
                        f"state jump {max_state_jump:.2f} deg > {cfg.max_state_jump_deg} deg",
                    )
                )

        # Actions
        actions = _read_jsonl(ep / "actions.jsonl", errors, "actions")
        metrics["action_requests"] = len(actions)
        dispatched_count = 0
        rejected_count = 0
        invalid_actions = 0
        action_times: list[int] = []
        action_joint_lists: list[list[float]] = []
        safety_profile = meta.get("safety_profile", {})
        prof_min = safety_profile.get("joint_min_deg")
        prof_max = safety_profile.get("joint_max_deg")
        max_step_limit = cfg.max_action_step_deg if cfg.max_action_step_deg is not None else safety_profile.get("max_joint_step_deg")
        for a in actions:
            requested = a.get("requested") or {}
            joints = requested.get("joint_targets_deg")
            grip = requested.get("gripper_target")
            ok = True
            if not isinstance(joints, list) or len(joints) != JOINT_DIM or not all(_finite_num(v) for v in joints):
                ok = False
            else:
                action_joint_lists.append([float(v) for v in joints])
                if isinstance(prof_min, list) and isinstance(prof_max, list):
                    for j, (v, lo, hi) in enumerate(zip(joints, prof_min, prof_max)):
                        if v < lo - 1e-9 or v > hi + 1e-9:
                            errors.append(
                                Issue("error", "action_joint_out_of_bounds", f"action seq {a.get('seq')} J{j + 1}={v} not in [{lo},{hi}]")
                            )
            if not _finite_num(grip):
                ok = False
            t = a.get("t_request_mono_ns")
            if not isinstance(t, int):
                ok = False
            else:
                action_times.append(t)
            if not ok:
                invalid_actions += 1
            accepted = bool(a.get("accepted"))
            dispatched = bool(a.get("dispatched"))
            dry_run = bool(a.get("dry_run"))
            if not accepted:
                rejected_count += 1
            if dispatched:
                dispatched_count += 1
                dact = a.get("dispatched_action")
                if not isinstance(dact, dict) or dact.get("joint_targets_deg") != requested.get("joint_targets_deg") or dact.get("gripper_target") != requested.get("gripper_target"):
                    errors.append(Issue("error", "dispatched_requested_mismatch", f"seq {a.get('seq')} dispatched != requested"))
            if accepted and not dry_run and not dispatched:
                errors.append(Issue("error", "accepted_action_not_dispatched", f"seq {a.get('seq')} accepted but not dispatched"))
            if dry_run and dispatched:
                errors.append(Issue("error", "dry_run_dispatched_contradiction", f"seq {a.get('seq')} dry_run=true but dispatched=true"))
            if (not accepted) and dispatched:
                errors.append(Issue("error", "rejected_but_dispatched", f"seq {a.get('seq')} rejected action was dispatched"))
            fb = a.get("feedback_state")
            if fb is not None:
                fj = fb.get("joints_deg")
                if not (isinstance(fj, list) and len(fj) == JOINT_DIM and all(_finite_num(v) for v in fj)):
                    errors.append(Issue("error", "invalid_feedback_state", f"seq {a.get('seq')} invalid feedback state"))
        metrics["actions_dispatched"] = dispatched_count
        metrics["actions_rejected"] = rejected_count
        metrics["dry_run"] = bool(meta.get("dry_run", False))
        if len(actions) < cfg.min_action_requests:
            errors.append(Issue("error", "too_few_actions", f"{len(actions)} < {cfg.min_action_requests} actions"))
        if invalid_actions:
            errors.append(Issue("error", "invalid_action", f"{invalid_actions} action record(s) have NaN/missing fields"))
        if cfg.max_action_rejections is not None and rejected_count > cfg.max_action_rejections:
            errors.append(
                Issue("error", "too_many_action_rejections", f"{rejected_count} > {cfg.max_action_rejections}")
            )
        non_mono_actions = sum(1 for i in range(1, len(action_times)) if action_times[i] <= action_times[i - 1])
        if non_mono_actions:
            errors.append(Issue("error", "action_timestamp_non_monotonic", f"{non_mono_actions} non-increasing action timestamps"))
        if max_step_limit is not None and len(action_joint_lists) >= 2:
            max_action_jump = 0.0
            for a, b in zip(action_joint_lists, action_joint_lists[1:]):
                max_action_jump = max(max_action_jump, max(abs(x - y) for x, y in zip(a, b)))
            metrics["max_action_jump_deg"] = max_action_jump
            if max_action_jump > float(max_step_limit) + 1e-9:
                errors.append(
                    Issue(
                        "error",
                        "action_step_exceeds",
                        f"consecutive action step {max_action_jump:.3f} deg > {float(max_step_limit):.3f} deg",
                    )
                )
        # action-state alignment based on timestamps, never array index
        sorted_state_times = sorted(state_times)
        deltas: list[float] = []
        if sorted_state_times and action_times:
            for t in action_times:
                d = _nearest_delta_ms(sorted_state_times, t)
                if d is not None:
                    deltas.append(abs(d))
            if deltas:
                deltas_sorted = sorted(deltas)
                p95_idx = min(len(deltas_sorted) - 1, max(0, math.ceil(0.95 * len(deltas_sorted)) - 1))
                metrics["action_state_skew_ms"] = {
                    "median": deltas_sorted[len(deltas_sorted) // 2],
                    "p95": deltas_sorted[p95_idx],
                    "max": deltas_sorted[-1],
                    "count": len(deltas_sorted),
                }
                if deltas_sorted[-1] > cfg.max_action_state_skew_ms:
                    errors.append(
                        Issue(
                            "error",
                            "action_state_skew_exceeds",
                            f"max action-state skew {deltas_sorted[-1]:.1f}ms > {cfg.max_action_state_skew_ms}ms",
                        )
                    )
        elif action_times and not sorted_state_times:
            errors.append(Issue("error", "action_without_state", "actions exist but no state timestamps"))

        # Cameras
        cameras_meta = meta.get("cameras") or []
        cam_times: dict[str, list[int]] = {}
        cam_metrics: dict[str, Any] = {}
        if not cameras_meta:
            errors.append(Issue("error", "no_cameras_configured", "meta.cameras is empty"))
        try:
            import cv2  # optional decode check
        except Exception:
            cv2 = None
        meta_counts = (meta.get("counts") or {}).get("cameras") or {}
        for cam in cameras_meta:
            name = str(cam.get("name", "unnamed"))
            cam_dir = ep / f"camera_{name}"
            frames_path = cam_dir / "frames.jsonl"
            frames = _read_jsonl(frames_path, errors, f"camera_{name}_frames")
            cm: dict[str, Any] = {"frames": len(frames)}
            times: list[int] = []
            invalid_frames = 0
            dropped_sum = 0
            max_res_mismatch = 0
            filenames: set[str] = set()
            for fr in frames:
                idx = fr.get("frame_index")
                t = fr.get("t_capture_mono_ns")
                if not isinstance(t, int):
                    invalid_frames += 1
                else:
                    times.append(t)
                if not isinstance(idx, int):
                    invalid_frames += 1
                fn = fr.get("filename")
                if not isinstance(fn, str):
                    invalid_frames += 1
                    continue
                filenames.add(fn)
                fpath = (cam_dir / fn).resolve()
                try:
                    fpath.relative_to(cam_dir.resolve())
                except ValueError:
                    errors.append(Issue("error", "camera_filename_escape", f"invalid frame path {fn!r}"))
                    invalid_frames += 1
                    continue
                if not fpath.exists() or fpath.stat().st_size == 0:
                    errors.append(Issue("error", "camera_frame_file_missing", f"{name}: missing/empty {fn}"))
                    invalid_frames += 1
                    continue
                if fr.get("width") != cam.get("width") or fr.get("height") != cam.get("height"):
                    max_res_mismatch += 1
                if cfg.decode_images and cv2 is not None:
                    img = cv2.imread(str(fpath))
                    if img is None or img.shape[0] != fr.get("height") or img.shape[1] != fr.get("width") or img.ndim != 3:
                        invalid_frames += 1
                dropped_sum += int(fr.get("dropped_since_prev", 0) or 0)
            if len(times) >= 2:
                non_mono = sum(1 for i in range(1, len(times)) if times[i] <= times[i - 1])
                if non_mono:
                    errors.append(
                        Issue("error", "camera_timestamp_non_monotonic", f"{name}: {non_mono} non-increasing timestamps")
                    )
                st = stream_stats(times, expected_fps=float(cam.get("fps", 10.0)))
                cm["stream_stats"] = st
                if (st.get("max_gap_ms") or 0.0) > cfg.max_camera_gap_ms:
                    errors.append(
                        Issue(
                            "error",
                            "camera_gap_exceeds",
                            f"{name}: max gap {st.get('max_gap_ms'):.1f}ms > {cfg.max_camera_gap_ms}ms",
                        )
                    )
            idxs = [fr.get("frame_index") for fr in frames if isinstance(fr.get("frame_index"), int)]
            if any(b <= a for a, b in zip(idxs, idxs[1:])):
                errors.append(Issue("error", "camera_frame_index_non_monotonic", f"{name}: frame_index not strictly increasing"))
            if max_res_mismatch:
                errors.append(Issue("error", "camera_resolution_mismatch", f"{name}: {max_res_mismatch} frames differ from configured size"))
            if invalid_frames:
                errors.append(Issue("error", "invalid_camera_frame", f"{name}: {invalid_frames} invalid/missing frame(s)"))
            if len(frames) < cfg.min_camera_frames:
                errors.append(Issue("error", "camera_no_frames", f"{name}: {len(frames)} < {cfg.min_camera_frames} frame(s)"))
            expected_files = {Path(fn).name for fn in filenames}
            frames_dir = cam_dir / "frames"
            if frames_dir.exists():
                actual_images = {p.name for p in frames_dir.iterdir() if p.is_file()}
                extra = actual_images - expected_files
                if extra:
                    warnings.append(Issue("warning", "camera_untracked_files", f"{name}: {len(extra)} image(s) not in frames.jsonl"))
            queue_dropped = 0
            if isinstance(meta_counts.get(name), dict):
                queue_dropped = int(meta_counts[name].get("frames_queue_dropped", 0) or 0)
                if int(meta_counts[name].get("frames_written", len(frames)) or 0) != len(frames):
                    errors.append(
                        Issue(
                            "error",
                            "metadata_count_mismatch",
                            f"{name}: meta frames_written={meta_counts[name].get('frames_written')} != frames.jsonl {len(frames)}",
                        )
                    )
            total_dropped = dropped_sum + queue_dropped
            cm["dropped_since_prev_sum"] = dropped_sum
            cm["frames_queue_dropped"] = queue_dropped
            cm["total_dropped"] = total_dropped
            if cfg.max_dropped_frames_per_camera is not None and total_dropped > cfg.max_dropped_frames_per_camera:
                errors.append(
                    Issue("error", "dropped_frames_detected", f"{name}: dropped frames total={total_dropped}")
                )
            cam_times[name] = sorted(times)
            cam_metrics[name] = cm
        metrics["cameras"] = cam_metrics
        # multi-camera skew via timestamp nearest-neighbour only
        cam_names = sorted(cam_times.keys())
        pair_metrics: dict[str, Any] = {}
        if len(cam_names) >= 2:
            for i in range(len(cam_names)):
                for j in range(i + 1, len(cam_names)):
                    a, b = cam_names[i], cam_names[j]
                    pm = nearest_offsets_ms(cam_times[a], cam_times[b])
                    pair_metrics[f"{a}__{b}"] = pm
                    if pm.get("paired", 0) == 0:
                        errors.append(Issue("error", "no_camera_time_overlap", f"{a} and {b} have no overlapping timestamps"))
                    else:
                        med = pm.get("median_abs_ms")
                        if med is not None and med > cfg.max_camera_skew_ms:
                            errors.append(
                                Issue(
                                    "error",
                                    "camera_skew_exceeds",
                                    f"{a} vs {b}: median nearest offset {med:.1f}ms > {cfg.max_camera_skew_ms}ms",
                                )
                            )
        metrics["camera_pair_skew_ms"] = pair_metrics
        if len(cam_names) == 1:
            infos.append(Issue("info", "single_camera", "only one camera; multi-camera skew check not applicable"))

        # top-level count consistency
        counts = meta.get("counts") or {}
        if counts:
            if counts.get("state_samples") != len(states):
                errors.append(
                    Issue(
                        "error",
                        "metadata_count_mismatch",
                        f"meta state_samples={counts.get('state_samples')} != actual {len(states)}",
                    )
                )
            if counts.get("action_requests") != len(actions):
                errors.append(
                    Issue(
                        "error",
                        "metadata_count_mismatch",
                        f"meta action_requests={counts.get('action_requests')} != actual {len(actions)}",
                    )
                )

        # Demonstration validity is deliberately strict: must be complete, explicit manual success,
        # non-aborted, non-dry-run (unless explicitly allowed), and no validation errors.
        reasons: list[str] = []
        if report.status != "completed":
            reasons.append(f"status={report.status}")
        if not report.complete:
            reasons.append("missing_complete_marker")
        if manual_abort:
            reasons.append("manual_abort")
        if report.success is not True:
            reasons.append("success_not_true")
        if report.dry_run and not cfg.allow_dry_run_demonstrations:
            reasons.append("dry_run_episode")
        if errors:
            reasons.append("validation_errors")
        report.valid_demonstration = not reasons
        report.demo_invalid_reasons = reasons
        if report.success is not True and cfg.require_success_marked:
            warnings.append(Issue("warning", "success_not_true", f"episode success={report.success!r}"))
        if report.dry_run and not cfg.allow_dry_run_demonstrations:
            warnings.append(Issue("warning", "dry_run_episode", "dry-run episode is not a real demonstration"))
        return report
