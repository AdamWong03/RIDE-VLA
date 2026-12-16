"""Real-robot dataset converter: raw episodes -> causal paired-view training samples.

Key properties (see docs/real_robot/io_contract.md):

* three raw cameras: ``external_a`` (nominal scene), ``external_b`` (perturbed scene),
  ``wrist`` (shared wrist).  Every model view has exactly two slots: ``scene`` (a or b) and
  ``wrist``; the *same* wrist observation is shared by Student/AugFM and NOSD Teacher, and
  ``same_view_teacher`` explicitly aliases the Student observation.
* samples are anchored at the expert action's actual execution timestamp
  (``actions.jsonl:t_dispatch_mono_ns``); request time is the decision time.  Only visual
  and robot-state information timestamped at or before the decision time (and thus never
  after execution) may be selected; each must be within its configured observation age.
* nominal/perturbed/wrist observations are selected by timestamps on the unified clock;
  their time skew and the physical-state difference between their nearest robot states are
  checked to pair observations near the same physical state.  Raw async data and host
  timestamps are preserved in the source episode and copied into sample metadata.
* expert action labels and action-chunk indices are preserved raw; padded tail steps are
  marked in ``action_valid_mask``.
* normalization statistics are computed only from the training split of a real-robot
  dataset; no LIBERO statistics, OSC actions, 8-D state or 180-degree rotation are used.
* ``formal`` mode rejects mock, dry-run, unexecuted, aborted or quality-invalid
  demonstrations.  ``test_only`` mode is clearly marked and writes a
  ``TEST_ONLY_DO_NOT_TRAIN`` marker; its output directory cannot be mixed with formal data.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import platform
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import openpi_adapter as oa
from .config import ValidatorConfig
from .recorder import _atomic_write_json
from .types import wall_ns_to_iso
from .validator import DatasetValidator
from .version import __version__, repo_git_commit

DATASET_SCHEMA = "nosd-real-robot-dataset/1"
TEST_ONLY_MARKER = "TEST_ONLY_DO_NOT_TRAIN"


class ConversionError(RuntimeError):
    pass


@dataclass
class ConverterConfig:
    mode: str = "formal"  # "formal" | "test_only"
    nominal_camera: str = "external_a"
    perturbed_camera: str = "external_b"
    wrist_camera: str = "wrist"
    task_id: Optional[str] = None
    instruction: Optional[str] = None  # optional shared override; otherwise from episode meta
    action_horizon: int = 10
    sample_stride: int = 1
    val_ratio: float = 0.2
    split_seed: int = 0
    val_episode_ids: Optional[list[str]] = None
    # causal observation/state window
    max_observation_age_ms: float = 250.0
    max_state_age_ms: float = 250.0
    # pairing quality thresholds
    max_camera_skew_ms: float = 100.0  # max-min across the three selected frames
    max_nominal_perturbed_skew_ms: float = 100.0
    max_wrist_scene_skew_ms: float = 100.0
    max_pair_state_joint_deg: float = 10.0
    min_valid_sample_ratio: float = 0.8
    require_all_cameras: bool = True
    max_clock_uncertainty_ms: float = 10.0
    max_clock_drift_ppm: float = 100.0

    def __post_init__(self) -> None:
        if self.mode not in ("formal", "test_only"):
            raise ValueError("mode must be 'formal' or 'test_only'")
        if int(self.action_horizon) < 1:
            raise ValueError("action_horizon must be >= 1")
        if int(self.sample_stride) < 1:
            raise ValueError("sample_stride must be >= 1")
        if not (0.0 <= float(self.val_ratio) <= 1.0):
            raise ValueError("val_ratio must be within 0..1")
        self.action_horizon = int(self.action_horizon)
        self.sample_stride = int(self.sample_stride)
        if self.val_episode_ids is not None:
            self.val_episode_ids = [str(x) for x in self.val_episode_ids]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConverterConfig":
        fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in dict(data or {}).items() if k in fields})


def load_converter_config(path: str | Path) -> ConverterConfig:
    import yaml

    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError("converter config root must be a mapping")
    if "converter" in raw and isinstance(raw["converter"], dict):
        raw = raw["converter"]
    return ConverterConfig.from_dict(raw)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _is_finite_seq(seq: Any, n: int) -> bool:
    if not isinstance(seq, (list, tuple)) or len(seq) != n:
        return False
    for v in seq:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return False
    return True


def _percentile_summary(values: list[float]) -> dict[str, Optional[float]]:
    if not values:
        return {"count": 0, "p50": None, "p95": None, "max": None, "mean": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(values)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def _discover_backends(cs: Any) -> list[str]:
    """Recursively find robot backend values in a config snapshot (supports nested merged snapshots)."""
    out: list[str] = []

    def rec(obj: Any) -> None:
        if isinstance(obj, dict):
            robot = obj.get("robot")
            if isinstance(robot, dict) and isinstance(robot.get("backend"), str):
                out.append(robot["backend"])
            for v in obj.values():
                rec(v)
        elif isinstance(obj, list):
            for v in obj:
                rec(v)

    rec(cs)
    return out


def _find_robot_cfg_entries(cs: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def rec(obj: Any) -> None:
        if isinstance(obj, dict):
            robot = obj.get("robot")
            if isinstance(robot, dict) and "backend" in robot:
                out.append(robot)
            for v in obj.values():
                rec(v)
        elif isinstance(obj, list):
            for v in obj:
                rec(v)

    rec(cs)
    return out


def _find_safety_entries(cs: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def rec(obj: Any) -> None:
        if isinstance(obj, dict):
            safety = obj.get("safety")
            if isinstance(safety, dict) and ("verified" in safety or "profile_id" in safety):
                out.append(safety)
            for v in obj.values():
                rec(v)
        elif isinstance(obj, list):
            for v in obj:
                rec(v)

    rec(cs)
    return out


class RealRobotDatasetConverter:
    def __init__(self, config: Optional[ConverterConfig] = None, validator_config: Optional[ValidatorConfig] = None) -> None:
        self.cfg = config or ConverterConfig()
        self.validator_cfg = validator_config or ValidatorConfig()
        self.camera_order = [self.cfg.nominal_camera, self.cfg.perturbed_camera, self.cfg.wrist_camera]
        if len(set(self.camera_order)) != 3:
            raise ValueError("nominal_camera, perturbed_camera and wrist_camera must be three distinct camera names")

    # ------------------------------------------------------------------ public API
    def convert(self, episodes_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
        root = Path(episodes_dir)
        if not root.is_dir():
            raise ConversionError(f"episodes directory not found: {root}")
        dirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
        return self.convert_episodes(dirs, out_dir)

    def convert_episodes(self, episode_dirs: list[str | Path], out_dir: str | Path) -> dict[str, Any]:
        out = Path(out_dir)
        self._check_output_isolation(out)
        out.mkdir(parents=True, exist_ok=True)
        created_mono, created_wall = time.monotonic_ns(), time.time_ns()
        formal = self.cfg.mode == "formal"
        discovered = [Path(p) for p in episode_dirs]
        episode_records: list[dict[str, Any]] = []
        accepted_episodes: list[dict[str, Any]] = []
        rejected_episodes: list[dict[str, Any]] = []

        for ep_dir in discovered:
            if not ep_dir.is_dir():
                episode_records.append({"episode_id": ep_dir.name, "accepted": False, "reasons": ["not_a_directory"]})
                continue
            rec = self._process_episode(ep_dir, out, formal=formal)
            episode_records.append(rec["record"])
            if rec["accepted"]:
                accepted_episodes.append(rec)
            else:
                rejected_episodes.append(rec["record"])

        if not accepted_episodes:
            reasons = {r.get("episode_id"): r.get("reasons") for r in rejected_episodes}
            raise ConversionError(
                "no eligible episodes for conversion" + (f": {json.dumps(reasons, ensure_ascii=False)}" if reasons else "")
            )

        # ---- split by complete episodes
        eligible_ids = [e["record"]["episode_id"] for e in accepted_episodes]
        train_ids, val_ids = self._assign_splits(eligible_ids)
        train_set, val_set = set(train_ids), set(val_ids)
        if train_set & val_set:
            raise ConversionError("internal leakage: episode in both train and val")
        for e in accepted_episodes:
            eid = e["record"]["episode_id"]
            e["record"]["split"] = "train" if eid in train_set else ("val" if eid in val_set else "unassigned")
        if not train_ids:
            raise ConversionError("training split is empty; cannot compute real-robot normalization statistics")

        train_samples = [s for e in accepted_episodes if e["record"]["episode_id"] in train_set for s in e["valid_samples"]]
        val_samples = [s for e in accepted_episodes if e["record"]["episode_id"] in val_set for s in e["valid_samples"]]
        if not train_samples:
            raise ConversionError("no valid training samples after pairing/alignment quality checks")

        # ---- normalization stats from training split only
        train_states_raw = np.asarray([s["state_raw"] for s in train_samples], dtype=np.float64)
        train_actions_list = []
        for s in train_samples:
            for j, act in enumerate(s["actions_raw"]):
                if s["action_valid_mask"][j]:
                    train_actions_list.append(act)
        train_actions_raw = np.asarray(train_actions_list, dtype=np.float64)
        norm_stats = oa.build_norm_stats(
            train_states_raw,
            train_actions_raw,
            metadata={
                "task_id": self._task_id(accepted_episodes),
                "instruction": self._instruction(accepted_episodes),
                "train_episode_ids": train_ids,
                "val_episode_ids": val_ids,
                "dataset_schema": DATASET_SCHEMA,
                "test_only": bool(self.cfg.mode == "test_only"),
            },
        )
        norm_stats_digest = hashlib.sha256(
            json.dumps(norm_stats, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        _atomic_write_json(out / "norm_stats.json", norm_stats)

        # ---- write split arrays + samples jsonl
        for split_name, samples in (("train", train_samples), ("val", val_samples)):
            self._write_split(out, split_name, samples, norm_stats)
        all_samples = []
        for e in accepted_episodes:
            eid = e["record"]["episode_id"]
            split = e["record"]["split"]
            for s in e["valid_samples"]:
                s["split"] = split
                s["sample"]["split"] = split
                all_samples.append(s["sample"])
        all_samples.sort(key=lambda s: (s["split"], s["episode_id"], s["action_index"]))
        _write_jsonl(out / "samples.jsonl", all_samples)
        rejected_samples = []
        for e in accepted_episodes:
            for r in e["rejected_samples"]:
                r["split"] = e["record"]["split"]
                rejected_samples.append(r)
        _write_jsonl(out / "rejected_samples.jsonl", rejected_samples)

        # ---- quality report
        quality = self._build_quality_report(
            accepted_episodes, rejected_episodes, episode_records, train_samples, val_samples, train_actions_list
        )
        _atomic_write_json(out / "quality_report.json", quality)
        (out / "quality_report.md").write_text(self._quality_markdown(quality), encoding="utf-8")

        splits = {
            "schema_version": DATASET_SCHEMA,
            "split_seed": self.cfg.split_seed,
            "val_ratio": self.cfg.val_ratio,
            "explicit_val_episode_ids": self.cfg.val_episode_ids,
            "train_episodes": train_ids,
            "val_episodes": val_ids,
            "episode_split": {e["record"]["episode_id"]: e["record"]["split"] for e in accepted_episodes},
            "samples_train": len(train_samples),
            "samples_val": len(val_samples),
            "leakage_check": "passed",
            "note": "split is assigned by complete episode; all samples of an episode stay in one split",
        }
        _atomic_write_json(out / "splits.json", splits)

        manifest: dict[str, Any] = {
            "schema_version": DATASET_SCHEMA,
            "mode": self.cfg.mode,
            "test_only": bool(self.cfg.mode == "test_only"),
            "formal": bool(formal),
            "created_mono_ns": created_mono,
            "created_wall_ns": created_wall,
            "created_iso": wall_ns_to_iso(created_wall),
            "software_version": __version__,
            "git_commit": repo_git_commit(),
            "platform": platform.platform(),
            "task_id": self._task_id(accepted_episodes),
            "instruction": self._instruction(accepted_episodes),
            "language_instruction": {
                "shared": True,
                "source": "config.instruction" if self.cfg.instruction is not None else "episode.meta.instruction",
                "value": self._instruction(accepted_episodes),
            },
            "converter_config": self.cfg.to_dict(),
            "validator_config": asdict(self.validator_cfg),
            "camera_roles": {
                "nominal_scene": self.cfg.nominal_camera,
                "perturbed_scene": self.cfg.perturbed_camera,
                "shared_wrist": self.cfg.wrist_camera,
                "camera_order": list(self.camera_order),
            },
            "observation_views": {
                "slots": ["scene", "wrist"],
                "augfm": ["perturbed_scene", "shared_wrist"],
                "nosd_student": ["perturbed_scene", "shared_wrist"],
                "nosd_teacher": ["nominal_scene", "shared_wrist"],
                "same_view_teacher": "reuse_student_observation_verbatim",
                "note": "no model view receives all three cameras; the wrist image is identical across student and teacher views",
            },
            "openpi_adapter": {
                "real_state_dim": oa.REAL_STATE_DIM,
                "real_action_dim": oa.REAL_ACTION_DIM,
                "openpi_action_dim": oa.OPENPI_ACTION_DIM,
                "state_layout": list(oa.STATE_LAYOUT),
                "action_layout": list(oa.ACTION_LAYOUT),
                "action_channel_mask": oa.openpi_action_channel_mask().tolist(),
                "normalization": "quantile_q01_q99_no_clip",
                "padding": "zero_after_normalize",
                "norm_stats_path": "norm_stats.json",
                "norm_stats_digest": norm_stats_digest,
            },
            "counts": {
                "episodes_discovered": len(episode_records),
                "episodes_accepted": len(accepted_episodes),
                "episodes_rejected": len([r for r in episode_records if not r.get("accepted")]),
                "train_episodes": len(train_ids),
                "val_episodes": len(val_ids),
                "samples_train": len(train_samples),
                "samples_val": len(val_samples),
                "samples_total": len(train_samples) + len(val_samples),
                "rejected_samples_total": len(rejected_samples),
            },
            "episodes": episode_records,
            "files": {
                "samples_jsonl": "samples.jsonl",
                "rejected_samples_jsonl": "rejected_samples.jsonl",
                "splits_json": "splits.json",
                "norm_stats_json": "norm_stats.json",
                "quality_report_json": "quality_report.json",
                "quality_report_md": "quality_report.md",
                "train_npz": "samples_train.npz",
                "val_npz": "samples_val.npz" if val_samples else None,
            },
            "isolation": {
                "test_only_marker": TEST_ONLY_MARKER if self.cfg.mode == "test_only" else None,
                "formal_training_allowed": bool(formal),
            },
        }
        _atomic_write_json(out / "manifest.json", manifest)
        if self.cfg.mode == "test_only":
            (out / TEST_ONLY_MARKER).write_text(
                "TEST ONLY OUTPUT - DO NOT USE FOR FORMAL TRAINING\n"
                "Produced by real_robot.converter with mode='test_only' (may include mock/dry-run data).\n",
                encoding="utf-8",
            )
        return manifest

    # ------------------------------------------------------------------ isolation
    def _check_output_isolation(self, out: Path) -> None:
        if not out.exists():
            return
        if not out.is_dir():
            raise ConversionError(f"output path exists and is not a directory: {out}")
        existing = list(out.iterdir())
        if self.cfg.mode == "formal" and (out / TEST_ONLY_MARKER).exists():
            raise ConversionError(
                f"refusing formal output into a TEST_ONLY directory ({TEST_ONLY_MARKER} present): {out}"
            )
        if self.cfg.mode == "test_only":
            man = out / "manifest.json"
            if man.exists():
                try:
                    old = json.loads(man.read_text(encoding="utf-8"))
                except Exception:
                    old = {}
                if old.get("formal") is True:
                    raise ConversionError("refusing test_only output in an existing formal dataset directory")
        if existing:
            raise ConversionError(f"output directory must be empty or absent to avoid mixing datasets: {out}")

    # ------------------------------------------------------------------ episode processing
    def _process_episode(self, ep_dir: Path, out: Path, *, formal: bool) -> dict[str, Any]:
        ep_id = ep_dir.name
        warnings: list[str] = []
        reasons: list[str] = []
        meta: dict[str, Any] = {}
        try:
            meta_path = ep_dir / "meta.json"
            if not meta_path.is_file():
                raise ConversionError("meta.json missing")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ConversionError("meta.json is not an object")
        except Exception as exc:
            rec = {"episode_id": ep_id, "accepted": False, "reasons": [f"invalid_meta:{exc}"], "formal_gate_reasons": [], "warnings": []}
            return {"accepted": False, "record": rec, "valid_samples": [], "rejected_samples": []}

        # validator report (always computed; formal requires clean valid_demonstration)
        try:
            vreport = DatasetValidator(self.validator_cfg).validate_episode(ep_dir)
            v_errors = [{"code": e.code, "message": e.message} for e in vreport.errors]
            v_warnings = [{"code": w.code, "message": w.message} for w in vreport.warnings]
            v_valid = bool(vreport.valid_demonstration)
            v_reasons = list(vreport.demo_invalid_reasons)
            v_metrics = vreport.metrics
        except Exception as exc:
            v_errors = [{"code": "validator_exception", "message": f"{type(exc).__name__}: {exc}"}]
            v_warnings = []
            v_valid = False
            v_reasons = ["validator_exception"]
            v_metrics = {}

        formal_gate_reasons: list[str] = []
        complete_path = ep_dir / "COMPLETE"
        if not complete_path.is_file():
            formal_gate_reasons.append("missing_complete_marker")
        if meta.get("schema_version") != "nosd-real-robot/1":
            formal_gate_reasons.append(f"unexpected_schema:{meta.get('schema_version')}")
        if meta.get("status") != "completed":
            formal_gate_reasons.append(f"episode_not_completed:{meta.get('status')}")
        if bool(meta.get("manual_abort")):
            formal_gate_reasons.append("manual_abort")
        if meta.get("success") is not True:
            formal_gate_reasons.append("success_not_marked_true")
        if bool(meta.get("dry_run")):
            formal_gate_reasons.append("dry_run_episode")
        if not bool(meta.get("write_enabled")):
            formal_gate_reasons.append("write_not_enabled")
        if not v_valid or v_errors:
            formal_gate_reasons.append("validator_not_valid_demonstration")
        # backend / synthetic / write-authorization checks from config snapshot
        cs = meta.get("config_snapshot")
        backends = _discover_backends(cs)
        if any(b == "mock" for b in backends):
            formal_gate_reasons.append("mock_backend_in_config_snapshot")
        robot_cfgs = _find_robot_cfg_entries(cs)
        if not any(bool(rc.get("allow_hardware_writes")) for rc in robot_cfgs):
            formal_gate_reasons.append("config_snapshot_hardware_writes_not_enabled")
        safety_entries = _find_safety_entries(cs)
        if not any(bool(s.get("verified")) for s in safety_entries):
            formal_gate_reasons.append("config_snapshot_safety_not_verified")
        camera_metas = meta.get("cameras") or []
        camera_sources = {str(c.get("source", "")).lower() for c in camera_metas if isinstance(c, dict)}
        if "synthetic" in camera_sources:
            formal_gate_reasons.append("synthetic_camera_in_meta")
        # clock synchronisation quality (only present in distributed/merged episodes)
        clock_sync: Optional[dict[str, Any]] = None
        dist = meta.get("distributed") if isinstance(meta.get("distributed"), dict) else {}
        cal = dist.get("timesync_calibration") if isinstance(dist, dict) else None
        if isinstance(cal, dict) and "offset_ns" in cal:
            rtt_med = float(cal.get("rtt_median_ns", 0.0) or 0.0)
            uncertainty_ms = rtt_med / 2e6
            drift_ppm = float(cal.get("drift_ppm", 0.0) or 0.0)
            res_rms = float(cal.get("residual_rms_ns", 0.0) or 0.0)
            stale = (uncertainty_ms > float(self.cfg.max_clock_uncertainty_ms)) or (
                abs(drift_ppm) > float(self.cfg.max_clock_drift_ppm)
            )
            clock_sync = {
                "scheme": cal.get("method"),
                "offset_ns": cal.get("offset_ns"),
                "offset_ms": float(cal.get("offset_ns", 0.0)) / 1e6,
                "rtt_min_ms": float(cal.get("rtt_min_ns", 0.0)) / 1e6,
                "rtt_median_ms": rtt_med / 1e6,
                "rtt_p95_ms": float(cal.get("rtt_p95_ns", 0.0)) / 1e6,
                "uncertainty_half_rtt_ms": uncertainty_ms,
                "offset_bound_min_ms": float(cal.get("offset_bound_min_ns", 0.0)) / 1e6,
                "offset_bound_max_ms": float(cal.get("offset_bound_max_ns", 0.0)) / 1e6,
                "drift_ratio": cal.get("drift_ratio"),
                "drift_ppm": drift_ppm,
                "drift_estimated": bool(cal.get("drift_estimated", True)),
                "drift_span_ms": float(cal.get("drift_span_ns", 0.0) or 0.0) / 1e6,
                "residual_rms_ms": res_rms / 1e6,
                "residual_max_ms": float(cal.get("residual_max_ns", 0.0)) / 1e6,
                "samples_used": cal.get("samples_used"),
                "samples_total": cal.get("samples_total"),
                "stale": bool(stale),
                "limits": {
                    "max_clock_uncertainty_ms": self.cfg.max_clock_uncertainty_ms,
                    "max_clock_drift_ppm": self.cfg.max_clock_drift_ppm,
                },
            }
            if stale:
                formal_gate_reasons.append(
                    f"clock_sync_quality_exceeds:uncertainty={uncertainty_ms:.2f}ms,drift={drift_ppm:.2f}ppm"
                )

        states_raw = _read_jsonl(ep_dir / "robot_state.jsonl")
        actions_raw = _read_jsonl(ep_dir / "actions.jsonl")
        if any(str(s.get("source", "")).lower() == "mock" for s in states_raw):
            formal_gate_reasons.append("mock_state_source")
        if not actions_raw:
            formal_gate_reasons.append("no_actions")
        unexecuted = []
        raw_actions_by_fields = []
        for i, a in enumerate(actions_raw):
            req = a.get("requested")
            disp = a.get("dispatched_action")
            ok_exec = bool(a.get("accepted")) and bool(a.get("dispatched")) and isinstance(a.get("t_dispatch_mono_ns"), int) and isinstance(disp, dict)
            if not ok_exec or bool(a.get("dry_run")):
                unexecuted.append(i)
            if not (isinstance(req, dict) and _is_finite_seq(req.get("joint_targets_deg"), 6) and isinstance(req.get("gripper_target"), (int, float)) and not isinstance(req.get("gripper_target"), bool)):
                raw_actions_by_fields.append(i)
            if not isinstance(a.get("t_request_mono_ns"), int):
                unexecuted.append(i)
        if unexecuted:
            formal_gate_reasons.append(f"unexecuted_or_unaccepted_actions:{len(unexecuted)}")
        if raw_actions_by_fields:
            formal_gate_reasons.append(f"invalid_action_records:{len(raw_actions_by_fields)}")
        if any(a.get("accepted") and not a.get("dispatched") for a in actions_raw):
            formal_gate_reasons.append("accepted_action_not_dispatched")

        required_cams = {
            "nominal": self.cfg.nominal_camera,
            "perturbed": self.cfg.perturbed_camera,
            "wrist": self.cfg.wrist_camera,
        }
        cam_frames: dict[str, list[dict[str, Any]]] = {}
        for role, cam_name in required_cams.items():
            cam_dir = ep_dir / f"camera_{cam_name}"
            idx_path = cam_dir / "frames.jsonl"
            if not idx_path.is_file():
                formal_gate_reasons.append(f"missing_camera_{cam_name}")
                cam_frames[cam_name] = []
                continue
            rows = _read_jsonl(idx_path)
            valid_rows = []
            for fr in rows:
                t = fr.get("t_capture_mono_ns")
                if not isinstance(t, int) or isinstance(t, bool):
                    continue
                fn = fr.get("filename")
                if not isinstance(fn, str):
                    continue
                p = (cam_dir / fn).resolve()
                try:
                    p.relative_to(cam_dir.resolve())
                except ValueError:
                    continue
                valid_rows.append(
                    {
                        "t_capture_mono_ns": t,
                        "frame_index": fr.get("frame_index"),
                        "filename": fn,
                        "abs_path": p,
                        "rel_path": f"camera_{cam_name}/{fn}",
                        "t_capture_host_mono_ns": fr.get("t_capture_host_mono_ns"),
                        "timestamp_source": fr.get("timestamp_source"),
                        "record": fr,
                    }
                )
            valid_rows.sort(key=lambda r: r["t_capture_mono_ns"])
            cam_frames[cam_name] = valid_rows
            if not valid_rows:
                formal_gate_reasons.append(f"camera_no_valid_frames_{cam_name}")

        if formal and formal_gate_reasons:
            reasons = [f"formal_gate:{r}" for r in formal_gate_reasons]
        if formal and not formal_gate_reasons and not v_valid:
            reasons.append("formal_gate:validator_not_valid")

        rec: dict[str, Any] = {
            "episode_id": ep_id,
            "accepted": False,
            "task_id": meta.get("task_id"),
            "instruction": meta.get("instruction"),
            "status": meta.get("status"),
            "success": meta.get("success"),
            "dry_run": meta.get("dry_run"),
            "write_enabled": meta.get("write_enabled"),
            "manual_abort": meta.get("manual_abort"),
            "clock_sync": clock_sync,
            "reasons": [],
            "formal_gate_reasons": formal_gate_reasons,
            "warnings": warnings,
            "validator": {
                "valid_demonstration": v_valid,
                "errors": v_errors,
                "warnings": v_warnings,
                "demo_invalid_reasons": v_reasons,
            },
        }
        result_base = {"accepted": False, "record": rec, "valid_samples": [], "rejected_samples": []}
        if reasons:
            rec["reasons"] = reasons
            rec["candidates"] = 0
            rec["valid_samples"] = 0
            rec["valid_sample_ratio"] = 0.0
            return result_base

        # ---- build state/action/camera data structures
        states: list[dict[str, Any]] = []
        for idx, s in enumerate(states_raw):
            t = s.get("t_mono_ns")
            joints = s.get("joints_deg")
            g = s.get("gripper_value")
            if not isinstance(t, int) or not _is_finite_seq(joints, 6) or g is None or isinstance(g, bool) or not isinstance(g, (int, float)) or not math.isfinite(float(g)):
                warnings.append(f"skipped_invalid_state_record:{idx}")
                continue
            vec = [float(v) for v in joints] + [float(g)]
            states.append({"t_mono_ns": t, "state_raw": vec, "seq": s.get("seq"), "record": s})
        states.sort(key=lambda s: s["t_mono_ns"])
        state_times = [s["t_mono_ns"] for s in states]
        if not states:
            rec["reasons"] = ["no_valid_state_samples"]
            rec["candidates"] = 0
            rec["valid_samples"] = 0
            rec["valid_sample_ratio"] = 0.0
            return result_base

        executed: list[dict[str, Any]] = []
        for file_idx, a in enumerate(actions_raw):
            req = a.get("requested")
            disp = a.get("dispatched_action")
            if not (
                bool(a.get("accepted"))
                and bool(a.get("dispatched"))
                and not bool(a.get("dry_run"))
                and isinstance(a.get("t_dispatch_mono_ns"), int)
                and isinstance(disp, dict)
                and isinstance(req, dict)
                and _is_finite_seq(req.get("joint_targets_deg"), 6)
                and _is_finite_seq(disp.get("joint_targets_deg"), 6)
                and isinstance(req.get("gripper_target"), (int, float))
                and not isinstance(req.get("gripper_target"), bool)
                and isinstance(disp.get("gripper_target"), (int, float))
                and not isinstance(disp.get("gripper_target"), bool)
            ):
                continue
            req_vec = [float(v) for v in req["joint_targets_deg"]] + [float(req["gripper_target"])]
            disp_vec = [float(v) for v in disp["joint_targets_deg"]] + [float(disp["gripper_target"])]
            executed.append(
                {
                    "file_index": file_idx,
                    "seq": a.get("seq", file_idx),
                    "t_request_mono_ns": a.get("t_request_mono_ns"),
                    "t_validate_mono_ns": a.get("t_validate_mono_ns"),
                    "t_dispatch_mono_ns": int(a["t_dispatch_mono_ns"]),
                    "t_request_wall_ns": a.get("t_request_wall_ns"),
                    "t_dispatch_wall_ns": a.get("t_dispatch_wall_ns"),
                    "requested_raw": req_vec,
                    "dispatched_raw": disp_vec,
                    "equal_requested_dispatched": req_vec == disp_vec,
                    "record": a,
                }
            )
        executed.sort(key=lambda a: (a["t_dispatch_mono_ns"], a["file_index"]))
        n_candidates = len(range(0, len(executed), self.cfg.sample_stride)) if executed else 0
        if n_candidates == 0:
            rec["reasons"] = ["no_executed_actions"]
            rec["candidates"] = 0
            rec["valid_samples"] = 0
            rec["valid_sample_ratio"] = 0.0
            return result_base

        cam_times = {name: [r["t_capture_mono_ns"] for r in rows] for name, rows in cam_frames.items()}
        instruction = self.cfg.instruction if self.cfg.instruction is not None else str(meta.get("instruction") or "")
        if self.cfg.task_id is not None and str(meta.get("task_id")) != str(self.cfg.task_id):
            warnings.append(f"episode_task_id_differs:{meta.get('task_id')}")
        if not instruction:
            if formal:
                rec["reasons"] = ["missing_instruction"]
                rec["candidates"] = n_candidates
                rec["valid_samples"] = 0
                rec["valid_sample_ratio"] = 0.0
                return result_base
            warnings.append("empty_instruction")

        valid_samples: list[dict[str, Any]] = []
        rejected_samples: list[dict[str, Any]] = []
        sample_metrics: list[dict[str, Any]] = []
        for sample_idx, i in enumerate(range(0, len(executed), self.cfg.sample_stride)):
            act = executed[i]
            sample_id = f"{ep_id}:{i:06d}"
            t_exec = act["t_dispatch_mono_ns"]
            t_req = act["t_request_mono_ns"]
            reasons_s: list[str] = []
            if not isinstance(t_req, int):
                reasons_s.append("missing_request_time")
                cutoff = t_exec
            else:
                if t_req > t_exec:
                    warnings.append(f"request_after_dispatch:{sample_id}")
                cutoff = min(t_req, t_exec)
            # causal state: latest at or before cutoff
            sidx = bisect.bisect_right(state_times, cutoff) - 1
            state_sel = None
            if sidx < 0:
                reasons_s.append("no_state_before_decision")
            else:
                cand = states[sidx]
                state_age_ms = (cutoff - cand["t_mono_ns"]) / 1e6
                if state_age_ms > self.cfg.max_state_age_ms + 1e-9:
                    reasons_s.append(f"state_too_old_for_decision:{state_age_ms:.1f}ms")
                else:
                    state_sel = cand
            # causal camera frames: latest capture <= cutoff and within max age
            frame_sel: dict[str, Optional[dict[str, Any]]] = {}
            frame_ages: dict[str, float] = {}
            for role, cam_name in required_cams.items():
                times = cam_times.get(cam_name, [])
                rows = cam_frames.get(cam_name, [])
                fidx = bisect.bisect_right(times, cutoff) - 1
                if fidx < 0:
                    frame_sel[cam_name] = None
                    reasons_s.append(f"no_frame_before_decision:{cam_name}")
                    continue
                fr = rows[fidx]
                age_ms = (cutoff - fr["t_capture_mono_ns"]) / 1e6
                frame_ages[cam_name] = age_ms
                if age_ms > self.cfg.max_observation_age_ms + 1e-9:
                    reasons_s.append(f"frame_too_old:{cam_name}:{age_ms:.1f}ms")
                    frame_sel[cam_name] = None
                    continue
                if not fr["abs_path"].is_file():
                    reasons_s.append(f"frame_file_missing:{cam_name}")
                    frame_sel[cam_name] = None
                    continue
                frame_sel[cam_name] = fr

            skews: dict[str, float] = {}
            if all(frame_sel.get(c) is not None for c in self.camera_order):
                ta = frame_sel[self.cfg.nominal_camera]["t_capture_mono_ns"]
                tb = frame_sel[self.cfg.perturbed_camera]["t_capture_mono_ns"]
                tw = frame_sel[self.cfg.wrist_camera]["t_capture_mono_ns"]
                sk_ab = abs(ta - tb) / 1e6
                sk_aw = abs(ta - tw) / 1e6
                sk_bw = abs(tb - tw) / 1e6
                triplet = (max(ta, tb, tw) - min(ta, tb, tw)) / 1e6
                skews = {
                    "nominal_perturbed_ms": sk_ab,
                    "nominal_wrist_ms": sk_aw,
                    "perturbed_wrist_ms": sk_bw,
                    "triplet_max_min_ms": triplet,
                }
                if sk_ab > self.cfg.max_nominal_perturbed_skew_ms + 1e-9:
                    reasons_s.append(f"nominal_perturbed_skew_exceeds:{sk_ab:.2f}ms")
                if max(sk_aw, sk_bw) > self.cfg.max_wrist_scene_skew_ms + 1e-9:
                    reasons_s.append(f"wrist_scene_skew_exceeds:{max(sk_aw, sk_bw):.2f}ms")
                if triplet > self.cfg.max_camera_skew_ms + 1e-9:
                    reasons_s.append(f"camera_triplet_skew_exceeds:{triplet:.2f}ms")

            # physical state consistency near the three frame timestamps
            pair_state_delta = None
            state_at_frame: dict[str, Optional[dict[str, Any]]] = {}
            if all(frame_sel.get(c) is not None for c in self.camera_order):
                frame_states = []
                for cam_name in self.camera_order:
                    ft = frame_sel[cam_name]["t_capture_mono_ns"]  # type: ignore[index]
                    j = bisect.bisect_left(state_times, ft)
                    best = None
                    best_dt = None
                    for cand_idx in (j - 1, j):
                        if 0 <= cand_idx < len(states):
                            dt = abs(state_times[cand_idx] - ft)
                            if best_dt is None or dt < best_dt:
                                best_dt = dt
                                best = states[cand_idx]
                    if best is None or best_dt is None or best_dt > int(self.cfg.max_state_age_ms * 1e6):
                        reasons_s.append(f"no_state_near_frame:{cam_name}")
                        state_at_frame[cam_name] = None
                    else:
                        state_at_frame[cam_name] = best
                        frame_states.append(best)
                if len(frame_states) == 3:
                    joints_mat = np.asarray([s["state_raw"][:6] for s in frame_states], dtype=np.float64)
                    pair_state_delta = float(np.max(np.ptp(joints_mat, axis=0)))
                    if state_sel is not None:
                        pair_state_delta = max(
                            pair_state_delta,
                            float(np.max(np.abs(joints_mat - np.asarray(state_sel["state_raw"][:6], dtype=np.float64)))),
                        )
                    if pair_state_delta > self.cfg.max_pair_state_joint_deg + 1e-9:
                        reasons_s.append(f"pair_state_mismatch:{pair_state_delta:.2f}deg")

            # build chunk labels and view observations only if causal selections exist
            metrics_s: dict[str, Any] = {
                "sample_id": sample_id,
                "action_index": i,
                "decision_mono_ns": cutoff,
                "execution_mono_ns": t_exec,
                "state_mono_ns": state_sel["t_mono_ns"] if state_sel else None,
                "frame_ages_ms": frame_ages,
                "camera_skews_ms": skews,
                "pair_state_joint_delta_deg": pair_state_delta,
            }
            if state_sel is not None and frame_ages:
                metrics_s["image_action_decision_skew_ms"] = max(frame_ages.values())
                metrics_s["state_action_decision_skew_ms"] = (cutoff - state_sel["t_mono_ns"]) / 1e6
                if state_sel is not None and all(frame_sel.get(c) is not None for c in self.camera_order):
                    metrics_s["image_state_skew_ms"] = max(
                        abs(frame_sel[c]["t_capture_mono_ns"] - state_sel["t_mono_ns"]) / 1e6  # type: ignore[index]
                        for c in self.camera_order
                    )
                    metrics_s["image_action_execution_skew_ms"] = max(
                        abs(t_exec - frame_sel[c]["t_capture_mono_ns"]) / 1e6  # type: ignore[index]
                        for c in self.camera_order
                    )
                metrics_s["state_action_execution_skew_ms"] = abs(t_exec - state_sel["t_mono_ns"]) / 1e6

            if reasons_s:
                rejected_samples.append(
                    {
                        "sample_id": sample_id,
                        "episode_id": ep_id,
                        "action_index": i,
                        "reasons": reasons_s,
                        "metrics": metrics_s,
                        "camera_valid_mask": {
                            c: bool(frame_sel.get(c) is not None) for c in self.camera_order
                        },
                    }
                )
                continue

            assert state_sel is not None
            # action chunk from consecutive executed actions
            H = self.cfg.action_horizon
            chunk_raw = []
            chunk_indices = []
            chunk_mask = []
            for j in range(H):
                pos = i + j
                if pos < len(executed):
                    a_j = executed[pos]
                    chunk_raw.append(list(a_j["requested_raw"]))
                    chunk_indices.append(a_j["seq"])
                    chunk_mask.append(True)
                else:
                    a_j = executed[-1]
                    chunk_raw.append(list(a_j["requested_raw"]))
                    chunk_indices.append(a_j["seq"])
                    chunk_mask.append(False)
            chunk_arr = np.asarray(chunk_raw, dtype=np.float64)
            if not np.all(np.isfinite(chunk_arr)):
                rejected_samples.append(
                    {
                        "sample_id": sample_id,
                        "episode_id": ep_id,
                        "action_index": i,
                        "reasons": ["non_finite_action_chunk"],
                        "metrics": metrics_s,
                    }
                )
                continue

            def _frame_entry(cam_name: str, slot: str) -> dict[str, Any]:
                fr = frame_sel[cam_name]
                assert fr is not None
                try:
                    rel = os.path.relpath(fr["abs_path"], out)
                except Exception:
                    rel = str(fr["abs_path"])
                return {
                    "slot": slot,
                    "camera": cam_name,
                    "image_path": rel.replace("\\", "/"),
                    "episode_relative_path": fr["rel_path"],
                    "frame_index": fr["frame_index"],
                    "t_capture_mono_ns": fr["t_capture_mono_ns"],
                    "t_capture_host_mono_ns": fr.get("t_capture_host_mono_ns"),
                    "timestamp_source": fr.get("timestamp_source"),
                }

            wrist_entry = _frame_entry(self.cfg.wrist_camera, "wrist")
            student_scene = _frame_entry(self.cfg.perturbed_camera, "scene")
            teacher_scene = _frame_entry(self.cfg.nominal_camera, "scene")
            student_view = [student_scene, wrist_entry]
            teacher_view = [teacher_scene, dict(wrist_entry)]
            source_frames = {
                self.cfg.nominal_camera: teacher_scene,
                self.cfg.perturbed_camera: student_scene,
                self.cfg.wrist_camera: wrist_entry,
            }
            valid_mask = [True, True, True]
            sample_json = {
                "sample_id": sample_id,
                "episode_id": ep_id,
                "task_id": self.cfg.task_id if self.cfg.task_id is not None else meta.get("task_id"),
                "instruction": instruction,
                "episode_instruction": meta.get("instruction"),
                "action_index": i,
                "action_file_index": act["file_index"],
                "action_seq": act["seq"],
                "action_chunk": {
                    "start_index": act["seq"],
                    "indices": chunk_indices,
                    "valid_mask": chunk_mask,
                    "horizon": H,
                    "pad_length": sum(1 for v in chunk_mask if not v),
                },
                "raw_expert_action": list(act["requested_raw"]),
                "raw_dispatched_action": list(act["dispatched_raw"]),
                "action_equal_requested_dispatched": act["equal_requested_dispatched"],
                "camera_order": list(self.camera_order),
                "camera_valid_mask": {"list": valid_mask, "by_camera": {c: True for c in self.camera_order}},
                "views": {
                    "slots": ["scene", "wrist"],
                    "student": student_view,
                    "teacher_nominal": teacher_view,
                    "same_view_teacher": "student",
                },
                "source_frames": source_frames,
                "timestamps": {
                    "t_request_mono_ns": t_req,
                    "t_validate_mono_ns": act["t_validate_mono_ns"],
                    "t_dispatch_mono_ns": t_exec,
                    "t_decision_cutoff_mono_ns": cutoff,
                    "t_state_mono_ns": state_sel["t_mono_ns"],
                    "t_capture_mono_ns": {
                        c: frame_sel[c]["t_capture_mono_ns"] for c in self.camera_order  # type: ignore[index]
                    },
                    "t_capture_host_mono_ns": {
                        c: frame_sel[c].get("t_capture_host_mono_ns") for c in self.camera_order  # type: ignore[index]
                    },
                },
                "skews_ms": {
                    "nominal_perturbed": skews.get("nominal_perturbed_ms"),
                    "wrist_scene_max": max(skews.get("nominal_wrist_ms", 0.0), skews.get("perturbed_wrist_ms", 0.0)),
                    "camera_triplet": skews.get("triplet_max_min_ms"),
                    "image_action_decision": metrics_s.get("image_action_decision_skew_ms"),
                    "image_action_execution": metrics_s.get("image_action_execution_skew_ms"),
                    "image_state": metrics_s.get("image_state_skew_ms"),
                    "state_action_decision": metrics_s.get("state_action_decision_skew_ms"),
                    "state_action_execution": metrics_s.get("state_action_execution_skew_ms"),
                },
                "pair_state_joint_delta_deg": pair_state_delta,
                "instruction_shared": True,
            }
            sample_data = {
                "sample_id": sample_id,
                "episode_id": ep_id,
                "action_index": i,
                "state_raw": state_sel["state_raw"],
                "state_seq": state_sel.get("seq"),
                "actions_raw": chunk_arr.tolist(),
                "action_valid_mask": chunk_mask,
                "action_chunk_indices": chunk_indices,
                "camera_valid_mask": valid_mask,
                "decision_mono_ns": cutoff,
                "execution_mono_ns": t_exec,
                "state_mono_ns": state_sel["t_mono_ns"],
                "sample": sample_json,
                "metrics": metrics_s,
            }
            valid_samples.append(sample_data)
            sample_metrics.append(metrics_s)

        rec["candidates"] = n_candidates
        rec["valid_samples"] = len(valid_samples)
        rec["rejected_samples"] = len(rejected_samples)
        rec["valid_sample_ratio"] = (len(valid_samples) / n_candidates) if n_candidates else 0.0
        rec["camera_stats"] = self._episode_camera_stats(meta, cam_frames, ep_dir)
        rec["sample_quality"] = self._summarize_metrics(sample_metrics)
        if formal and rec["valid_sample_ratio"] + 1e-12 < self.cfg.min_valid_sample_ratio:
            rec["reasons"] = [
                f"valid_sample_ratio_below_threshold:{rec['valid_sample_ratio']:.3f}<{self.cfg.min_valid_sample_ratio:.3f}"
            ]
            rec["accepted"] = False
            return {"accepted": False, "record": rec, "valid_samples": [], "rejected_samples": rejected_samples}
        if not valid_samples:
            rec["reasons"] = ["no_valid_aligned_samples"]
            rec["accepted"] = False
            return {"accepted": False, "record": rec, "valid_samples": [], "rejected_samples": rejected_samples}
        rec["accepted"] = True
        rec["reasons"] = []
        return {"accepted": True, "record": rec, "valid_samples": valid_samples, "rejected_samples": rejected_samples}

    # ------------------------------------------------------------------ helpers
    def _task_id(self, accepted: list[dict[str, Any]]) -> Optional[str]:
        if self.cfg.task_id is not None:
            return self.cfg.task_id
        ids = sorted({str(e["record"].get("task_id")) for e in accepted if e["record"].get("task_id")})
        return ids[0] if len(ids) == 1 else (",".join(ids) if ids else None)

    def _instruction(self, accepted: list[dict[str, Any]]) -> str:
        if self.cfg.instruction is not None:
            return str(self.cfg.instruction)
        vals = {str(s["sample"].get("instruction") or "") for e in accepted for s in e["valid_samples"]}
        vals.discard("")
        if len(vals) == 1:
            return next(iter(vals))
        return next(iter(sorted(vals))) if vals else ""

    def _assign_splits(self, episode_ids: list[str]) -> tuple[list[str], list[str]]:
        ids = sorted(str(x) for x in episode_ids)
        if self.cfg.val_episode_ids is not None:
            val = [x for x in self.cfg.val_episode_ids if x in set(ids)]
            unknown = [x for x in self.cfg.val_episode_ids if x not in set(ids)]
            if unknown:
                raise ConversionError(f"val_episode_ids not in accepted episodes: {unknown}")
            train = [x for x in ids if x not in set(val)]
            if not train:
                raise ConversionError("explicit val_episode_ids leave no training episodes")
            return train, val
        n = len(ids)
        ratio = float(self.cfg.val_ratio)
        if ratio <= 0.0:
            return ids, []
        if ratio >= 1.0:
            raise ConversionError("val_ratio=1.0 leaves no training episodes for norm stats")
        n_val = int(round(n * ratio))
        if n == 1:
            n_val = 0
        elif n_val < 1:
            n_val = 1
        elif n_val > n - 1:
            n_val = n - 1
        ranked = sorted(
            ids, key=lambda eid: hashlib.sha256(f"{self.cfg.split_seed}:{eid}".encode("utf-8")).hexdigest()
        )
        val = sorted(ranked[:n_val])
        train = sorted(ranked[n_val:])
        return train, val

    def _episode_camera_stats(self, meta: dict[str, Any], cam_frames: dict[str, list[dict[str, Any]]], ep_dir: Path) -> dict[str, Any]:
        meta_counts = ((meta.get("counts") or {}).get("cameras") or {}) if isinstance(meta, dict) else {}
        out: dict[str, Any] = {}
        for cam_name, rows in cam_frames.items():
            frames = len(rows)
            dropped_capture = sum(int((r.get("record") or {}).get("dropped_since_prev", 0) or 0) for r in rows)
            qdrop = int((meta_counts.get(cam_name) or {}).get("frames_queue_dropped", 0) or 0) if isinstance(meta_counts.get(cam_name), dict) else 0
            total_dropped = dropped_capture + qdrop
            out[cam_name] = {
                "frames_valid": frames,
                "capture_dropped_sum": dropped_capture,
                "queue_dropped": qdrop,
                "dropped_total": total_dropped,
                "dropped_rate": (total_dropped / (frames + total_dropped)) if (frames + total_dropped) > 0 else None,
            }
        return out

    def _summarize_metrics(self, metrics: list[dict[str, Any]]) -> dict[str, Any]:
        def vals(key: str) -> list[float]:
            return [float(m[key]) for m in metrics if isinstance(m.get(key), (int, float))]

        pair_ab = [m["camera_skews_ms"]["nominal_perturbed_ms"] for m in metrics if m.get("camera_skews_ms", {}).get("nominal_perturbed_ms") is not None]
        pair_wrist = []
        triplet = []
        for m in metrics:
            cs = m.get("camera_skews_ms") or {}
            if cs.get("nominal_wrist_ms") is not None and cs.get("perturbed_wrist_ms") is not None:
                pair_wrist.append(max(cs["nominal_wrist_ms"], cs["perturbed_wrist_ms"]))
            if cs.get("triplet_max_min_ms") is not None:
                triplet.append(cs["triplet_max_min_ms"])
        return {
            "camera_pair_skew_ms": _percentile_summary(pair_ab),
            "wrist_scene_skew_ms": _percentile_summary(pair_wrist),
            "camera_triplet_skew_ms": _percentile_summary(triplet),
            "image_state_skew_ms": _percentile_summary(vals("image_state_skew_ms")),
            "image_action_decision_skew_ms": _percentile_summary(vals("image_action_decision_skew_ms")),
            "image_action_execution_skew_ms": _percentile_summary(vals("image_action_execution_skew_ms")),
            "state_action_decision_skew_ms": _percentile_summary(vals("state_action_decision_skew_ms")),
            "state_action_execution_skew_ms": _percentile_summary(vals("state_action_execution_skew_ms")),
            "pair_state_joint_delta_deg": _percentile_summary(vals("pair_state_joint_delta_deg")),
        }

    def _build_quality_report(
        self,
        accepted: list[dict[str, Any]],
        rejected_eps: list[dict[str, Any]],
        episode_records: list[dict[str, Any]],
        train_samples: list[dict[str, Any]],
        val_samples: list[dict[str, Any]],
        train_actions_list: list[list[float]],
    ) -> dict[str, Any]:
        all_valid = train_samples + val_samples
        metrics = [s["metrics"] for s in all_valid]
        summary = self._summarize_metrics(metrics)
        # camera dropped rates across accepted episodes
        cam_drop: dict[str, dict[str, Any]] = {}
        for cam_name in self.camera_order:
            frames = 0
            dropped = 0
            rates = []
            for e in accepted:
                st = (e["record"].get("camera_stats") or {}).get(cam_name)
                if not st:
                    continue
                frames += int(st.get("frames_valid", 0))
                dropped += int(st.get("dropped_total", 0))
                if st.get("dropped_rate") is not None:
                    rates.append(float(st["dropped_rate"]))
            cam_drop[cam_name] = {
                "frames_valid_accepted_episodes": frames,
                "dropped_total_accepted_episodes": dropped,
                "dropped_rate": (dropped / (frames + dropped)) if (frames + dropped) > 0 else None,
                "episode_dropped_rate_max": max(rates) if rates else None,
            }
        candidates_total = sum(int(e["record"].get("candidates", 0)) for e in accepted)
        valid_total = len(all_valid)
        # clock sync quality from accepted episodes (distributed/merged episodes only)
        clock_entries = [e["record"].get("clock_sync") for e in accepted if e["record"].get("clock_sync")]
        clock_summary = None
        if clock_entries:
            def _cl(key: str) -> dict[str, Any]:
                vals = [float(c[key]) for c in clock_entries if isinstance(c.get(key), (int, float))]
                return _percentile_summary(vals)
            clock_summary = {
                "episodes_with_calibration": len(clock_entries),
                "offset_ms": _cl("offset_ms"),
                "rtt_median_ms": _cl("rtt_median_ms"),
                "uncertainty_half_rtt_ms": _cl("uncertainty_half_rtt_ms"),
                "drift_ppm": _cl("drift_ppm"),
                "residual_rms_ms": _cl("residual_rms_ms"),
                "required_recalibration": sorted({str(c.get("calibration_id")) for c in clock_entries if c.get("stale")}),
            }
        return {
            "schema_version": DATASET_SCHEMA,
            "mode": self.cfg.mode,
            "test_only": bool(self.cfg.mode == "test_only"),
            "generated_iso": wall_ns_to_iso(time.time_ns()),
            "counts": {
                "episodes_discovered": len(episode_records),
                "episodes_accepted": len(accepted),
                "episodes_rejected": len([r for r in episode_records if not r.get("accepted")]),
                "candidate_executed_actions": candidates_total,
                "valid_samples_total": valid_total,
                "valid_sample_ratio": (valid_total / candidates_total) if candidates_total > 0 else None,
                "samples_train": len(train_samples),
                "samples_val": len(val_samples),
            },
            "skew_summary_ms": summary,
            "camera_drop_quality": cam_drop,
            "clock_sync_quality": clock_summary,
            "action_valid_steps_train": len(train_actions_list),
            "episodes": episode_records,
        }

    def _quality_markdown(self, q: dict[str, Any]) -> str:
        lines = [
            "# Real-robot dataset quality report",
            "",
            f"- Mode: `{q['mode']}` (test_only={q['test_only']})",
            f"- Accepted episodes: {q['counts']['episodes_accepted']} / {q['counts']['episodes_discovered']}",
            f"- Valid samples: {q['counts']['valid_samples_total']} / candidates {q['counts']['candidate_executed_actions']}"
            f" (ratio={q['counts']['valid_sample_ratio']})",
            f"- Train / val samples: {q['counts']['samples_train']} / {q['counts']['samples_val']}",
            "",
            "## Skew summary (ms)",
            "",
            "| metric | n | p50 | p95 | max | mean |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for key, stats in q["skew_summary_ms"].items():
            def f(v):
                return "—" if v is None else f"{v:.3f}"
            lines.append(
                f"| {key} | {stats['count']} | {f(stats['p50'])} | {f(stats['p95'])} | {f(stats['max'])} | {f(stats['mean'])} |"
            )
        lines += ["", "## Camera drop quality", "", "| camera | frames | dropped | rate |", "|---|---:|---:|---:|"]
        for cam, st in q["camera_drop_quality"].items():
            lines.append(
                f"| {cam} | {st['frames_valid_accepted_episodes']} | {st['dropped_total_accepted_episodes']} | {st['dropped_rate']} |"
            )
        lines += ["", "## Episodes", "", "| episode | accepted | split | valid/candidates | reasons |", "|---|---|---|---:|---|"]
        for e in q["episodes"]:
            lines.append(
                f"| {e.get('episode_id')} | {e.get('accepted')} | {e.get('split','-')} | "
                f"{e.get('valid_samples',0)}/{e.get('candidates',0)} | {'; '.join(e.get('reasons') or [])} |"
            )
        if q["test_only"]:
            lines += ["", "> TEST ONLY OUTPUT - DO NOT USE FOR FORMAL TRAINING"]
        return "\n".join(lines) + "\n"

    def _write_split(self, out: Path, split_name: str, samples: list[dict[str, Any]], norm_stats: dict[str, Any]) -> None:
        n = len(samples)
        if n == 0:
            return
        H = self.cfg.action_horizon
        state_raw = np.zeros((n, oa.REAL_STATE_DIM), dtype=np.float32)
        actions_raw = np.zeros((n, H, oa.REAL_ACTION_DIM), dtype=np.float32)
        action_valid = np.zeros((n, H), dtype=bool)
        camera_valid = np.zeros((n, 3), dtype=bool)
        action_indices = np.zeros((n,), dtype=np.int64)
        action_chunk_indices = np.zeros((n, H), dtype=np.int64)
        decision_ns = np.zeros((n,), dtype=np.int64)
        execution_ns = np.zeros((n,), dtype=np.int64)
        state_ns = np.zeros((n,), dtype=np.int64)
        state_norm32 = np.zeros((n, oa.OPENPI_ACTION_DIM), dtype=np.float32)
        actions_norm32 = np.zeros((n, H, oa.OPENPI_ACTION_DIM), dtype=np.float32)
        for i, s in enumerate(samples):
            state_raw[i] = np.asarray(s["state_raw"], dtype=np.float32)
            actions_raw[i] = np.asarray(s["actions_raw"], dtype=np.float32)
            action_valid[i] = np.asarray(s["action_valid_mask"], dtype=bool)
            camera_valid[i] = np.asarray(s["camera_valid_mask"], dtype=bool)
            action_indices[i] = int(s["action_index"])
            action_chunk_indices[i] = np.asarray(s["action_chunk_indices"], dtype=np.int64)
            decision_ns[i] = int(s["decision_mono_ns"])
            execution_ns[i] = int(s["execution_mono_ns"])
            state_ns[i] = int(s["state_mono_ns"])
            state_norm32[i] = oa.to_openpi_state(np.asarray(s["state_raw"], dtype=np.float64), norm_stats).astype(np.float32)
            actions_norm32[i] = oa.to_openpi_actions(np.asarray(s["actions_raw"], dtype=np.float64), norm_stats).astype(np.float32)
        np.savez_compressed(
            out / f"samples_{split_name}.npz",
            state_raw=state_raw,
            actions_raw=actions_raw,
            action_valid_mask=action_valid,
            camera_valid_mask=camera_valid,
            action_indices=action_indices,
            action_chunk_indices=action_chunk_indices,
            decision_mono_ns=decision_ns,
            execution_mono_ns=execution_ns,
            state_mono_ns=state_ns,
            openpi_state_norm32=state_norm32,
            openpi_actions_norm32=actions_norm32,
            openpi_action_channel_mask=oa.openpi_action_channel_mask(),
            camera_order=np.asarray(self.camera_order),
        )
