"""Real-robot data/normalisation contract and loader for AEFD training.

This module is the only bridge between the ``real_robot`` distributed acquisition data and the
``aefd`` trainer.  It deliberately does not use LIBERO's ``DatasetSpace``, state layout, action
layout, 180-degree image rotation or paraphrase bank.

Camera/action contract for the JetCobot three-camera setup
-----------------------------------------------------------
* AugFM and NOSD/AEFD Student see ``external_b`` (perturbed scene) + ``wrist``.
* NOSD/AEFD Teacher sees ``external_a`` (nominal scene) + the *same* ``wrist`` image.
* Same-view Teacher reuses the exact Student observation object (handled by ``aefd.objective``).
* The shared wrist slot is never touched by online augmentation (handled by passing
  ``augment_slots=(True, False)`` to ``aefd.objective.direct_step``; this module sets that contract).
* Images are decoded RGB and aspect-preserving resize-padded to 224x224 with **no rotation**.
* State is raw 7-D (6 joints deg + gripper feedback), quantile-normalised once in
  ``RealRobotInputs`` (OpenPI formula) and zero-padded to 32.
* Actions are raw 7-D (6 joint targets deg + gripper target), quantile-normalised without clipping
  on the 7 channels and zero-padded to 32 **after** normalisation.  The model keeps the normal
  AEFD definitions: FM loss over all 32 channels, SD loss over the first 7 channels.
* Formal training only accepts converter output with ``mode == "formal"``; ``test_only``,
  ``TEST_ONLY_DO_NOT_TRAIN``, mock/dry-run/unqualified accepted episodes and malformed contracts
  are rejected.  The explicit ``allow_test_only=True`` path exists only for isolated interface
  verification and is never selected by the trainer.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DATASET_SCHEMA = "nosd-real-robot-dataset/1"
TEST_ONLY_MARKER = "TEST_ONLY_DO_NOT_TRAIN"
REAL_STATE_DIM = 7
REAL_ACTION_DIM = 7
MODEL_ACTION_DIM = 32
REAL_ROBOT_AUGMENT_SLOTS = (True, False)  # scene slot may be augmented; shared wrist (slot 1) never
CAMERA_ORDER = ("external_a", "external_b", "wrist")
STATE_LAYOUT = (
    "joint_1_deg",
    "joint_2_deg",
    "joint_3_deg",
    "joint_4_deg",
    "joint_5_deg",
    "joint_6_deg",
    "gripper_feedback",
)
ACTION_LAYOUT = (
    "joint_1_target_deg",
    "joint_2_target_deg",
    "joint_3_target_deg",
    "joint_4_target_deg",
    "joint_5_target_deg",
    "joint_6_target_deg",
    "gripper_target",
)
EXPECTED_VIEWS = {
    "slots": ["scene", "wrist"],
    "augfm": ["perturbed_scene", "shared_wrist"],
    "nosd_student": ["perturbed_scene", "shared_wrist"],
    "nosd_teacher": ["nominal_scene", "shared_wrist"],
    "same_view_teacher": "reuse_student_observation_verbatim",
}
FRAME_SIDE = 224


class RealRobotContractError(ValueError):
    """Raised when real-robot training data or statistics violate the formal contract."""


# --------------------------------------------------------------------------- normalisation contract
def _stats_arrays(block: Mapping[str, Any], kind: str) -> dict[str, np.ndarray]:
    out = {}
    for key in ("mean", "std", "q01", "q99"):
        if key not in block:
            raise RealRobotContractError(f"norm_stats[{kind}] is missing {key!r}")
        arr = np.asarray(block[key], dtype=np.float64)
        if arr.shape != (REAL_ACTION_DIM,):
            raise RealRobotContractError(
                f"norm_stats[{kind}].{key} must have shape ({REAL_ACTION_DIM},), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise RealRobotContractError(f"norm_stats[{kind}].{key} contains non-finite values")
        out[key] = arr
    if np.any(out["q99"] < out["q01"]):
        raise RealRobotContractError(f"norm_stats[{kind}]: q99 < q01 in at least one channel")
    return out


def parse_real_robot_norm_stats(document: Mapping[str, Any], *, expected_test_only: bool | None = None) -> dict[str, dict[str, np.ndarray]]:
    """Validate converter ``norm_stats.json`` and return numpy q01/q99/mean/std blocks."""
    block = document.get("norm_stats", document)
    if not isinstance(block, Mapping) or "state" not in block or "actions" not in block:
        raise RealRobotContractError("norm_stats must contain 'state' and 'actions' blocks")
    metadata = document.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise RealRobotContractError("norm_stats metadata must be a mapping")
    if "real_state_dim" in metadata and int(metadata["real_state_dim"]) != REAL_STATE_DIM:
        raise RealRobotContractError(f"norm_stats metadata real_state_dim != {REAL_STATE_DIM}")
    if "real_action_dim" in metadata and int(metadata["real_action_dim"]) != REAL_ACTION_DIM:
        raise RealRobotContractError(f"norm_stats metadata real_action_dim != {REAL_ACTION_DIM}")
    if "openpi_action_dim" in metadata and int(metadata["openpi_action_dim"]) != MODEL_ACTION_DIM:
        raise RealRobotContractError(f"norm_stats metadata openpi_action_dim != {MODEL_ACTION_DIM}")
    if "state_layout" in metadata and tuple(metadata["state_layout"]) != STATE_LAYOUT:
        raise RealRobotContractError("norm_stats metadata state_layout does not match real-robot 7-D state contract")
    if "action_layout" in metadata and tuple(metadata["action_layout"]) != ACTION_LAYOUT:
        raise RealRobotContractError("norm_stats metadata action_layout does not match real-robot 7-D action contract")
    if "test_only" in metadata and expected_test_only is not None:
        flag = bool(metadata["test_only"])
        if flag != expected_test_only:
            raise RealRobotContractError(
                f"norm_stats metadata test_only={flag} disagrees with dataset mode (expected {expected_test_only})"
            )
    if metadata.get("normalization") not in (None, "quantile_q01_q99_no_clip"):
        raise RealRobotContractError(f"unsupported norm_stats normalization: {metadata.get('normalization')!r}")
    if metadata.get("padding") not in (None, "zero_after_normalize", "zero_after_normalize_to_32"):
        raise RealRobotContractError(f"unsupported norm_stats padding: {metadata.get('padding')!r}")
    return {"state": _stats_arrays(block["state"], "state"), "actions": _stats_arrays(block["actions"], "actions")}


def load_real_robot_norm_stats(path: str | Path, *, expected_test_only: bool | None = False) -> dict[str, Any]:
    """Runtime loader returning OpenPI ``NormStats`` objects for checkpoints/``Inputs``.

    OpenPI is required (the real GPU training environment created by ``scripts/setup.sh``).
    Data-only unit tests can call :func:`parse_real_robot_norm_stats` without that dependency.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "norm_stats.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    blocks = parse_real_robot_norm_stats(document, expected_test_only=expected_test_only)
    try:
        from openpi.shared import normalize as _normalize
    except Exception as exc:  # pragma: no cover - only in full training environment
        raise RuntimeError(
            "real-robot training requires the OpenPI runtime; run `bash scripts/setup.sh` in the "
            "training environment before launching aefd.train"
        ) from exc
    return {
        "state": _normalize.NormStats(
            mean=blocks["state"]["mean"], std=blocks["state"]["std"],
            q01=blocks["state"]["q01"], q99=blocks["state"]["q99"],
        ),
        "actions": _normalize.NormStats(
            mean=blocks["actions"]["mean"], std=blocks["actions"]["std"],
            q01=blocks["actions"]["q01"], q99=blocks["actions"]["q99"],
        ),
    }


def non_constant_channel_mask(block: Mapping[str, np.ndarray]) -> np.ndarray:
    return np.asarray(block["q01"] != block["q99"], dtype=bool)


def _quantile_normalize(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    """OpenPI quantile map ``2*(x-q01)/(q99-q01+1e-6)-1``; no clipping, fp64 computation."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] != REAL_ACTION_DIM:
        raise RealRobotContractError(f"expected last dimension {REAL_ACTION_DIM}, got {arr.shape}")
    return ((arr - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0).astype(np.float32)


def normalize_real_robot_state(state: np.ndarray, norm_stats: Mapping[str, Mapping[str, np.ndarray]]) -> np.ndarray:
    """Raw 7-D state -> normalised 7-D state (``RealRobotInputs`` pads to 32 afterwards)."""
    arr = np.asarray(state, dtype=np.float64)
    if arr.shape[-1] != REAL_STATE_DIM:
        raise RealRobotContractError(f"state must be {REAL_STATE_DIM}-wide, got {arr.shape}")
    return _quantile_normalize(arr, norm_stats["state"]["q01"], norm_stats["state"]["q99"])


def normalize_real_robot_actions(actions: np.ndarray, norm_stats: Mapping[str, Mapping[str, np.ndarray]]) -> np.ndarray:
    """Raw (...,7) actions -> normalised (...,7) labels (padded to 32 in the model contract)."""
    arr = np.asarray(actions, dtype=np.float64)
    if arr.shape[-1] != REAL_ACTION_DIM:
        raise RealRobotContractError(f"actions must be {REAL_ACTION_DIM}-wide, got {arr.shape}")
    return _quantile_normalize(arr, norm_stats["actions"]["q01"], norm_stats["actions"]["q99"])


def pad_real_robot_model_width(array: np.ndarray, width: int = MODEL_ACTION_DIM) -> np.ndarray:
    """Zero-pad last dimension to ``width`` after normalisation (no renormalisation)."""
    arr = np.asarray(array, dtype=np.float32)
    if arr.shape[-1] != REAL_ACTION_DIM:
        raise RealRobotContractError(f"expected {REAL_ACTION_DIM} real channels before padding, got {arr.shape}")
    out = np.zeros((*arr.shape[:-1], width), dtype=np.float32)
    out[..., :REAL_ACTION_DIM] = arr
    return out


def decode_real_robot_actions(actions_model_width: np.ndarray, norm_stats: Mapping[str, Mapping[str, np.ndarray]]) -> np.ndarray:
    """Model output (...,32) normalised -> real 7-D robot action space (e.g. degrees / gripper)."""
    arr = np.asarray(actions_model_width, dtype=np.float64)
    if arr.shape[-1] < REAL_ACTION_DIM:
        raise RealRobotContractError(f"model action output needs at least {REAL_ACTION_DIM} channels, got {arr.shape}")
    q01 = np.asarray(norm_stats["actions"]["q01"], dtype=np.float64)
    q99 = np.asarray(norm_stats["actions"]["q99"], dtype=np.float64)
    return (arr[..., :REAL_ACTION_DIM] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


# --------------------------------------------------------------------------- image contract
def preprocess_real_frame(frame: Any, size: int = FRAME_SIDE) -> np.ndarray:
    """Real-robot image -> RGB uint8 ``(3,size,size)`` with aspect-preserving resize + black pad.

    Deliberately **no 180-degree rotation** (unlike LIBERO's ``aefd.data.pairset.preprocess_frame``).
    ``frame`` may be a path, PIL image, or RGB uint8 array.
    """
    if isinstance(frame, (str, Path)):
        with Image.open(frame) as opened:
            image = opened.convert("RGB")
    elif isinstance(frame, Image.Image):
        image = frame.convert("RGB")
    else:
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise RealRobotContractError(f"in-memory frame must be HxWx3 uint8 RGB, got {arr.shape}/{arr.dtype}")
        image = Image.fromarray(arr, mode="RGB")
    width, height = image.size
    if width == height == size:
        return np.ascontiguousarray(np.asarray(image).transpose(2, 0, 1))
    ratio = max(width / size, height / size)
    resized = image.resize((max(1, int(width / ratio)), max(1, int(height / ratio))), resample=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(resized, ((size - resized.size[0]) // 2, (size - resized.size[1]) // 2))
    return np.ascontiguousarray(np.asarray(canvas).transpose(2, 0, 1))


# --------------------------------------------------------------------------- dataset validation
def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise RealRobotContractError(f"missing required file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RealRobotContractError(f"invalid JSON in {path}: {exc}") from exc


def _read_samples(root: Path) -> list[dict[str, Any]]:
    path = root / "samples.jsonl"
    if not path.is_file():
        raise RealRobotContractError(f"missing required file: {path}")
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception as exc:
            raise RealRobotContractError(f"samples.jsonl:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise RealRobotContractError(f"samples.jsonl:{lineno}: expected object")
        rows.append(obj)
    if not rows:
        raise RealRobotContractError("samples.jsonl is empty")
    return rows


def _sample_split_rows(root: Path, split: str) -> list[dict[str, Any]]:
    rows = [row for row in _read_samples(root) if row.get("split") == split]
    rows.sort(key=lambda row: (str(row.get("episode_id", "")), int(row.get("action_index", -1))))
    return rows


def _npz_for_split(root: Path, manifest: Mapping[str, Any], split: str) -> Path | None:
    files = manifest.get("files") if isinstance(manifest.get("files"), Mapping) else {}
    key = "train_npz" if split == "train" else "val_npz"
    value = files.get(key) if files else None
    if value:
        return root / str(value)
    fallback = root / f"samples_{split}.npz"
    return fallback if fallback.is_file() else None


def _verify_samples_for_split(
    root: Path,
    rows: list[dict[str, Any]],
    manifest: Mapping[str, Any],
    *,
    split: str,
    verify_files: bool,
) -> int:
    instruction = str(manifest.get("instruction") or "")
    task_id = manifest.get("task_id")
    episodes = {
        str(r.get("episode_id")): r
        for r in (manifest.get("episodes") or [])
        if isinstance(r, Mapping) and r.get("accepted") is True
    }
    horizons: set[int] = set()
    for index, row in enumerate(rows):
        sid = row.get("sample_id", f"{split}[{index}]")
        if row.get("instruction") != instruction:
            raise RealRobotContractError(f"{sid}: instruction differs from shared manifest instruction")
        if not bool(row.get("instruction_shared")):
            raise RealRobotContractError(f"{sid}: instruction_shared is not true")
        if task_id is not None and row.get("task_id") not in (None, task_id):
            raise RealRobotContractError(f"{sid}: task_id {row.get('task_id')!r} != {task_id!r}")
        if str(row.get("episode_id")) not in episodes:
            raise RealRobotContractError(f"{sid}: episode_id not an accepted episode in manifest")
        views = row.get("views")
        if not isinstance(views, Mapping):
            raise RealRobotContractError(f"{sid}: missing views")
        if views.get("slots") != ["scene", "wrist"]:
            raise RealRobotContractError(f"{sid}: views.slots must be ['scene','wrist']")
        if views.get("same_view_teacher") != "student":
            raise RealRobotContractError(f"{sid}: same_view_teacher must reuse student verbatim")
        student, teacher = views.get("student"), views.get("teacher_nominal")
        if not isinstance(student, list) or not isinstance(teacher, list) or len(student) != 2 or len(teacher) != 2:
            raise RealRobotContractError(f"{sid}: student/teacher views must each have two camera slots")
        if [x.get("slot") for x in student] != ["scene", "wrist"] or [x.get("slot") for x in teacher] != ["scene", "wrist"]:
            raise RealRobotContractError(f"{sid}: view slot order must be scene, wrist")
        if student[0].get("camera") != manifest.get("camera_roles", {}).get("perturbed_scene", "external_b"):
            raise RealRobotContractError(f"{sid}: student scene camera must be external_b")
        if teacher[0].get("camera") != manifest.get("camera_roles", {}).get("nominal_scene", "external_a"):
            raise RealRobotContractError(f"{sid}: teacher scene camera must be external_a")
        if student[1].get("camera") != "wrist" or teacher[1].get("camera") != "wrist":
            raise RealRobotContractError(f"{sid}: shared wrist camera slot must be wrist")
        if student[1] != teacher[1]:
            raise RealRobotContractError(f"{sid}: teacher and student wrist entries are not identical")
        cvm = row.get("camera_valid_mask")
        if isinstance(cvm, Mapping):
            by_cam = cvm.get("by_camera") if isinstance(cvm.get("by_camera"), Mapping) else {}
            if any(by_cam.get(cam) is not True for cam in CAMERA_ORDER):
                raise RealRobotContractError(f"{sid}: camera_valid_mask is not true for all three cameras")
        chunk = row.get("action_chunk")
        if not isinstance(chunk, Mapping):
            raise RealRobotContractError(f"{sid}: missing action_chunk")
        horizon = int(chunk.get("horizon", 0))
        if horizon < 1:
            raise RealRobotContractError(f"{sid}: invalid action chunk horizon")
        horizons.add(horizon)
        valid_mask = chunk.get("valid_mask")
        if not isinstance(valid_mask, list) or len(valid_mask) != horizon or not all(isinstance(v, bool) for v in valid_mask):
            raise RealRobotContractError(f"{sid}: invalid action_chunk.valid_mask")
        if not any(valid_mask):
            raise RealRobotContractError(f"{sid}: action chunk has no valid step")
        if verify_files:
            for entry in (student[0], student[1], teacher[0]):
                if not isinstance(entry, Mapping) or not entry.get("image_path"):
                    raise RealRobotContractError(f"{sid}: view entry lacks image_path")
                image_path = (root / str(entry["image_path"])).resolve()
                if not image_path.is_file():
                    raise RealRobotContractError(f"{sid}: missing view image {image_path}")
    if len(horizons) != 1:
        raise RealRobotContractError(f"{split}: inconsistent action horizons {sorted(horizons)}")
    return next(iter(horizons))


def _verify_npz_alignment(root: Path, manifest: Mapping[str, Any], rows: list[dict[str, Any]], split: str, horizon: int, *, allow_test_only: bool) -> None:
    if not rows:
        if split == "val":
            return
        raise RealRobotContractError("train split has no samples")
    npz_path = _npz_for_split(root, manifest, split)
    if npz_path is None or not npz_path.is_file():
        raise RealRobotContractError(f"missing split array file for {split}: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        for key in ("state_raw", "actions_raw", "action_valid_mask", "action_indices", "action_chunk_indices", "decision_mono_ns"):
            if key not in data.files:
                raise RealRobotContractError(f"{npz_path.name} is missing array {key!r}")
        n = len(rows)
        if data["state_raw"].shape != (n, REAL_STATE_DIM):
            raise RealRobotContractError(f"{npz_path.name}: state_raw shape {data['state_raw'].shape} != {(n, REAL_STATE_DIM)}")
        if data["actions_raw"].shape != (n, horizon, REAL_ACTION_DIM):
            raise RealRobotContractError(f"{npz_path.name}: actions_raw shape {data['actions_raw'].shape} != {(n, horizon, REAL_ACTION_DIM)}")
        if not (np.all(np.isfinite(data["state_raw"])) and np.all(np.isfinite(data["actions_raw"]))):
            raise RealRobotContractError(f"{npz_path.name}: non-finite state/action values")
        for i, row in enumerate(rows):
            chunk = row["action_chunk"]
            if int(data["action_indices"][i]) != int(row.get("action_index", -1)):
                raise RealRobotContractError(f"{split}[{i}]: npz action_indices order disagrees with samples.jsonl; regenerate or sort episodes consistently")
            if list(int(x) for x in data["action_chunk_indices"][i]) != [int(x) for x in chunk.get("indices", [])]:
                raise RealRobotContractError(f"{split}[{i}]: npz action_chunk_indices disagrees with samples.jsonl")
            if [bool(x) for x in data["action_valid_mask"][i]] != [bool(x) for x in chunk.get("valid_mask", [])]:
                raise RealRobotContractError(f"{split}[{i}]: npz action_valid_mask disagrees with samples.jsonl")
            cutoff = (row.get("timestamps") or {}).get("t_decision_cutoff_mono_ns")
            if cutoff is not None and int(data["decision_mono_ns"][i]) != int(cutoff):
                raise RealRobotContractError(f"{split}[{i}]: npz decision_mono_ns disagrees with samples.jsonl")


def validate_real_robot_dataset(
    root: str | Path,
    *,
    allow_test_only: bool = False,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Validate converter output against the real-robot training contract.

    Formal mode (default) rejects test-only markers, mock/dry-run metadata, rejected/unqualified
    episodes, wrong camera roles/views, non-shared wrist entries, mismatched normalization stats,
    missing/invalid split arrays and bad image paths.
    """
    root = Path(root)
    if not root.is_dir():
        raise RealRobotContractError(f"dataset directory not found: {root}")
    test_only_marker = (root / TEST_ONLY_MARKER).exists()
    manifest = _read_json(root / "manifest.json")
    if not isinstance(manifest, Mapping):
        raise RealRobotContractError("manifest.json must be an object")
    if manifest.get("schema_version") != DATASET_SCHEMA:
        raise RealRobotContractError(f"unsupported dataset schema: {manifest.get('schema_version')!r}")

    mode = manifest.get("mode")
    if allow_test_only:
        if mode != "test_only" or manifest.get("test_only") is not True or manifest.get("formal") is not False or not test_only_marker:
            raise RealRobotContractError(
                f"allow_test_only requires explicit test_only output with {TEST_ONLY_MARKER}; this is only for isolated interface verification"
            )
        if (manifest.get("isolation") or {}).get("formal_training_allowed") is not False:
            raise RealRobotContractError("test_only dataset manifest allows formal training")
        expected_test_only = True
    else:
        if test_only_marker:
            raise RealRobotContractError(f"formal training refuses {TEST_ONLY_MARKER} dataset: {root}")
        if mode != "formal" or manifest.get("formal") is not True or manifest.get("test_only") is not False:
            raise RealRobotContractError(
                "formal real-robot training requires converter output with mode='formal', formal=true, test_only=false"
            )
        if (manifest.get("isolation") or {}).get("formal_training_allowed") is not True:
            raise RealRobotContractError("manifest isolation.formal_training_allowed is not true")
        if (manifest.get("isolation") or {}).get("test_only_marker") is not None:
            raise RealRobotContractError("formal manifest carries a test_only marker setting")
        expected_test_only = False

    language = manifest.get("language_instruction") or {}
    if language.get("shared") is not True or not manifest.get("instruction"):
        raise RealRobotContractError("manifest must declare one shared language instruction")
    roles = manifest.get("camera_roles") or {}
    if roles.get("nominal_scene") != "external_a" or roles.get("perturbed_scene") != "external_b" or roles.get("shared_wrist") != "wrist":
        raise RealRobotContractError("camera_roles must be nominal_scene=external_a, perturbed_scene=external_b, shared_wrist=wrist")
    if roles.get("camera_order") != list(CAMERA_ORDER):
        raise RealRobotContractError("camera_order must be ['external_a','external_b','wrist']")
    views = manifest.get("observation_views") or {}
    for key in ("slots", "augfm", "nosd_student", "nosd_teacher", "same_view_teacher"):
        if views.get(key) != EXPECTED_VIEWS[key]:
            raise RealRobotContractError(f"observation_views.{key} violates the two-slot shared-wrist contract")
    adapter = manifest.get("openpi_adapter") or {}
    if int(adapter.get("real_state_dim", -1)) != REAL_STATE_DIM or int(adapter.get("real_action_dim", -1)) != REAL_ACTION_DIM:
        raise RealRobotContractError("manifest openpi_adapter real_state_dim/real_action_dim must both be 7")
    if int(adapter.get("openpi_action_dim", -1)) != MODEL_ACTION_DIM:
        raise RealRobotContractError("manifest openpi_adapter openpi_action_dim must be 32")
    if tuple(adapter.get("state_layout") or ()) != STATE_LAYOUT or tuple(adapter.get("action_layout") or ()) != ACTION_LAYOUT:
        raise RealRobotContractError("manifest openpi_adapter layouts do not match the real-robot contract")
    if adapter.get("normalization") != "quantile_q01_q99_no_clip" or adapter.get("padding") not in ("zero_after_normalize", "zero_after_normalize_to_32"):
        raise RealRobotContractError("manifest openpi_adapter normalization/padding contract mismatch")

    counts = manifest.get("counts") or {}
    episodes = manifest.get("episodes") or []
    if not isinstance(episodes, list) or not episodes:
        raise RealRobotContractError("manifest contains no episode records")
    if int(counts.get("episodes_accepted", 0)) <= 0 or int(counts.get("samples_train", 0)) <= 0:
        raise RealRobotContractError("manifest has no accepted episodes or no train samples")
    if len(episodes) != int(counts.get("episodes_accepted", -1)):
        raise RealRobotContractError("manifest episode record count disagrees with counts.episodes_accepted")
    if not allow_test_only:
        if int(counts.get("episodes_rejected", -1)) != 0:
            raise RealRobotContractError("dataset contains rejected episodes; formal training refuses unqualified data")
        for rec in episodes:
            eid = rec.get("episode_id")
            if not isinstance(rec, Mapping) or rec.get("accepted") is not True:
                raise RealRobotContractError(f"episode {eid}: not accepted")
            if rec.get("status") != "completed" or rec.get("success") is not True or bool(rec.get("manual_abort")):
                raise RealRobotContractError(f"episode {eid}: incomplete/failed/aborted episode")
            if rec.get("dry_run") is not False or rec.get("write_enabled") is not True:
                raise RealRobotContractError(f"episode {eid}: dry-run or hardware-write-disabled data is refused")
            if rec.get("reasons") or rec.get("formal_gate_reasons"):
                raise RealRobotContractError(f"episode {eid}: formal gate reasons present: {rec.get('reasons') or rec.get('formal_gate_reasons')}")
            validator = rec.get("validator") or {}
            if validator.get("valid_demonstration") is not True:
                raise RealRobotContractError(f"episode {eid}: validator.valid_demonstration is not true")
            if validator.get("errors"):
                raise RealRobotContractError(f"episode {eid}: validator errors present")
    elif not any(isinstance(rec, Mapping) and rec.get("accepted") is True for rec in episodes):
        raise RealRobotContractError("test_only manifest contains no accepted episode")

    norm_doc = _read_json(root / "norm_stats.json")
    if not isinstance(norm_doc, Mapping):
        raise RealRobotContractError("norm_stats.json must be an object")
    norm_blocks = parse_real_robot_norm_stats(norm_doc, expected_test_only=expected_test_only)
    if adapter.get("norm_stats_digest"):
        digest = hashlib.sha256(
            json.dumps(norm_doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        if digest != adapter["norm_stats_digest"]:
            raise RealRobotContractError("norm_stats.json digest disagrees with manifest openpi_adapter.norm_stats_digest")

    quality = _read_json(root / "quality_report.json")
    if not isinstance(quality, Mapping):
        raise RealRobotContractError("quality_report.json must be an object")
    if quality.get("mode") != mode or bool(quality.get("test_only")) != bool(manifest.get("test_only")):
        raise RealRobotContractError("quality_report.json mode/test_only disagrees with manifest")
    qcounts = quality.get("counts") or {}
    if int(qcounts.get("episodes_accepted", -1)) != int(counts.get("episodes_accepted", -2)):
        raise RealRobotContractError("quality_report counts disagree with manifest episodes_accepted")
    if int(qcounts.get("valid_samples_total", -1)) < int(counts.get("samples_train", 0)):
        raise RealRobotContractError("quality_report valid sample count is smaller than train samples")

    splits = _read_json(root / "splits.json")
    if not isinstance(splits, Mapping) or splits.get("leakage_check") != "passed":
        raise RealRobotContractError("splits.json must report leakage_check=passed")
    train_eps = list(splits.get("train_episodes") or [])
    val_eps = list(splits.get("val_episodes") or [])
    if not train_eps or set(train_eps) & set(val_eps):
        raise RealRobotContractError("train/val episode splits are empty or leak across splits")
    accepted_eids = {str(r.get("episode_id")) for r in episodes if isinstance(r, Mapping) and r.get("accepted") is True}
    if any(eid not in accepted_eids for eid in train_eps + val_eps):
        raise RealRobotContractError("split lists an episode that is not accepted in the manifest")
    if not allow_test_only and sorted(train_eps) != sorted(str(r.get("episode_id")) for r in episodes if r.get("split") == "train"):
        raise RealRobotContractError("train_episodes disagree with episode split assignments")

    rows = _read_samples(root)
    train_rows = [r for r in rows if r.get("split") == "train"]
    val_rows = [r for r in rows if r.get("split") == "val"]
    if len(train_rows) + len(val_rows) != len(rows):
        raise RealRobotContractError("samples.jsonl contains rows without valid train/val split")
    if len(train_rows) != int(counts.get("samples_train", -1)) or len(val_rows) != int(counts.get("samples_val", -1)):
        raise RealRobotContractError("samples.jsonl split counts disagree with manifest counts")
    if any(str(r.get("episode_id")) not in set(train_eps) for r in train_rows) or any(
        str(r.get("episode_id")) not in set(val_eps) for r in val_rows
    ):
        raise RealRobotContractError("sample episode_id is on the wrong side of the train/val split")
    train_h = _verify_samples_for_split(root, train_rows, manifest, split="train", verify_files=verify_files)
    val_h = _verify_samples_for_split(root, val_rows, manifest, split="val", verify_files=verify_files) if val_rows else train_h
    if train_h != val_h:
        raise RealRobotContractError("train/val action horizons differ")
    convert_h = (manifest.get("converter_config") or {}).get("action_horizon")
    if convert_h is not None and int(convert_h) != train_h:
        raise RealRobotContractError("samples action horizon disagrees with manifest converter_config.action_horizon")
    _verify_npz_alignment(root, manifest, train_rows, "train", train_h, allow_test_only=allow_test_only)
    if val_rows:
        _verify_npz_alignment(root, manifest, val_rows, "val", val_h, allow_test_only=allow_test_only)

    return {
        "schema_version": DATASET_SCHEMA,
        "root": str(root.resolve()),
        "mode": mode,
        "formal": bool(manifest.get("formal")),
        "test_only": bool(manifest.get("test_only")),
        "test_only_marker": test_only_marker,
        "task_id": manifest.get("task_id"),
        "instruction": manifest.get("instruction"),
        "action_horizon": int(train_h),
        "real_state_dim": REAL_STATE_DIM,
        "real_action_dim": REAL_ACTION_DIM,
        "model_action_dim": MODEL_ACTION_DIM,
        "episodes_accepted": int(counts.get("episodes_accepted", 0)),
        "samples_train": len(train_rows),
        "samples_val": len(val_rows),
        "rejected_samples": int(counts.get("rejected_samples_total", 0)),
        "norm_stats_digest": adapter.get("norm_stats_digest"),
        "camera_roles": {"student": ["external_b", "wrist"], "teacher": ["external_a", "wrist"]},
        "shared_wrist_augmented": False,
        "image_rotation_deg": 0,
        "split_episodes": {"train": train_eps, "val": val_eps},
    }


def validate_formal_real_robot_dataset(root: str | Path, *, verify_files: bool = True) -> dict[str, Any]:
    return validate_real_robot_dataset(root, allow_test_only=False, verify_files=verify_files)


# --------------------------------------------------------------------------- dataset
class RealRobotPairedDataset:
    """Formal real-robot converter output -> AEFD batch samples (no DatasetSpace, no rot180).

    Each item matches the batch contract consumed by ``aefd.objective.direct_step``::

        images_perturbed  (2,3,224,224) uint8  [external_b, wrist]
        images_clean      (2,3,224,224) uint8  [external_a, same wrist]  (only if include_clean)
        state             (7,) float32          raw joints deg + gripper feedback
        actions           (H,7) float32         quantile-normalised 7-D labels (padded to 32 in model)
        prompt            str                   manifest shared instruction
        prompt_perturbed  str                   same instruction (real-robot uses no paraphrase bank)
        meta              dict                  sample/episode provenance for logs
    """

    def __init__(
        self,
        root: str | Path,
        *,
        horizon: int,
        seed: int = 0,
        split: str = "train",
        include_clean: bool = True,
        image_size: int = FRAME_SIDE,
        allow_test_only: bool = False,
        verify_files: bool = True,
        contract: Mapping[str, Any] | None = None,
    ) -> None:
        self.root = Path(root)
        self.allow_test_only = bool(allow_test_only)
        self.contract = dict(contract) if contract is not None else validate_real_robot_dataset(
            self.root, allow_test_only=self.allow_test_only, verify_files=verify_files
        )
        if split not in ("train", "val"):
            raise RealRobotContractError(f"split must be 'train' or 'val', got {split!r}")
        if int(horizon) != int(self.contract["action_horizon"]):
            raise RealRobotContractError(
                f"training action_horizon={horizon} does not match converter dataset horizon={self.contract['action_horizon']}; "
                "re-run the converter with matching action_horizon"
            )
        self.horizon = int(horizon)
        self.split = split
        self.include_clean = bool(include_clean)
        self.image_size = int(image_size)
        self.seed = int(seed)
        self._rows = _sample_split_rows(self.root, split)
        if not self._rows:
            raise RealRobotContractError(f"split {split!r} has no real-robot samples")
        manifest = _read_json(self.root / "manifest.json")
        norm_doc = _read_json(self.root / "norm_stats.json")
        self._norm_blocks = parse_real_robot_norm_stats(
            norm_doc, expected_test_only=bool(self.contract.get("test_only"))
        )
        self.instruction = str(self.contract["instruction"])
        npz_path = _npz_for_split(self.root, manifest, split)
        if npz_path is None or not npz_path.is_file():
            raise RealRobotContractError(f"missing split array file: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as data:
            state_raw = np.asarray(data["state_raw"], dtype=np.float32)
            actions_raw = np.asarray(data["actions_raw"], dtype=np.float64)
            action_valid = np.asarray(data["action_valid_mask"], dtype=bool)
            action_indices = np.asarray(data["action_indices"])
            chunk_indices = np.asarray(data["action_chunk_indices"])
            decision_ns = np.asarray(data["decision_mono_ns"])
            norm_actions32 = np.asarray(data["openpi_actions_norm32"], dtype=np.float32) if "openpi_actions_norm32" in data.files else None
        n = len(self._rows)
        if state_raw.shape != (n, REAL_STATE_DIM):
            raise RealRobotContractError(f"state_raw shape {state_raw.shape} != {(n, REAL_STATE_DIM)}")
        if actions_raw.shape != (n, self.horizon, REAL_ACTION_DIM):
            raise RealRobotContractError(f"actions_raw shape {actions_raw.shape} != {(n, self.horizon, REAL_ACTION_DIM)}")
        for i, row in enumerate(self._rows):
            if int(action_indices[i]) != int(row.get("action_index", -1)):
                raise RealRobotContractError("npz/sample order mismatch: action_indices")
            if int(decision_ns[i]) != int((row.get("timestamps") or {}).get("t_decision_cutoff_mono_ns", -1)):
                raise RealRobotContractError("npz/sample order mismatch: decision_mono_ns")
            if list(int(x) for x in chunk_indices[i]) != [int(x) for x in row["action_chunk"]["indices"]]:
                raise RealRobotContractError("npz/sample order mismatch: action_chunk_indices")
            if [bool(x) for x in action_valid[i]] != [bool(x) for x in row["action_chunk"]["valid_mask"]]:
                raise RealRobotContractError("npz/sample order mismatch: action_valid_mask")
        self._state_raw = state_raw
        self._actions_norm = normalize_real_robot_actions(actions_raw, self._norm_blocks).astype(np.float32)
        self._action_valid = action_valid
        if norm_actions32 is not None:
            varying = non_constant_channel_mask(self._norm_blocks["actions"])
            if varying.any():
                expected7 = np.asarray(norm_actions32[:, :, :REAL_ACTION_DIM], dtype=np.float32)
                if not np.allclose(self._actions_norm[:, :, varying], expected7[:, :, varying], atol=2e-4, rtol=0):
                    raise RealRobotContractError(
                        "real-robot normalization contract disagrees with converter openpi_actions_norm32; re-run converter"
                    )
            if norm_actions32.shape[-1] != MODEL_ACTION_DIM or np.any(norm_actions32[..., REAL_ACTION_DIM:] != 0):
                raise RealRobotContractError("converter openpi_actions_norm32 is not zero-padded to 32 channels")
            if state_raw.shape[-1] != REAL_STATE_DIM:
                raise RealRobotContractError("state width mismatch")
        self._view_paths: list[tuple[Path, Path, Path]] = []
        for row in self._rows:
            views = row["views"]
            student, teacher = views["student"], views["teacher_nominal"]
            if student[1] != teacher[1]:
                raise RealRobotContractError(
                    f"{row.get('sample_id')}: teacher and student wrist entries differ; shared wrist contract violated"
                )
            paths = []
            for entry in (student[0], student[1], teacher[0]):
                p = (self.root / str(entry["image_path"])).resolve()
                if verify_files and not p.is_file():
                    raise RealRobotContractError(f"{row.get('sample_id')}: view image missing: {p}")
                paths.append(p)
            self._view_paths.append((paths[0], paths[1], paths[2]))
        self._episodes = sorted({str(r.get("episode_id")) for r in self._rows})
        self._paraphrase_prob = 0.0

    def __len__(self) -> int:
        return len(self._rows)

    def reseed(self, seed: int) -> None:
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self._rows)
        if not 0 <= index < len(self._rows):
            raise IndexError(index)
        row = self._rows[index]
        student_scene_path, wrist_path, teacher_scene_path = self._view_paths[index]
        student_scene = preprocess_real_frame(student_scene_path, self.image_size)
        wrist = preprocess_real_frame(wrist_path, self.image_size)
        images_perturbed = np.stack([student_scene, wrist], axis=0)
        sample: dict[str, Any] = {
            "images_perturbed": images_perturbed,
            "state": np.asarray(self._state_raw[index], dtype=np.float32).copy(),
            "actions": np.asarray(self._actions_norm[index], dtype=np.float32).copy(),
            "prompt": self.instruction,
            "prompt_perturbed": self.instruction,
            "meta": {
                "sample_id": row.get("sample_id"),
                "episode_id": row.get("episode_id"),
                "action_index": int(row.get("action_index", -1)),
                "split": self.split,
                "instruction_shared": True,
                "action_valid_mask": row["action_chunk"]["valid_mask"],
            },
        }
        if self.include_clean:
            teacher_scene = preprocess_real_frame(teacher_scene_path, self.image_size)
            # Reuse the exact wrist pixels (same array values) in both views.
            sample["images_clean"] = np.stack([teacher_scene, wrist], axis=0)
        return sample

    def cache_summary(self) -> dict[str, Any]:
        return {
            "samples": len(self._rows),
            "episodes": len(self._episodes),
            "split": self.split,
            "action_horizon": self.horizon,
            "dataset_kind": "real_robot",
            "mode": self.contract.get("mode"),
            "formal": self.contract.get("formal"),
            "test_only": self.contract.get("test_only"),
            "real_state_dim": REAL_STATE_DIM,
            "real_action_dim": REAL_ACTION_DIM,
            "model_action_dim": MODEL_ACTION_DIM,
            "camera_slots": {"student": ["external_b", "wrist"], "teacher": ["external_a", "wrist"]},
            "shared_wrist_augmented": False,
            "image_rotation_deg": 0,
            "paraphrase_prob": 0.0,
            "norm_stats_digest": self.contract.get("norm_stats_digest"),
        }

    def stats(self) -> dict[str, Any]:
        return self.cache_summary()
