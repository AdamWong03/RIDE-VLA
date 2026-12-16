"""Real-robot 7-D action/state space -> OpenPI 32-D internal action space adapter.

OpenPI pi0/pi0.5 uses ``action_dim=32`` and pads normalized data to 32 channels with zeros
(``PadStatesAndActions`` after ``Normalize``).  The real JetCobot pilot uses a distinct
7-channel space:

* state:    6 absolute joint angles (deg) + 1 gripper feedback value (0..100)
* action:   6 absolute joint target angles (deg) + 1 gripper target value (0..100)

This module intentionally does not import any LIBERO normalization, OSC action layout,
180-degree image rotation or 8-D LIBERO state.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

REAL_STATE_DIM = 7
REAL_ACTION_DIM = 7
OPENPI_ACTION_DIM = 32

STATE_LAYOUT = ("joint_1_deg", "joint_2_deg", "joint_3_deg", "joint_4_deg", "joint_5_deg", "joint_6_deg", "gripper_feedback")
ACTION_LAYOUT = (
    "joint_1_target_deg",
    "joint_2_target_deg",
    "joint_3_target_deg",
    "joint_4_target_deg",
    "joint_5_target_deg",
    "joint_6_target_deg",
    "gripper_target",
)


def _get_stats(norm_stats: Mapping[str, Any], kind: str) -> tuple[np.ndarray, np.ndarray]:
    block = norm_stats.get("norm_stats", norm_stats)
    key = "state" if kind == "state" else "actions"
    entry = block[key]
    q01 = np.asarray(entry["q01"], dtype=np.float64)
    q99 = np.asarray(entry["q99"], dtype=np.float64)
    if q01.shape != (REAL_STATE_DIM,) or q99.shape != (REAL_STATE_DIM,):
        raise ValueError(f"{kind} norm stats must have shape ({REAL_STATE_DIM},), got {q01.shape}/{q99.shape}")
    if np.any(q99 < q01):
        raise ValueError(f"{kind} norm stats have q99 < q01")
    return q01, q99


def quantile_normalize(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    """OpenPI-style quantile map without clipping; constant channels (q01 == q99) unchanged."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] != q01.shape[-1]:
        raise ValueError(f"expected last dimension {q01.shape[-1]}, got {arr.shape}")
    out = np.array(arr, dtype=np.float64, copy=True)
    mask = q01 != q99
    if np.any(mask):
        out[..., mask] = 2.0 * (arr[..., mask] - q01[mask]) / (q99[mask] - q01[mask] + 1e-6) - 1.0
    return out


def quantile_denormalize(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] != q01.shape[-1]:
        raise ValueError(f"expected last dimension {q01.shape[-1]}, got {arr.shape}")
    out = np.array(arr, dtype=np.float64, copy=True)
    mask = q01 != q99
    if np.any(mask):
        out[..., mask] = (arr[..., mask] + 1.0) / 2.0 * (q99[mask] - q01[mask] + 1e-6) + q01[mask]
    return out


def pad_to_dim(x: np.ndarray, target_dim: int = OPENPI_ACTION_DIM, value: float = 0.0) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim == 0:
        raise ValueError("cannot pad scalar")
    cur = arr.shape[-1]
    if cur > target_dim:
        raise ValueError(f"cannot pad dimension {cur} down to {target_dim}")
    if cur == target_dim:
        return arr.copy()
    pad_width = [(0, 0)] * arr.ndim
    pad_width[-1] = (0, target_dim - cur)
    return np.pad(arr, pad_width, constant_values=value)


def normalize_state(state: np.ndarray, norm_stats: Mapping[str, Any]) -> np.ndarray:
    q01, q99 = _get_stats(norm_stats, "state")
    return quantile_normalize(state, q01, q99)


def normalize_actions(actions: np.ndarray, norm_stats: Mapping[str, Any]) -> np.ndarray:
    q01, q99 = _get_stats(norm_stats, "actions")
    return quantile_normalize(actions, q01, q99)


def to_openpi_state(state: Any, norm_stats: Mapping[str, Any], model_dim: int = OPENPI_ACTION_DIM) -> np.ndarray:
    """Raw state (...,7) -> normalized and zero-padded (...,32) OpenPI state input."""
    arr = np.asarray(state, dtype=np.float64)
    if arr.shape[-1] != REAL_STATE_DIM:
        raise ValueError(f"state must be {REAL_STATE_DIM}-wide, got {arr.shape}")
    return pad_to_dim(normalize_state(arr, norm_stats), model_dim, 0.0)


def to_openpi_actions(actions: Any, norm_stats: Mapping[str, Any], model_dim: int = OPENPI_ACTION_DIM) -> np.ndarray:
    """Raw actions (...,7) -> normalized and zero-padded (...,32) OpenPI action target."""
    arr = np.asarray(actions, dtype=np.float64)
    if arr.shape[-1] != REAL_ACTION_DIM:
        raise ValueError(f"actions must be {REAL_ACTION_DIM}-wide, got {arr.shape}")
    return pad_to_dim(normalize_actions(arr, norm_stats), model_dim, 0.0)


def openpi_action_channel_mask(model_dim: int = OPENPI_ACTION_DIM) -> np.ndarray:
    mask = np.zeros(int(model_dim), dtype=bool)
    mask[:REAL_ACTION_DIM] = True
    return mask


def from_openpi_actions(actions32: Any, norm_stats: Mapping[str, Any]) -> np.ndarray:
    """Extract the 7 real channels from a (...,32) normalized OpenPI action and denormalize."""
    arr = np.asarray(actions32, dtype=np.float64)
    if arr.shape[-1] < REAL_ACTION_DIM:
        raise ValueError(f"expected at least {REAL_ACTION_DIM} channels, got {arr.shape}")
    q01, q99 = _get_stats(norm_stats, "actions")
    return quantile_denormalize(arr[..., :REAL_ACTION_DIM], q01, q99)


def build_norm_stats(
    states_raw: np.ndarray,
    actions_raw: np.ndarray,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute independent real-robot q01/q99/mean/std statistics from train-split arrays only."""
    st = np.asarray(states_raw, dtype=np.float64)
    ac = np.asarray(actions_raw, dtype=np.float64)
    if st.ndim != 2 or st.shape[1] != REAL_STATE_DIM:
        raise ValueError(f"states_raw must be (N,{REAL_STATE_DIM}), got {st.shape}")
    if ac.ndim < 2 or ac.shape[-1] != REAL_ACTION_DIM:
        raise ValueError(f"actions_raw must be (...,{REAL_ACTION_DIM}), got {ac.shape}")
    ac2 = ac.reshape(-1, REAL_ACTION_DIM)
    if st.shape[0] == 0 or ac2.shape[0] == 0:
        raise ValueError("cannot compute norm stats from empty arrays")
    if not (np.all(np.isfinite(st)) and np.all(np.isfinite(ac2))):
        raise ValueError("non-finite values in training data for norm stats")

    def _stats(x: np.ndarray) -> dict[str, list[float]]:
        q01 = np.quantile(x, 0.01, axis=0)
        q99 = np.quantile(x, 0.99, axis=0)
        return {
            "q01": [float(v) for v in q01],
            "q99": [float(v) for v in q99],
            "mean": [float(v) for v in np.mean(x, axis=0)],
            "std": [float(v) for v in np.std(x, axis=0)],
        }

    out: dict[str, Any] = {
        "norm_stats": {"state": _stats(st), "actions": _stats(ac2)},
        "metadata": {
            "embodiment": "jetcobot-nosd-real",
            "normalization": "quantile_q01_q99_no_clip",
            "padding": "zero_after_normalize_to_32",
            "real_state_dim": REAL_STATE_DIM,
            "real_action_dim": REAL_ACTION_DIM,
            "openpi_action_dim": OPENPI_ACTION_DIM,
            "state_layout": list(STATE_LAYOUT),
            "action_layout": list(ACTION_LAYOUT),
            "statistics_source": "train_split_only",
            "state_samples": int(st.shape[0]),
            "action_steps": int(ac2.shape[0]),
        },
    }
    if metadata:
        out["metadata"].update(dict(metadata))
    return out
