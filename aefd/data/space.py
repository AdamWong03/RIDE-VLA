"""OpenPI action transforms shared by post-training and evaluation."""

import numpy as np


def quantiles(stats, width: int):
    lo, hi = np.asarray(stats.q01, dtype=np.float64), np.asarray(stats.q99, dtype=np.float64)
    if lo.shape != (width,) or hi.shape != (width,) or not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
        raise ValueError(f"expected {width} finite, non-degenerate LIBERO quantiles")
    return lo, hi - lo + 1e-6


def normalize(values: np.ndarray, stats) -> np.ndarray:
    """OpenPI quantile transform, including the signed gripper and unclipped tails."""
    low, span = quantiles(stats, values.shape[-1])
    return (2.0 * (values - low) / span - 1.0).astype(np.float32)


def unnormalize(values: np.ndarray, stats) -> np.ndarray:
    low, span = quantiles(stats, values.shape[-1])
    return ((values.astype(np.float64) + 1.0) * 0.5 * span + low).astype(np.float32)
