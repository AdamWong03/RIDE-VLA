"""Decompose observed camera rotations and audit the actual offline perturbation metadata."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aefd.eval.privileged.manifest import write_csv
from aefd.eval.privileged.stats import rounded

AXIAL = ("swing", "twist")


def split_rotation(relative):
    """D = S T. T rotates about camera z and S minimally transports the optical axis."""
    d = np.asarray(relative).reshape(3, 3)
    if not np.allclose(d.T @ d, np.eye(3), atol=1e-8) or np.linalg.det(d) < 0:
        raise ValueError("Not a rotation")
    if d[2, 2] < -1 + 1e-9:
        raise ValueError("Ambiguous antipodal axes")
    theta = np.arctan2(d[1, 0] - d[0, 1], d[0, 0] + d[1, 1])
    c, s = np.cos(theta), np.sin(theta)
    twist = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    swing = d @ twist.T
    return swing, twist, np.rad2deg(theta), np.rad2deg(np.arccos(np.clip(d[2, 2], -1, 1)))


def camera_pose(native, reference, view):
    """Replace only the applicable terms of the camera pose. Preserve exact null interventions."""
    r0, r1 = (np.asarray(p["xmat"]).reshape(3, 3) for p in (reference, native))
    swing, twist, angle, _ = split_rotation(r0.T @ r1)
    if view == "swing":
        origin = native
        rotation = r1 if abs(angle) < 1e-10 else r0 @ swing
    elif view == "twist":
        origin = reference
        rotation = r0 if abs(angle) < 1e-10 else r0 @ twist
    else:
        raise ValueError(view)
    if not np.allclose(rotation[:, 2], np.asarray(origin["xmat"]).reshape(3, 3)[:, 2], atol=1e-9):
        raise ValueError("Axial rotation changed the viewing direction")
    return {"xpos": origin["xpos"], "xmat": rotation.reshape(-1).tolist()}


def record_camera(params, n):
    from aefd.data.cameras import rodrigues

    if params["jitter_wrist"]:
        raise ValueError("Unexpected wrist motion")
    axis = np.asarray(params["rotation"])
    matrix = rodrigues(axis, np.linalg.norm(axis))
    _, _, twist, swing = split_rotation(matrix)
    return {
        "frames": n,
        "magnitude": params["magnitude"],
        "translation_m": np.linalg.norm(params["translation"]),
        "swing_deg": swing,
        "twist_abs_deg": abs(twist),
    }


def offline(data):
    """Read scalar metadata and lengths only. Include compound draws with a camera move."""
    groups = defaultdict(list)
    n_frames = 0
    for path in sorted((data / "pairs_v2").glob("*/manifest.json")):
        record = json.loads(path.read_text())
        paths = {p.name: p for p in path.parent.glob("part*/*.npz")}
        counts = Counter()
        frames = 0
        for task in record["tasks"].values():
            for name in task["files"]:
                with np.load(paths[name], allow_pickle=False) as z:
                    if int(z["n_variants"]) != 4 or str(z["task"]) != task["task"]:
                        raise ValueError(name)
                    n = len(z["actions"])
                    frames += n
                    for i in range(4):
                        spec = json.loads(z[f"var{i}_params"].item())
                        counts[spec["category"]] += 1
                        if "camera" in spec["applied"]:
                            params = spec["parameters"]
                            groups[params["family"]].append(record_camera(params, n))
        if counts != record["totals"]["by_category"] or frames != record["totals"]["frames"]:
            raise ValueError(f"Metadata differs from {path.name}")
        n_frames += frames
        print(path.parent.name, frames, dict(counts), flush=True)
    if n_frames != 236713:
        raise ValueError("Incomplete cache audit")
    summary = []
    for family, group in sorted(groups.items()):
        weights = np.array([r["frames"] for r in group])
        for metric in ("magnitude", "translation_m", "swing_deg", "twist_abs_deg"):
            values = np.array([r[metric] for r in group])
            order = np.argsort(values)
            cdf = np.cumsum(weights[order])
            median, p95 = values[order[np.searchsorted(cdf, cdf[-1] * np.array([0.5, 0.95]))]]
            summary.append(
                {
                    "family": family,
                    "variants": len(group),
                    "frame_variants": weights.sum(),
                    "fraction": weights.sum() / (4 * n_frames),
                    "metric": metric,
                    "min": values.min(),
                    "median": median,
                    "p95": p95,
                    "max": values.max(),
                }
            )
    return rounded(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.out, offline(args.data))


if __name__ == "__main__":
    main()
