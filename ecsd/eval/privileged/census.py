"""Enumerate physical camera settings with the benchmark's own camera constructor."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ecsd.eval.privileged.geometry import split_rotation
from ecsd.eval.privileged.manifest import NOMINAL, read, strata_from_registry, write_csv
from ecsd.eval.privileged.stats import load_csv


def pose(domain, view):
    from scipy.spatial.transform import Rotation

    h, v, s, r, y = view.split("_")
    args = SimpleNamespace(
        horizon_view=h, vertical_view=v, scale_factor=int(s) / 100, end_point_rot=r, end_point_vertical=y
    )
    seen = {}

    def save(camera_name, pos, quat):
        seen[camera_name] = (pos, quat)

    domain._setup_camera(args, SimpleNamespace(set_camera=save))
    position, quat = seen["agentview"]
    return np.array(position), Rotation.from_quat(np.roll(quat, -1)).as_matrix()


def extension(manifest, strata, rows):
    """Take *all* remaining cameras outside the training orbit range. Never mix with the random draws."""
    wanted = {r["uid"] for r in rows if r["swing_deg"] > 45} - {r["uid"] for r in manifest}
    result = list(manifest)
    for (track, _, _), group in sorted(strata.items()):
        if track == "camera":
            new = [r for r in group if r["uid"] in wanted]
            for row in new:
                result.append(dict(order=len(result), split="edge", population=len(new), sample=len(new), **row))
    if {r["uid"] for r in result[len(manifest) :]} != wanted:
        raise ValueError("Missing camera entries")
    return result


def census(plus, manifest, observed, strata):
    from libero.libero.envs import TASK_MAPPING, bddl_utils
    from scipy.spatial.transform import Rotation

    split = {r["uid"]: r["split"] for r in manifest}
    base = plus / "libero/libero"
    nominal = {}
    results = []
    checks = 0
    for (track, suite, name), cases in strata.items():
        if track != "camera":
            continue
        for r in cases:
            uid, kind, view = r["uid"], r["subtype"], r["view"]
            if (suite, name) not in nominal:
                path = base / "bddl_files" / suite / (name + ".bddl")
                domain = TASK_MAPPING[bddl_utils.get_problem_info(str(path))["problem_name"]]
                nominal[suite, name] = (domain, pose(domain, NOMINAL))
            domain, (origin, orientation) = nominal[suite, name]
            position, matrix = pose(domain, view)
            _, _, twist, swing = split_rotation(orientation.T @ matrix)
            if uid in observed:
                row = observed[uid]
                actual = Rotation.from_quat([float(row["native_quat_" + str(i)]) for i in (1, 2, 3, 0)]).as_matrix()
                location = [float(row["native_xpos_" + str(i)]) for i in range(3)]
                if not np.allclose(matrix, actual, rtol=0, atol=1e-9) or not np.allclose(
                    position, location, rtol=0, atol=1e-9
                ):
                    raise ValueError(("Mismatch with live extrinsics", uid))
                checks += 1
            results.append(
                {
                    "uid": uid,
                    "task": name,
                    "split": split.get(uid, "rest"),
                    "subtype": kind,
                    "view": view,
                    "translation_m": round(np.linalg.norm(position - origin), 7),
                    "swing_deg": round(swing, 6),
                    "twist_deg": round(twist, 6),
                }
            )
    if len(results) != 1599 or len(nominal) != 40 or checks != len(observed):
        raise ValueError("Incomplete census")
    print("Verified", checks, "camera poses", flush=True)
    return sorted(results, key=lambda r: r["uid"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--cameras", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extended-manifest", type=Path)
    args = p.parse_args()
    manifest = read(args.manifest)
    sensor_ids = {r["uid"] for r in manifest if r["track"] == "sensor"}
    records = [r for path in args.cameras for r in load_csv(path) if r["uid"] not in sensor_ids]
    observed = {r["uid"]: r for r in records}
    if not observed or len(observed) != len(records):
        raise ValueError("Supply distinct live camera records")
    registry = args.plus / "libero/libero/benchmark/task_classification.json"
    strata = strata_from_registry(json.loads(registry.read_text()))
    rows = census(args.plus, manifest, observed, strata)
    if args.extended_manifest:
        extended = extension(manifest, strata, rows)
        if args.extended_manifest.exists() and read(args.extended_manifest) != extended:
            raise ValueError("Refusing to change a frozen manifest")
        write_csv(args.extended_manifest, extended)
    write_csv(args.out, rows)
    print(Counter((x["subtype"], x["split"]) for x in rows if x["swing_deg"] > 45))
    print(Counter((x["subtype"], x["split"]) for x in rows if abs(x["twist_deg"]) > 6))


if __name__ == "__main__":
    main()
