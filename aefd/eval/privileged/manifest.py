"""Fix a population sample, reserve sample and independent random streams before evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SEED = 20261215
SIZES = {"camera": 4, "sensor": 2}
TRACKS = {"Camera Viewpoints": "camera", "Sensor Noise": "sensor"}
NOISE_TYPES = ("motion", "gaussian", "zoom", "fog", "glass")
NOMINAL = "0_0_100_0_0"
TEXT_STUDIES = ("language", "layout")
TEXT_VIEWS = ("retrieved", "choice", "other")


def registry_files(phase):
    if phase in TEXT_STUDIES:
        return f"{phase}.csv", f"{phase}_catalog.json"
    return "manifest.csv", "catalog.json"


def seed_for(seed: int, identifier: str, stream: str, index: int = 0) -> int:
    """No arm, device, batch size, process ID, or continuation ID in the key."""
    # The historical namespace is part of the published seed stream.
    key = f"ecsd-v1|{seed}|{identifier}|{stream}|{index}".encode()
    digest = hashlib.sha256(key).digest()
    # CUDA generators get a separate 63-bit key, NumPy's legacy RNG takes a 32-bit seed.
    return int.from_bytes(digest[:8], "big") % (2**63 if stream == "action" else 2**32)


def describe(name: str, track: str) -> tuple[str, str, str, int]:
    task, variation = name.rsplit("_view_", 1)
    camera, state_noise = variation.split("_initstate_")
    state, _, raw = state_noise.partition("_noise_")
    noise = int(raw or 0)
    if state != "0":
        raise ValueError(f"Unexpected physical intervention: {name}")
    if track == "sensor":
        if camera != NOMINAL or not 1 <= noise <= 50:
            raise ValueError(f"Unexpected sensor intervention: {name}")
        subtype = NOISE_TYPES[(noise - 1) // 10]
    else:
        if noise or camera == NOMINAL:
            raise ValueError(f"Unexpected camera intervention: {name}")
        h, v, scale, rot, vertical = map(int, camera.split("_"))
        if sum((bool(h or v), scale != 100, bool(rot or vertical))) != 1:
            raise ValueError(f"Unexpected combination: {name}")
        subtype = "distance" if scale != 100 else "rotation" if rot or vertical else "orbit_2d" if v else "orbit_z"
    return task, subtype, camera, noise


def grouped_draw(rows: list[dict], count: int, rng: np.random.Generator) -> list[dict]:
    """Random-start systematic draw after a within-subtype shuffle. Equal inclusion within each task."""
    if not 0 < count <= len(rows):
        raise ValueError((count, len(rows)))
    shuffled = [rows[i] for i in rng.permutation(len(rows))]
    shuffled.sort(key=lambda r: r["subtype"])
    offset = int(rng.integers(len(rows)))
    return [shuffled[(i * len(rows) + offset) // count] for i in range(count)]


def strata_from_registry(payload: dict) -> dict:
    strata = defaultdict(list)
    for suite, entries in sorted(payload.items()):
        for position, entry in enumerate(entries, 1):
            track = TRACKS.get(entry["category"])
            if not track:
                continue
            if position != entry["id"]:
                raise ValueError((suite, position, entry))
            task, subtype, camera, noise = describe(entry["name"], track)
            strata[track, suite, task].append(
                {
                    "uid": f"{suite}-{position:04d}",
                    "suite": suite,
                    "task_id": position,
                    "task": task,
                    "track": track,
                    "subtype": subtype,
                    "level": entry["difficulty_level"],
                    "view": camera,
                    "noise": noise,
                }
            )
    if len(strata) != 80:
        raise ValueError("Expected 40 base tasks per track")
    return strata


def draw(payload: dict) -> list[dict]:
    strata = strata_from_registry(payload)
    rng = np.random.default_rng(SEED)
    blocks = {"primary": [], "reserve": []}
    for (track, _, _), group in sorted(strata.items()):
        k = SIZES[track]
        rest = group
        for split, n in (("primary", k), ("reserve", 2 * k)):
            chosen = grouped_draw(rest, min(n, len(rest)), rng)
            blocks[split].extend(dict(split=split, population=len(group), sample=len(chosen), **row) for row in chosen)
            rest = [r for r in rest if r not in chosen]
    result = []
    for rows in blocks.values():
        rng.shuffle(rows)
        result.extend(rows)
    return [dict(order=i, **r) for i, r in enumerate(result)]


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("order", "population", "sample", "task_id", "level", "noise"):
            row[key] = int(row[key])
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libero_plus", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    src = args.libero_plus / "libero/libero/benchmark/task_classification.json"
    rows = draw(json.loads(src.read_text()))
    if args.out.exists():
        if read(args.out) != rows:
            raise ValueError("Do not replace a frozen manifest")
    else:
        write_csv(args.out, rows)
    for split in ("primary", "reserve"):
        print(split, Counter(r["subtype"] for r in rows if r["split"] == split))
    print("input", hashlib.sha256(src.read_bytes()).hexdigest())
    print("manifest", hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
