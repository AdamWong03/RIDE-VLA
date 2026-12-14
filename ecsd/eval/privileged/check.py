"""Check camera geometry, the recovered pixels, wrist and physics before policy evaluation."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import SEED, read
from ecsd.eval.privileged.observe import episode
from ecsd.eval.privileged.setup import digest


def geometry(root, plus, manifest, meta):
    """Check isolation and boundary cases of the optical-axis intervention against E1."""
    from ecsd.eval.privileged.geometry import AXIAL
    from ecsd.eval.privileged.rollout import raw_file, verify
    from ecsd.eval.privileged.run import directory

    source = directory(root, "e1", "primary", SEED, "fm30", "p")
    for subtype in ("orbit_2d", "orbit_z", "rotation", "distance"):
        row = next(r for r in manifest if r["subtype"] == subtype and r["split"] == "primary")
        with np.load(raw_file(source, row, None)) as data:
            base = dict(data)
        for intervention in AXIAL:
            with episode(root, plus, row, meta, SEED, extra_view=intervention) as pair:
                for j in range(2):
                    if j:
                        pair.actor.advance(base["actions"][0], 5)
                    p, c, info = pair.views()
                    verify(info, base, j, row["uid"])
                    changed = pair.extra_pixels(p)
                    reference = p if intervention == "swing" else c
                    if np.array_equal(changed, reference) != (subtype == "distance"):
                        raise RuntimeError("Unexpected match in axial test")
                print("axial", row["uid"], subtype, intervention, "two queries verified", flush=True)


def timing(root, plus, manifest, meta):
    """Check every decision, measured state and terminal record when skipping unconsumed renders."""
    from ecsd.eval.privileged.run import directory
    from ecsd.eval.privileged.stages import replay

    source = directory(root, "e1", "primary", SEED, "fm30", "p")
    for i, key in enumerate(sorted({r["subtype"] for r in manifest})):
        row = next(r for r in manifest if r["subtype"] == key and r["split"] == "primary")
        for fast in (True, False) if i % 2 else (False, True):
            start = time.monotonic()
            n = replay(root, plus, meta, row, SEED, source, query_rgb=fast)
            print("timing", row["uid"], key, fast, n, round(time.monotonic() - start, 3), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--geometry", action="store_true")
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    root = args.root
    meta = json.loads((root / "catalog.json").read_text())
    manifest = read(args.manifest)
    if args.timing:
        timing(root, args.plus.resolve(), manifest, meta)
        return
    if args.geometry:
        geometry(root, args.plus.resolve(), manifest, meta)
        return
    uids = {json.loads(p.read_text())["uid"] for p in (root / "calibration").glob("*/*.json")}
    if len(uids) != 40:
        raise ValueError("Missing camera calibrations")
    for label in (
        "glass",
        "fog",
        "motion",
        "gaussian",
        "zoom",
        "orbit_2d",
        "orbit_z",
        "rotation",
        "distance",
    ):
        uids.add(next(r["uid"] for r in manifest if r["subtype"] == label))
    start = time.monotonic()
    for i, r in enumerate(t for t in manifest if t["uid"] in uids):
        if i % args.parts != args.rank:
            continue
        with episode(root, args.plus.resolve(), r, meta, SEED) as pair:
            p, c, k = pair.views()
            same = k["clean"] == k["perturbed"]
            orig = pair.ref["uid"] == r["uid"]
            if orig:
                values = (
                    digest(pair.actor.env.get_sim_state()) == pair.ref["state_hash"],
                    k["wrist"] == pair.ref["wrist_hash"],
                    k["raw_clean"] == pair.ref["cam_hash"],
                )
                if not all(values):
                    raise RuntimeError((r, values))
            delta = float(np.abs(p[0].astype(int) - c[0]).mean())
            pair.actor.advance(np.tile(np.array([0.05, -0.05, 0.02, 0, 0, 0, -1]), (5, 1)), 5)
            pp, cc, k2 = pair.views()
            if same or np.array_equal(pp, cc):
                raise RuntimeError("Coincident views")
            print(
                r["uid"],
                r["subtype"],
                "nominal",
                orig,
                "delta",
                round(delta, 3),
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
