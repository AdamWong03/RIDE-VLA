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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    root = args.root
    meta = json.loads((root / "catalog.json").read_text())
    manifest = read(args.manifest)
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
