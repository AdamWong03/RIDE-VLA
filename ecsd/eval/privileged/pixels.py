"""Re-render a fixed prefix and one shared chunk to isolate an occasional wrist RGB mismatch."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import SEED, read, write_csv
from ecsd.eval.privileged.observe import episode
from ecsd.eval.privileged.rollout import finger_ids, issue, raw_file
from ecsd.eval.privileged.run import directory


def audit(root, plus, row, branch, repeats):
    meta = json.loads((root / "catalog.json").read_text())
    with np.load(raw_file(directory(root, "e1", "primary", SEED, "fm30", "p"), row, None)) as f:
        ref = dict(f)
    with np.load(raw_file(directory(root, "e2", "primary", SEED, "fm30", "redraw_one"), row, branch)) as f:
        later = dict(f)
    snapshots = {}
    rows = []
    for run in range(repeats):
        fast = run % 4 in (1, 2)
        with episode(root, plus, row, meta, SEED, query_rgb=fast) as pair:
            actor = pair.actor
            fingers = finger_ids(actor.env)
            for j in range(branch + 2):
                p, c, info = pair.views()
                data, k = (ref, j) if j <= branch else (later, 1)
                changed = {name for name, value in info.items() if not np.array_equal(value, data[name][k])}
                if not changed <= {"wrist", "clean", "perturbed", "raw_clean"}:
                    raise ValueError((j, changed))
                raw = actor.observation["robot0_eye_in_hand_image"]
                current = (raw, p[1], p[0], c[0])
                if j not in snapshots:
                    snapshots[j] = [x.copy() for x in current]
                item = {
                    "uid": row["uid"],
                    "run": run,
                    "query_rgb": int(fast),
                    "j": j,
                    "differences": " ".join(sorted(changed)),
                    "wrist": info["wrist"],
                }
                for label, x, y in zip(
                    ("raw_wrist", "wrist_rgb", "front_p", "front_c"), current, snapshots[j], strict=True
                ):
                    dif = np.abs(x.astype(np.int16) - y)
                    item[label + "_changed_channels"] = int(np.count_nonzero(dif))
                    item[label + "_max"] = int(dif.max())
                rows.append(item)
                if j <= branch:
                    issue(actor, ref["actions"][j] if j < branch else later["actions"][0], fingers, [], [])
            print("checked", run, fast, sum(bool(r["differences"]) for r in rows), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--docs", required=True, type=Path)
    parser.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    parser.add_argument("--uid", required=True)
    parser.add_argument("--branch", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    row = next(x for x in read(args.docs / "manifest.csv") if x["uid"] == args.uid)
    write_csv(args.out, audit(args.root, args.plus, row, args.branch, args.repeats))


if __name__ == "__main__":
    main()
