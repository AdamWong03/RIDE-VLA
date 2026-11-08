#!/usr/bin/env python
"""Read the actors' manifests and print what a teacher can do from perturbed starts.

    python tools/summarize_teacher_probe.py --out DIR [--json report.json]

For each joint-offset bound and noise scale, every start falls into one of three classes:

    always     every repeat succeeded -- nothing to select, v_T can be believed
    sometimes  selection has something to act on
    never      no label exists here; only a later generation can reach it

and every failed attempt is assigned a coarse stage. The stages come from the gripper command
and object motion, so treat them as a pointer to which videos to watch.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def classify(wins: int, repeats: int) -> str:
    if wins == repeats:
        return "always"
    return "sometimes" if wins else "never"


def summarize(records):
    """``(sigma, radius, tau) -> counts`` from manifest records."""
    instances = {}
    stages = defaultdict(Counter)
    for record in records:
        radius = record.get("radius", 0.0)
        key = (record["task_position"], record["sigma"], radius, record["instance"], record["tau"])
        instances[key] = (record["wins"], record["repeats"])
        stages[(record["sigma"], radius, record["tau"])][record["stage"]] += 1
    table = defaultdict(Counter)
    for (_, sigma, radius, _, tau), (wins, repeats) in instances.items():
        table[(sigma, radius, tau)][classify(wins, repeats)] += 1
    report = []
    for (sigma, radius, tau), counts in sorted(table.items()):
        total = sum(counts.values())
        report.append({
            "sigma": sigma, "radius": radius, "tau": tau, "instances": total,
            **{name: counts[name] / total for name in ("always", "sometimes", "never")},
            "stages": dict(stages[(sigma, radius, tau)]),
        })
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    records = [json.loads(line) for path in sorted(Path(args.out).rglob("manifest.jsonl"))
               for line in path.read_text().splitlines()]
    if not records:
        print(f"no manifest records under {args.out}")
        return 1
    report = summarize(records)
    print(f"{'sigma':>6} {'radius':>6} {'tau':>5} {'starts':>7} {'always':>7} {'sometimes':>10} {'never':>7}  failure stages")
    for row in report:
        stages = {k: v for k, v in row["stages"].items() if k != "success"}
        print(f"{row['sigma']:>6.2f} {row['radius']:>6.2f} {row['tau']:>5.2f} {row['instances']:>7d} {row['always']:>7.2f} "
              f"{row['sometimes']:>10.2f} {row['never']:>7.2f}  {stages}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
