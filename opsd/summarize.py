"""Success rates from ``collect.py`` result lines.

    python -m opsd.summarize RUN/eval/round1/*.jsonl            # per suite + average
    python -m opsd.summarize RUN/round1/rollouts --groups       # also the group statistics

``--groups`` reports what the method depends on: how many starts have *some* success (a
same-start reference exists) and how many are all-fail (GRPO gets no signal there; the
reference falls back to another start or a demo).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read(paths) -> list[dict]:
    rows, seen = [], set()
    for path in paths:
        path = Path(path)
        files = sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
        for file in files:
            for line in file.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row["key"] not in seen:
                        seen.add(row["key"])
                        rows.append(row)
    return rows


def summarize(rows: list[dict], *, groups: bool = False) -> dict:
    by_suite = defaultdict(lambda: [0, 0])
    for row in rows:
        by_suite[row["suite"]][0] += int(row["success"])
        by_suite[row["suite"]][1] += 1
    out = {"suites": {s: {"success": a, "episodes": n, "rate": a / n} for s, (a, n) in sorted(by_suite.items())}}
    # Interaction budget, for success-vs-environment-steps comparisons with RL: policy steps per
    # episode plus the 10 settle steps every fresh episode runs.
    out["env_steps"] = int(sum(int(row.get("steps", 0)) + 10 for row in rows))
    out["episodes"] = len(rows)
    if by_suite:
        out["average_of_suites"] = sum(v["rate"] for v in out["suites"].values()) / len(by_suite)
        out["pooled"] = sum(a for a, _ in by_suite.values()) / sum(n for _, n in by_suite.values())
    if groups:
        by_group = defaultdict(list)
        for row in rows:
            by_group[row["group"]].append(bool(row["success"]))
        n = len(by_group)
        some = sum(any(v) for v in by_group.values())
        everyone = sum(all(v) for v in by_group.values())
        out["groups"] = {"groups": n, "all_fail": n - some, "mixed": some - everyone, "all_success": everyone,
                         "frac_with_reference": some / n if n else 0.0}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+")
    p.add_argument("--groups", action="store_true")
    args = p.parse_args(argv)
    print(json.dumps(summarize(read(args.paths), groups=args.groups), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
